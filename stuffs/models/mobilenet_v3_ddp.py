import functools
import operator
import types
from collections import defaultdict
from dataclasses import dataclass, field
from typing import ClassVar, Dict, List, Literal, Optional, Tuple, Union, cast

import numpy as np
import thop
import torch
import torch.fx as fx
import torch.nn as nn
import torch.nn.functional as F
from thop.vision import basic_hooks as th_hooks
from torch import Tensor

from config import cfg
from stuffs import broadcast_tensor
from train import AverageMeter

from .big_resnet_ddp import (
    DependencyGroup as DependencyGroup_,
)
from .big_resnet_ddp import (
    DynamicResNetBase,
    GradWatcher,
    MultiBindMethod,
    SliceType,
    TensorWithMeta,
)
from .big_resnet_ddp import (
    FLOPsHelper as Conv2dFLOPsHelper,
)
from .big_resnet_ddp import (
    ForwardMeta as ForwardMeta_,
)
from .big_resnet_ddp import (
    MaskedWidthProxySpaceMixIn as MaskedWidthProxySpaceMixIn_,
)
from .mobilenet_v3 import HSigmoid, HSwish, MobileNetV3, SEModule
from .wide_resnet_ddp import get_dep_groups


def get_supers():
    """
    This function is used to select the appropriate mixins for the current configuration.
    Bi-matching is used to select the appropriate mixins, i.e., for each configuration, the corresponding mixin is
    the one that matches most of the configuration items.
    """
    cfgs = dict(vars(cfg))

    def _match(_mixin):
        _match_num = 0
        for _cn, _cv in cfgs.items():
            if hasattr(_mixin, f"__{_cn}__"):
                if getattr(_mixin, f"__{_cn}__") == _cv:
                    _match_num += 1
                else:
                    _match_num = 0
                    break
        return _match_num

    mixins = dict(
        filter(
            lambda _var: isinstance(_var[1], type) and issubclass(_var[1], MixIn) and _match(_var[1]) > 0,
            globals().items(),
        )
    )

    matched_pairs = {
        _cn: _tmp
        for _cn, _cv in cfgs.items()
        if (
            _tmp := list(
                filter(
                    lambda _mixin: hasattr(_mixin, f"__{_cn}__") and getattr(_mixin, f"__{_cn}__") == _cv,
                    mixins.values(),
                )
            )
        )
    }
    inv_matched_pairs = {
        _mixin: _tmp
        for _mn, _mixin in mixins.items()
        if (
            _tmp := list(
                filter(
                    lambda _cn: hasattr(_mixin, f"__{_cn}__") and getattr(_mixin, f"__{_cn}__") == getattr(cfg, _cn),
                    cfgs.keys(),
                )
            )
        )
    }

    filtered_matched_pairs = {
        _cn: _tmp[0] if len(_tmp) == 1 else _tmp[int(np.argsort([len(inv_matched_pairs[_t]) for _t in _tmp])[-1])]
        for _cn, _tmp in matched_pairs.items()
    }
    selected_mixins = set(filtered_matched_pairs.values())

    cfg.rt_logger.info(
        f"Mixin selection:\n"
        + f"{'-' * 100}\n"
        + "\n".join(
            [
                f"{_mixin} -> {', '.join([f'{_cn}={cfgs[_cn]}' for _cn in inv_matched_pairs[_mixin]])}"
                for _mixin in selected_mixins
            ]
        )
        + f"\n{'-' * 100}"
    )

    return tuple(selected_mixins) + (DynamicMBV3Base,)


def create_dynamic_mbv3(**kwargs):
    class DynamicMBV3(*get_supers()):
        def _post_initialize(self):
            for _super in self.__class__.__bases__:
                if (su_init := getattr(_super, "_post_initialize", None)) is not None:
                    su_init(self)

    # Sanity check, ensure that no attribute is overlapped in different mixins.
    public_attrs = dir(MixIn)
    bases_attrs = [dir(_base) for _base in DynamicMBV3.__bases__][:-1]
    overlapped_attrs = []
    for _attr in dir(DynamicMBV3):
        if _attr not in public_attrs and sum([_attr in _base_attrs for _base_attrs in bases_attrs]) > 1:
            overlapped_attrs.append(_attr)
    if overlapped_attrs:
        raise ValueError(f"Attribute(s) {overlapped_attrs} overlapped in different mixins.")

    return DynamicMBV3


class FLOPsHelper:
    @staticmethod
    def infer_per_flops(
        self: nn.Linear,
        ic: Optional[int | Tensor] = None,
        oc: Optional[int | Tensor] = None,
    ) -> int | Tensor:
        ic = self.in_features if ic is None else ic
        oc = self.out_features if oc is None else oc
        gn = 1
        ks = (1, 1)

        expand = isinstance(ic, Tensor) and isinstance(oc, Tensor)

        def _check_tensor(_x: Tensor | int, _as: Literal["input", "output"]):
            if not isinstance(_x, Tensor):
                assert isinstance(_x, int), f"Input must be a Tensor or an int, but got {_x}."
                return _x

            t_dim = _x.dim()

            if t_dim == 0:
                return _x
            elif t_dim == 1:
                if expand:
                    return _x[:, None] if _as == "input" else _x[None, :]
                else:
                    return _x
            elif t_dim == 2:
                assert (_as == "input" and _x.size(1) == 1) or (
                    _as == "output" and _x.size(0) == 1
                ), f"Illegal size {_x.size()} encountered."
                return _x
            else:
                raise ValueError(f"Tensor must be 1D or 2D, but got {t_dim}D.")

        ic = _check_tensor(ic, "input")
        oc = _check_tensor(oc, "output")
        # Floor divide (`//`) does not support gradient, as a result, use `/` instead.
        ic_div_gn = ic / gn if isinstance(ic, Tensor) and ic.requires_grad else ic // gn
        wb_per_flops = 2 * ic_div_gn * oc * ks[0] * ks[1]

        return wb_per_flops - oc if self.bias is None else wb_per_flops

    @classmethod
    def infer_mask_flops(
        cls,
        module: nn.Linear,
        ic: Tensor | int,
        oc: Tensor | int,
        oh: int,
        ow: int,
        b: int,
    ) -> Tuple[Tensor | int, int]:
        # FLOPs is calculated using:
        #     1) with bias: all_flops =
        #     (ic + (ic - 1)) * o_c * out_h * out_w * b + o_c * out_h * out_w * b = 2 * ic * o_c * out_h * out_w * b
        #     2) without bias: all_flops =
        #     (ic + (ic - 1)) * o_c * out_h * out_w * b = 2 * ic * o_c * out_h * out_w * b - o_c * out_h * out_w * b
        # Note that: weight.numel() == i_c * o_c
        all_out = oh * ow * b

        masked_flops = cls.infer_per_flops(module, ic, oc) * all_out
        all_flops = cls.infer_per_flops(module) * all_out

        return masked_flops, all_flops


class DynamicMBV3Base(MobileNetV3):
    def __init__(self, num_classes, dropout_rate=0.8):
        super().__init__(num_classes=num_classes, dropout_rate=dropout_rate)

        self.forward_mode: Literal["teacher", "student"] = "teacher"
        self.stage_list = [2, 3, 4, 2, 3]
        self.proxy = None

        nn.SyncBatchNorm.convert_sync_batchnorm(self)
        self.apply(lambda _m: setattr(_m, "track_running_stats", False) if isinstance(_m, nn.SyncBatchNorm) else None)

        self._post_initialize()

    forward = DynamicResNetBase.forward
    set_running_subnet = DynamicResNetBase.set_running_subnet
    reset_running_subnet = DynamicResNetBase.reset_running_subnet
    get_all_subnets = DynamicResNetBase.get_all_subnets
    get_test_subnets = DynamicResNetBase.get_test_subnets
    sample_subnet = DynamicResNetBase.sample_subnet
    optim_setup_hook = DynamicResNetBase.optim_setup_hook
    post_load_checkpoint = DynamicResNetBase.post_load_checkpoint
    pre_save_checkpoint = DynamicResNetBase.pre_save_checkpoint

    @staticmethod
    def student_only(t_func=None, s_context=True, t_context=False):
        assert t_func is None or isinstance(t_func, types.FunctionType), "`t_func` must be `FunctionType` or `None`."

        if t_func is None:

            def t_func(*args, **kwargs):
                pass

        match s_context, t_context:
            case True, False:

                def _adapt_args(mode, args):
                    return args if mode == "student" else args[1:]

            case False, True:

                def _adapt_args(mode, args):
                    return args if mode != "student" else args[1:]

            case True, True:

                def _adapt_args(mode, args):
                    return args

            case False, False:

                def _adapt_args(mode, args):
                    return args[1:]

            case _, _:
                raise ValueError(f"Illegal `s_context` and `t_context` as {s_context} and {t_context}.")

        def _decorator(s_func):
            assert isinstance(s_func, types.FunctionType), "`s_func` must be `FunctionType`."

            @functools.wraps(s_func)
            def _wrapper(*args, **kwargs):
                assert isinstance(
                    ctx := cast(DynamicMBV3Base, args[0]), DynamicMBV3Base
                ), "The first argument must be of `DynamicWideResNetBase` type."

                mode = ctx.forward_mode
                args = _adapt_args(mode, args)

                if mode == "student":
                    return s_func(*args, **kwargs)
                else:
                    return t_func(*args, **kwargs)

            return _wrapper

        return _decorator

    _post_initialize = DynamicResNetBase._post_initialize
    _apply_proxy = DynamicResNetBase._apply_proxy
    _clear_proxy = DynamicResNetBase._clear_proxy

    def _forward_impl_teacher(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.hs(x)

        for stage in self.stages:
            x = stage(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.hs(x)
        x = self.avg_pool(x)
        x = self.conv3(x)
        x = self.hs(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    _forward_impl_student = _forward_impl_teacher


class MixIn:
    __DynamicMBV3: str = "Union[MixIn, DynamicMBV3Base]"

    def _post_initialize(self: __DynamicMBV3):
        pass


class MaskedWidthProxySpaceMixIn(MixIn):
    __dimension__ = "w_masked"
    __proxy_space__ = "w_masked"
    __DynamicMBV3 = "Union[MaskedWidthProxySpaceMixIn, DynamicMBV3Base]"

    __req_hard_forward: bool
    __req_soft_forward: bool

    _all_flops: float = 0.0
    _all_soft_flops: Union[Tensor, float] = 0.0
    _all_norm: Tensor | float = 0.0
    _all_entropy: Tensor | float = 0.0

    _flops_losses = AverageMeter(epoch_fresh=True)
    _norm_losses = AverageMeter(epoch_fresh=True)
    _entropy_losses = AverageMeter(epoch_fresh=True)
    _aux_losses = AverageMeter(epoch_fresh=True)
    _timer = defaultdict(lambda: AverageMeter(epoch_fresh=True))

    _gw = GradWatcher(enabled=cfg.msk_config.enable_gw)

    DependencyInfo = MaskedWidthProxySpaceMixIn_.DependencyInfo

    @dataclass
    class DependencyGroup(DependencyGroup_[nn.Conv2d | nn.Linear]):
        __states__ = (
            "l1_order",
            "order_initialized",
            "mask",
            "gp_flops",
            "channel_nums",
            "ch_divisor",
        )
        __optimizer: ClassVar[Optional[torch.optim.Optimizer]] = None
        __auto_add: ClassVar[bool] = False

        channel_nums: Optional[Tensor] = field(default=None)
        l1_order: Optional[Tensor] = field(default=None)
        order_initialized: Optional[Tensor] = field(default=None)
        mask: Optional[Dict[int, nn.Parameter]] = field(default=None)
        ch_divisor: Optional[Tensor] = field(default=None)
        gp_flops: Dict[any, Tuple[float, float]] = field(default_factory=dict)

        # Solidification-specific attribute
        if cfg.msk_config.solidify:
            __states__ += ("solidified",)
            solidified: defaultdict[int, bool] = field(default_factory=lambda: defaultdict(bool))

        if cfg.msk_config.iterative_pruning:
            __states__ += ("prune_metric", "sub_flops")
            if cfg.msk_config.ip_dw:
                prune_metric: defaultdict[str, defaultdict[tuple[int, ...], AverageMeter]] = field(
                    default_factory=lambda: defaultdict(
                        defaultdict(
                            functools.partial(
                                AverageMeter,
                                ema_coef=None if cfg.msk_config.ip_pool_ema == -1 else cfg.msk_config.ip_pool_ema,
                            )
                        ).copy
                    )
                )
                sub_flops: defaultdict[tuple[int, ...], float | None] = field(
                    default_factory=lambda: defaultdict(types.NoneType)
                )
            else:
                prune_metric: defaultdict[str, AverageMeter] = field(default_factory=lambda: defaultdict(AverageMeter))
                sub_flops: float = field(default=1.0)

        @property
        def device(self) -> torch.device:
            return next(iter(self.layers.values())).weight.device

        def to(self, device: Optional[torch.device] = None):
            if device is None:
                device = self.device

            if self.channel_nums is not None:
                self.channel_nums = self.channel_nums.to(device)
            if self.l1_order is not None:
                self.l1_order = self.l1_order.to(device)
            if self.order_initialized is not None:
                self.order_initialized = self.order_initialized.to(device)
            if self.mask is not None:
                # Avoid directly replacing the mask in case something may lose the reference to it.
                self.mask.update((idx, mask.to(device)) for idx, mask in self.mask.items())
            if self.ch_divisor is not None:
                self.ch_divisor = self.ch_divisor.to(device)

        @classmethod
        def set_optimizer(cls, optimizer: torch.optim.Optimizer):
            cls.__optimizer = optimizer

        @classmethod
        def set_auto_add(cls, auto_add: bool):
            cls.__auto_add = auto_add

        @property
        def repeat_nums(self):
            return torch.diff(self.channel_nums, prepend=torch.zeros_like(self.channel_nums[0:1]))

        init_mask = MaskedWidthProxySpaceMixIn_.DependencyGroup.init_mask
        get_mask = MaskedWidthProxySpaceMixIn_.DependencyGroup.get_mask

        def add_mask(
            self,
            idx: int,
            mask: Tensor,
            optimizer: torch.optim.Optimizer,
            device: Optional[torch.device] = None,
        ):
            # As the `DependencyGroup` is not under the hood of DDP,
            # we need to broadcast the mask manually when adding it to the optimizer.
            mask = nn.Parameter(
                broadcast_tensor(
                    mask.to(self.device if device is None else device),
                    0,
                    is_ddp=cfg.is_ddp,
                )
            )
            self.mask[idx] = mask
            try:
                next(
                    filter(
                        lambda pg: "idx" in pg and pg["idx"] == idx,
                        optimizer.param_groups,
                    )
                )["params"].append(mask)
            except StopIteration:
                optimizer.add_param_group({"idx": idx, "params": mask})

        def remove_mask(self, idx: int, optimizer: torch.optim.Optimizer):
            del self.mask[idx]
            optimizer.param_groups.remove(next(filter(lambda pg: pg["idx"] == idx, optimizer.param_groups)))

    @dataclass(frozen=True, order=True)
    class ForwardMeta(ForwardMeta_):
        soft_in_channels: Optional[Tensor] = field(default=None)
        mask: Optional[Tensor] = field(default=None)
        layer_name: Optional[str] = field(default=None)

    _dep_groups: list[DependencyGroup]

    class Linear(MaskedWidthProxySpaceMixIn_.Linear):
        _name: str
        _group: "MaskedWidthProxySpaceMixIn.DependencyGroup"

        def _get_oc_rep(
            self,
            input: Tensor,
            in_meta: "MaskedWidthProxySpaceMixIn.ForwardMeta",
            dep_info: "MaskedWidthProxySpaceMixIn.DependencyInfo",
        ) -> int | Tensor:
            """
            Return a representative for output channels in the form of either an `int` or a `Tensor`.
            """
            ...

        def _get_out_indices(
            self,
            input: Tensor,
            in_meta: "MaskedWidthProxySpaceMixIn.ForwardMeta",
            dep_info: "MaskedWidthProxySpaceMixIn.DependencyInfo",
            new_out: int | Tensor,
        ) -> SliceType:
            """
            Return a representative for output indices in the form of either the order of output channels or a `slice`.
            """
            ...

    ClsLinear = MaskedWidthProxySpaceMixIn_.Linear
    SyncBatchNorm = MaskedWidthProxySpaceMixIn_.SyncBatchNorm
    Conv2d = MaskedWidthProxySpaceMixIn_.Conv2d

    class HSwish(HSwish): ...

    class HSigmoid(HSigmoid): ...

    class SEModule(SEModule): ...

    Proxy = MaskedWidthProxySpaceMixIn_.Proxy
    SubnetInfo = MaskedWidthProxySpaceMixIn_.SubnetInfo

    _cur_subnet: SubnetInfo
    _pool: List[SubnetInfo] = []

    if cfg.msk_config.ip_dw:
        _cur_depth: tuple[int, ...]

    STECeil = MaskedWidthProxySpaceMixIn_.STECeil
    MaskOptimizer = MaskedWidthProxySpaceMixIn_.MaskOptimizer

    _mask_optimizer: MaskOptimizer

    get_all_subnets = MaskedWidthProxySpaceMixIn_.get_all_subnets
    get_test_subnets = MaskedWidthProxySpaceMixIn_.get_test_subnets

    if cfg.msk_config.iterative_pruning:
        CircleSampler = MaskedWidthProxySpaceMixIn_.CircleSampler
        _subnet_sampler: CircleSampler
        _base_subnet: np.ndarray
        _base_flops_ratio: float
        _flops_satisfied: bool

    def sample_subnet(self: __DynamicMBV3, **kwargs) -> SubnetInfo:
        if cfg.msk_config.iterative_pruning:
            return next(self._subnet_sampler)
        elif len(self._pool) < cfg.msk_config.pool_size:
            raise RuntimeError("The pool is not full yet. Please generate anchors first.")
        else:
            # noinspection PyArgumentList
            return DynamicMBV3Base.sample_subnet(self, **kwargs)

    post_load_checkpoint = MaskedWidthProxySpaceMixIn_.post_load_checkpoint
    pre_save_checkpoint = MaskedWidthProxySpaceMixIn_.pre_save_checkpoint

    _apply_proxy = MaskedWidthProxySpaceMixIn_._apply_proxy
    _clear_proxy = MaskedWidthProxySpaceMixIn_._clear_proxy
    _req_soft_forward = MaskedWidthProxySpaceMixIn_._req_soft_forward
    _req_hard_forward = MaskedWidthProxySpaceMixIn_._req_hard_forward
    _flops_threshold = MaskedWidthProxySpaceMixIn_._flops_threshold
    _reset_accumulator = MaskedWidthProxySpaceMixIn_._reset_accumulator
    _register_indexed_torch_functional = staticmethod(MaskedWidthProxySpaceMixIn_._register_indexed_torch_functional)
    _get_indexed_thop_hook = staticmethod(MaskedWidthProxySpaceMixIn_._get_indexed_thop_hook)

    __req_param_stat: bool
    _param_stat: list[float]
    _req_param_stat = MaskedWidthProxySpaceMixIn_._req_param_stat
    _get_param_stat = MaskedWidthProxySpaceMixIn_._get_param_stat

    if cfg.msk_config.solidify:
        _epochs_to_solidify = MaskedWidthProxySpaceMixIn_._epochs_to_solidify
        _solidify = MaskedWidthProxySpaceMixIn_._solidify

    _fc_core_forward = MaskedWidthProxySpaceMixIn_._fc_core_forward

    @MultiBindMethod
    @DynamicMBV3Base.student_only(nn.Linear.forward)
    def _fc_forward(
        ctx: __DynamicMBV3,
        self: Linear,
        input: TensorWithMeta,
    ) -> TensorWithMeta:
        in_meta: ctx.ForwardMeta
        input, in_meta = input.tensor, input.meta_data
        group: ctx.DependencyGroup = self._group
        dep_info: Optional[ctx.DependencyInfo] = group.dep_info

        req_soft_fd = ctx._req_soft_forward or (cfg.msk_config.solidify and not group.solidified[ctx._cur_subnet.idx])
        use_relu_mask = cfg.msk_config.relu_mask or (
            cfg.msk_config.solidify and cfg.msk_config.solidify_relu and group.solidified[ctx._cur_subnet.idx]
        )

        if dep_info.out_indices is None:
            if cfg.msk_config.iterative_pruning:
                soft_out_channels = int(dep_info.soft_out_channels.item())
                ctx._cur_subnet.proxy[self._name] = soft_out_channels
                ctx._cur_subnet.proxy._cur[ctx._dep_groups.index(group)] = soft_out_channels
                dep_info.diff_mask = torch.zeros(self.out_features, device=input.device, dtype=torch.float32)
                dep_info.diff_mask[:soft_out_channels] = 1.0
                dep_info.out_indices = self._get_out_indices(input, in_meta, dep_info, dep_info.diff_mask)
            else:
                dep_info.diff_mask = self._get_oc_rep(input, in_meta, dep_info)
                dep_info.out_indices = self._get_out_indices(input, in_meta, dep_info, dep_info.diff_mask)

        diff_mask = dep_info.diff_mask
        out_order = dep_info.out_indices

        if not req_soft_fd or cfg.msk_config.iterative_pruning:
            diff_mask_bool = diff_mask.bool()
            diff_mask = diff_mask[diff_mask_bool]
            out_indices = out_order[diff_mask_bool]
        else:
            out_indices = out_order

        # Unified output calculation for both hard/soft forward
        output = self._core_forward(input, in_meta.out_indices, out_indices)

        if ctx._req_hard_forward:
            forward_meta = ctx.ForwardMeta(out_indices)
            if req_soft_fd:
                expanded_diff_mask = diff_mask[(None,) * (output.ndim - 1) + (slice(None, None, None),)]
                if use_relu_mask:
                    forward_meta = ctx.ForwardMeta(out_indices, mask=expanded_diff_mask)
                else:
                    output = output * expanded_diff_mask
        else:
            soft_in_channels = in_meta.soft_in_channels
            if soft_in_channels is None:  # Handle the first block conv layer
                soft_in_channels = self.in_features
            soft_out_channels = dep_info.soft_out_channels
            soft_flops, all_flops = FLOPsHelper.infer_mask_flops(
                self,
                soft_in_channels,
                soft_out_channels,
                *(1, 1),
                functools.reduce(operator.mul, output.size()[:-1]),
            )
            ctx._all_soft_flops += soft_flops
            ctx._all_flops += all_flops
            group.gp_flops[self._name] = (soft_flops.item(), all_flops)

            expanded_diff_mask = diff_mask[(None,) * (output.ndim - 1) + (slice(None, None, None),)]
            if use_relu_mask:
                forward_meta = ctx.ForwardMeta(
                    out_indices,
                    soft_out_channels,
                    expanded_diff_mask,
                    self._name,
                )
            else:
                output = output * expanded_diff_mask
                forward_meta = ctx.ForwardMeta(out_indices, soft_out_channels)

        if ctx._req_param_stat:
            total_params = self.weight.numel() + (self.bias.numel() if self.bias is not None else 0)
            real_params = input.size(-1) * output.size(-1) + (output.size(-1) if self.bias is not None else 0)
            ctx._param_stat[0] += real_params
            ctx._param_stat[1] += total_params

        return TensorWithMeta(output, forward_meta)

    @MultiBindMethod
    def _fc_get_oc_rep(
        ctx: __DynamicMBV3,
        self: Linear,
        input: Tensor,
        in_meta: ForwardMeta,
        dep_info: DependencyInfo,
    ) -> Tensor:
        # mask[0] -> the probability to prune `out_channels - 1` most non-significant channels
        # mask[1] -> the probability to prune `out_channels - 2` most non-significant channels
        # ...
        # mask[out_channels - 2] -> the probability to prune the most non-significant channel
        # mask[out_channels - 1] -> the probability to keep all channels
        mask_idx = ctx._cur_subnet.idx
        assert mask_idx is not None, "The mask index should not be None when the output number is not specified."

        gp = cast(ctx.DependencyGroup, self._group)
        mask = gp.get_mask(mask_idx)

        ch_divisor = cfg.msk_config.ceil_divisor
        if ch_divisor == "same":
            ch_divisor = gp.ch_divisor

        if cfg.msk_config.max_init and not gp.order_initialized:
            # noinspection PyArgumentList
            ctx._mod_mask_init(self, mask, gp, ch_divisor)

        if cfg.msk_config.gp_grad_norm == "t1":
            mask = mask / len(gp)
        elif cfg.msk_config.gp_grad_norm == "t2":
            bp_mask = mask / len(gp)
            mask = torch.sub(mask, bp_mask).detach() + bp_mask

        norm_mask = ctx._gw.watch(
            F.softmax(torch.div(mask, cfg.msk_config.softmax_temp), dim=0),
            f"{self._name}<get_oc_rep>: norm_mask",
        )
        keep_prob = ctx._gw.watch(
            torch.cumsum(norm_mask.flip(0), 0),
            f"{self._name}<get_oc_rep>: cumsum",
        ).flip(0)
        expanded_prob = ctx._gw.watch(
            torch.repeat_interleave(keep_prob, gp.repeat_nums),
            f"{self._name}<get_oc_rep>: expanded_prob",
        )

        soft_out_channels = ctx.STECeil.apply(
            torch.dot(norm_mask, gp.channel_nums.float()), ch_divisor, self.out_features
        )
        hard_mask = torch.zeros(self.out_features, dtype=torch.float32, device=input.device)
        hard_mask[: int(soft_out_channels.item())] = 1.0

        if not ctx._req_hard_forward:
            # Update the global mask L1 norm and entropy
            ctx._all_norm += torch.linalg.norm(mask, ord=1)
            ctx._all_entropy += torch.special.entr(norm_mask).sum()

        # Record current proxy
        ctx._cur_subnet.proxy[self._name] = int(soft_out_channels.item())
        ctx._cur_subnet.proxy._cur[ctx._dep_groups.index(gp)] = int(soft_out_channels.item())

        # STE (Straight-through estimator) for the mask
        req_soft_fd = ctx._req_soft_forward or (cfg.msk_config.solidify and not gp.solidified[mask_idx])
        dep_info.soft_out_channels = soft_out_channels
        return (
            ctx._gw.watch(
                (hard_mask - expanded_prob).detach() + expanded_prob,
                f"{self._name}<get_oc_rep>: returned_mask",
            )
            if not req_soft_fd or (cfg.msk_config.straight_solidify and gp.solidified[mask_idx])
            else expanded_prob
        )

    @MultiBindMethod
    def _fc_get_out_indices(
        ctx: __DynamicMBV3,
        self: Linear,
        input: Tensor,
        in_meta: ForwardMeta,
        dep_info: DependencyInfo,
        new_out: Tensor,
    ) -> SliceType:
        """
        Return the importance order of the channels. Note that it is not the output indices.
        """
        if cfg.msk_config.trivial_l1_order:
            return torch.arange(self.out_features, device=input.device)

        gp = cast(ctx.DependencyGroup, self._group)

        fix_l1_order = cfg.msk_config.fix_l1_order
        if fix_l1_order and gp.order_initialized:
            return gp.l1_order

        weight_l1 = torch.stack(
            [_m.weight.detach().abs().sum(dim=tuple(range(1, _m.weight.ndim))) for _m in gp.layers.values()],
            dim=0,
        ).mean(dim=0)
        l1_order = torch.argsort(weight_l1, descending=True)

        if fix_l1_order:
            gp.l1_order.copy_(l1_order)
            gp.order_initialized = torch.ones_like(gp.order_initialized, dtype=torch.bool)

        return l1_order

    _cls_fc_core_forward = MaskedWidthProxySpaceMixIn_._fc_core_forward
    _cls_fc_forward = MultiBindMethod(
        DynamicMBV3Base.student_only(nn.Linear.forward)(
            MaskedWidthProxySpaceMixIn_._fc_forward.__func__.__wrapped__.__wrapped__
        )
    )
    _sync_bn_core_forward = MaskedWidthProxySpaceMixIn_._sync_bn_core_forward
    _sync_bn_forward = MultiBindMethod(
        DynamicMBV3Base.student_only(nn.SyncBatchNorm.forward)(
            MaskedWidthProxySpaceMixIn_._sync_bn_forward.__func__.__wrapped__.__wrapped__
        )
    )
    _conv2d_core_forward = MaskedWidthProxySpaceMixIn_._conv2d_core_forward
    _conv2d_forward = MultiBindMethod(
        DynamicMBV3Base.student_only(nn.Conv2d.forward)(
            MaskedWidthProxySpaceMixIn_._conv2d_forward.__func__.__wrapped__.__wrapped__
        )
    )
    _conv2d_get_oc_rep = MaskedWidthProxySpaceMixIn_._conv2d_get_oc_rep
    _conv2d_get_oc_rep_sigmoid = MaskedWidthProxySpaceMixIn_._conv2d_get_oc_rep_sigmoid
    _conv2d_get_out_indices = MaskedWidthProxySpaceMixIn_._conv2d_get_out_indices

    @MultiBindMethod
    @DynamicMBV3Base.student_only(HSwish.forward)
    def _hswish_forward(
        ctx: __DynamicMBV3,
        self: HSwish,
        x: TensorWithMeta | Tensor,
    ) -> TensorWithMeta | Tensor:
        if isinstance(x, Tensor):
            return F.hardswish(x, self.inplace)

        x_tensor, x_in_meta = x.tensor, x.meta_data
        return TensorWithMeta(F.hardswish(x_tensor, self.inplace), x_in_meta)

    @MultiBindMethod
    @DynamicMBV3Base.student_only(HSigmoid.forward)
    def _hsigmoid_forward(
        ctx: __DynamicMBV3,
        self: HSigmoid,
        x: TensorWithMeta | Tensor,
    ) -> TensorWithMeta | Tensor:
        if isinstance(x, Tensor):
            return F.hardsigmoid(x, self.inplace)

        x_tensor, x_in_meta = x.tensor, x.meta_data
        return TensorWithMeta(F.hardsigmoid(x_tensor, self.inplace), x_in_meta)

    @MultiBindMethod
    @DynamicMBV3Base.student_only(SEModule.forward)
    def _se_forward(
        ctx: __DynamicMBV3,
        self: SEModule,
        x: TensorWithMeta,
    ) -> TensorWithMeta:
        x_tensor, x_in_meta = x.tensor, x.meta_data
        b, c, _, _ = x_tensor.size()
        y = self.avg_pool(x_tensor).view(b, c)
        y = TensorWithMeta(y, x_in_meta)
        y = cast(TensorWithMeta, self.fc(y))
        y_tensor, y_in_meta = y.tensor, y.meta_data
        y_tensor = y_tensor.view(b, c, 1, 1)
        return TensorWithMeta(x_tensor * y_tensor.expand_as(x_tensor), y_in_meta)

    # noinspection PyUnresolvedReferences
    __pre_batch_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__pre_batch_hook
    # noinspection PyUnresolvedReferences
    __student_pre_backward_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__student_pre_backward_hook
    # noinspection PyUnresolvedReferences
    __post_student_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__post_student_hook

    def _post_initialize(self: __DynamicMBV3):
        # Dependency extraction.
        self._dep_groups = self._dependency_extract()

        # Postponed class modification.
        self.Linear._core_forward = self._fc_core_forward
        self.Linear.forward = self._fc_forward
        self.Linear._get_oc_rep = self._fc_get_oc_rep
        self.Linear._get_out_indices = self._fc_get_out_indices
        self.ClsLinear._core_forward = self._cls_fc_core_forward
        self.ClsLinear.forward = self._cls_fc_forward
        self.SyncBatchNorm._core_forward = self._sync_bn_core_forward
        self.SyncBatchNorm.forward = self._sync_bn_forward
        self.Conv2d._core_forward = self._conv2d_core_forward
        self.Conv2d.forward = self._conv2d_forward
        self.Conv2d._get_oc_rep = self._conv2d_get_oc_rep
        self.Conv2d._get_oc_rep_sigmoid = self._conv2d_get_oc_rep_sigmoid
        self.Conv2d._get_out_indices = self._conv2d_get_out_indices
        self.HSwish.forward = self._hswish_forward
        self.HSigmoid.forward = self._hsigmoid_forward
        self.SEModule.forward = self._se_forward

        # Register forward methods to Conv2d, SyncBatchNorm and the last linear layer.
        for n, m in self.named_modules():
            if "stages.0" in n:
                continue
            if isinstance(m, nn.Conv2d) and n != "conv1":
                m.__class__ = self.Conv2d
            elif isinstance(m, nn.SyncBatchNorm) and n != "bn1":
                m.__class__ = self.SyncBatchNorm
            elif isinstance(m, nn.Linear) and n != "classifier.1":
                m.__class__ = self.Linear
            elif n == "classifier.1":
                m.__class__ = self.ClsLinear
            elif isinstance(m, HSwish):
                m.__class__ = self.HSwish
            elif isinstance(m, HSigmoid):
                m.__class__ = self.HSigmoid
            elif isinstance(m, SEModule):
                m.__class__ = self.SEModule

        # Register some `torch.nn.functional` functions
        self._register_indexed_torch_functional("relu")
        self._register_indexed_torch_functional("dropout")
        self._register_indexed_torch_functional("adaptive_avg_pool2d")

        # Alter some `thop` hooks
        # TODO: Add FLOPs hooks for `HSwish` and `HSigmoid`.
        def _count_linear(module: nn.Linear, input, output):
            input = input[0]
            if isinstance(input, TensorWithMeta):
                input = input.tensor
            if isinstance(output, TensorWithMeta):
                output = output.tensor

            module.total_ops += FLOPsHelper.infer_mask_flops(
                module,
                input.size(-1),
                output.size(-1),
                *(1, 1),
                functools.reduce(operator.mul, input.size()[:-1]),
            )[0]

        def _count_conv2d(module: nn.Conv2d, input, output):
            input = input[0]
            if isinstance(input, TensorWithMeta):
                input = input.tensor
            if isinstance(output, TensorWithMeta):
                output = output.tensor

            module.total_ops += Conv2dFLOPsHelper.infer_mask_flops(
                module,
                input.size(1),
                output.size(1),
                output.size(2),
                output.size(3),
                output.size(0),
            )[0]

        thop.profile = functools.partial(
            thop.profile,
            custom_ops={
                nn.Linear: self._get_indexed_thop_hook(th_hooks, "zero_ops"),
                nn.Conv2d: self._get_indexed_thop_hook(th_hooks, "zero_ops"),
                nn.SyncBatchNorm: self._get_indexed_thop_hook(th_hooks, "zero_ops"),
                self.Conv2d: _count_conv2d,
                self.SyncBatchNorm: self._get_indexed_thop_hook(th_hooks, "count_normalization"),
                nn.AdaptiveAvgPool2d: self._get_indexed_thop_hook(th_hooks, "count_adap_avgpool"),
                self.Linear: _count_linear,
                self.ClsLinear: _count_linear,
            },
        )

        def _fetch_ch(_module: nn.Conv2d | nn.Linear) -> int:
            if isinstance(_module, nn.Conv2d):
                return _module.out_channels
            elif isinstance(_module, nn.Linear):
                return _module.out_features
            else:
                raise ValueError(f"Unsupported group module <{type(_module)}>.")

        # Setting up the auxiliary classes.
        self.Proxy.set_max(tuple(_fetch_ch(next(iter(_dep_group.layers.values()))) for _dep_group in self._dep_groups))
        self.SubnetInfo.set_groups(self._dep_groups)
        self._mask_optimizer = self.MaskOptimizer()
        self._mask_optimizer.set_ctx(self)
        self.DependencyGroup.set_optimizer(self._mask_optimizer)

        ch_divisor = cfg.msk_config.ch_divisor
        for _dep_group in self._dep_groups:
            _dep_group = cast(self.DependencyGroup, _dep_group)

            # Set name for each layer.
            for _mn, _m in _dep_group.layers.items():
                _m._name = _mn

            # Fetch a representative layer for the current group, generally the first one is enough.
            module = next(iter(_dep_group.layers.values()))
            assert isinstance(module, (nn.Conv2d, nn.Linear))
            # noinspection PyArgumentList
            _dep_group.channel_nums, _dep_group.ch_divisor = self._divide_channel(_fetch_ch(module), ch_divisor)
            _dep_group.l1_order = torch.arange(_fetch_ch(module))
            _dep_group.order_initialized = torch.tensor(False)
            _dep_group.mask = {}
            _dep_group.to(torch.device(torch.cuda.current_device()))

        cfg.register_pre_batch_hook(self.__pre_batch_hook)
        cfg.register_student_pre_backward_hook(self.__student_pre_backward_hook)
        cfg.register_post_student_hook(self.__post_student_hook)

        if cfg.msk_config.iterative_pruning:
            divisor_to_print = " ".join(
                f"{int(gp.ch_divisor)}/{int(gp.channel_nums[-1])}"
                for gp in cast(list[self.DependencyGroup], self._dep_groups)
            )
            cfg.rt_logger.info(f"The divisor/channel of groups: <{divisor_to_print}>")

            self._subnet_sampler = self.CircleSampler(self)
            self._base_subnet = np.array(
                [
                    np.ceil((len(cast(self.DependencyGroup, gp).channel_nums) - 1) * cfg.msk_config.ip_start_ratio)
                    for gp in self._dep_groups
                ],
                dtype=np.int64,
            )
            self._base_flops_ratio = 1.0
            self._flops_satisfied = False

    def _dependency_extract(self: __DynamicMBV3) -> List[DependencyGroup]:
        graph = fx.Tracer().trace(self)
        gps = get_dep_groups(self, graph, self.DependencyGroup)
        new_gps = []
        for gp in gps:
            if "conv1" in gp.layers or "classifier.1" in gp.layers or "stages.0.0.conv.conv1" in gp.layers:
                continue
            new_gps.append(gp)
            for l in gp.layers.values():
                l._group = gp
        return new_gps

    _divide_channel = MaskedWidthProxySpaceMixIn_._divide_channel
    _mod_mask_init = MaskedWidthProxySpaceMixIn_._mod_mask_init
    _decoupled_kl_loss = staticmethod(MaskedWidthProxySpaceMixIn_._decoupled_kl_loss)
    _solve_mask_border = staticmethod(MaskedWidthProxySpaceMixIn_._solve_mask_border)

    def _forward_impl_student(self: __DynamicMBV3, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.hs(x)
        x = self.stages[0](x)

        x = TensorWithMeta(x, self.ForwardMeta(torch.arange(x.shape[1], device=x.device)))

        for i, stage in enumerate(self.stages[1:]):
            for j, layer in enumerate(stage):
                if cfg.msk_config.iterative_pruning and cfg.msk_config.ip_dw and j >= self._cur_depth[i]:
                    break
                x = layer(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = self.hs(x)
        x = self.avg_pool(x)
        x = self.conv3(x)
        x = self.hs(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x


__all__ = ["mobilenet_v3"]


def mobilenet_v3(**kwargs):
    dropout_rate = kwargs.get("dropout_rate", 0.1)
    return create_dynamic_mbv3(**kwargs)(num_classes=cfg.num_classes, dropout_rate=dropout_rate)


if __name__ == "__main__":
    pass
