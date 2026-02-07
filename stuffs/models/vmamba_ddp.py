import contextlib
import functools
import operator
import os
import types
import warnings
from collections import defaultdict
from dataclasses import dataclass, field
from typing import (
    ClassVar,
    Dict,
    List,
    Literal,
    Optional,
    Tuple,
    Type,
    TypeVar,
    Union,
    cast,
)

import numpy as np
import thop
import torch
import torch.nn.functional as F
from thop.vision import basic_hooks as th_hooks
from torch import Tensor, fx, nn
from torch.nn.modules.batchnorm import _BatchNorm

from config import cfg
from stuffs import broadcast_tensor
from train import AverageMeter

from .big_resnet_ddp import DependencyGroup as DependencyGroup_
from .big_resnet_ddp import (
    DynamicResNetBase,
    GradWatcher,
    MultiBindMethod,
    SliceType,
    TensorWithMeta,
)
from .big_resnet_ddp import FLOPsHelper as Conv2dFLOPsHelper
from .big_resnet_ddp import MaskedWidthProxySpaceMixIn as MaskedWidthProxySpaceMixIn_
from .mobilenet_v3_ddp import FLOPsHelper
from .mobilenet_v3_ddp import FLOPsHelper as LinearFLOPsHelper
from .mobilenet_v3_ddp import (
    MaskedWidthProxySpaceMixIn as MBV3MaskedWidthProxySpaceMixIn_,
)
from .swin import WindowAttention
from .vmamba import (
    SS2D,
    VSSM,
    DropPath,
    LayerNorm2d,
    Linear2d,
    cross_merge_fn,
    cross_scan_fn,
    selective_scan_fn,
)

_GT = TypeVar("_GT")


def get_dep_groups(self, graph: fx.Graph, group_type: Type[_GT]) -> list[_GT]:
    visited = set()
    search_stack = list()
    direction_stack = list()
    dep_groups = list()

    def _fetch_attr(target: str):
        target_atoms = target.split(".")
        attr_itr = self
        for i, atom in enumerate(target_atoms):
            if not hasattr(attr_itr, atom):
                raise RuntimeError(f"Node referenced nonexistent target {'.'.join(target_atoms[:i])}!")
            attr_itr = getattr(attr_itr, atom)
        return attr_itr

    def _check_bound(node: fx.Node):
        if node.op == "call_module":
            module = _fetch_attr(node.target)
            is_bound = issubclass(
                type(module),
                (nn.modules.conv._ConvNd, nn.Linear, Linear2d),
            )

            # Handle depth-wise convolution.
            if isinstance(module, nn.modules.conv._ConvNd) and module.groups != 1:
                assert (
                    module.groups == module.out_channels == module.in_channels
                ), f"Currently, only the depth-wise convolution with the same in/out-channels is supported."
                return False, module

            return (True, module) if is_bound else (False, None)

        return False, None

    def _skip(node: fx.Node) -> bool:
        return node in visited or node in cur_gp_dep

    def _get_siblings(node: fx.Node):
        return node._input_nodes.keys(), node.users.keys()

    @contextlib.contextmanager
    def _direction(in_dir: Literal["forward", "backward"]):
        direction_stack.append(in_dir)
        yield
        direction_stack.pop()

    def _check_direction():
        # TODO: Robust check.
        assert len(direction_stack) > 1, "Exploration is still too shallow to check direction!"
        s_d = direction_stack[0] == "forward"
        e_d = direction_stack[-1] == "backward"
        return s_d and e_d

    def _traverse(
        node: fx.Node,
        gp,
        gp_dep: set[fx.Node],
        is_bound: bool = False,
    ) -> None:
        gp_dep.add(node)

        if is_bound:
            is_bound, module = _check_bound(node)
            assert is_bound, "The entrance node of `_traversal(is_bound=True)` must be a bound node!"
            gp[node.target] = module

        b_traverse, f_traverse = _get_siblings(node)

        def _(next_node: fx.Node):
            if _skip(next_node):
                return

            _is_bound, _module = _check_bound(next_node)
            if _is_bound:
                if not is_bound and _check_direction():
                    gp_dep.add(next_node)
                    gp[next_node.target] = _module
                    if next_node in search_stack:
                        search_stack.remove(next_node)
                else:
                    search_stack.append(next_node)
            else:
                if _module is not None:
                    # For by-passed bound modules, such as the depth-wise convolution.
                    gp[next_node.target] = _module

                _traverse(next_node, gp, gp_dep)

        for prev in b_traverse:
            with _direction("backward"):
                _(prev)

        for follow in f_traverse:
            with _direction("forward"):
                _(follow)

    def _get_first_bound() -> fx.Node:
        for node in graph.nodes:
            if _check_bound(node)[0]:
                return node

    search_stack.append(_get_first_bound())
    while search_stack:
        cur_bound = search_stack.pop()
        cur_group, cur_gp_dep = {}, set()
        _traverse(cur_bound, cur_group, cur_gp_dep, is_bound=True)
        visited.update(cur_gp_dep)
        if cur_group:
            cur_group = group_type(cur_group)
            dep_groups.append(cur_group)

    return dep_groups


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

    return tuple(selected_mixins) + (DynamicVMambaBase,)


def create_dynamic_vmamba(**kwargs):
    class DynamicVMamba(*get_supers()):
        def _post_initialize(self):
            for _super in self.__class__.__bases__:
                if (su_init := getattr(_super, "_post_initialize", None)) is not None:
                    su_init(self)

    # Sanity check, ensure that no attribute is overlapped in different mixins.
    public_attrs = dir(MixIn)
    bases_attrs = [dir(_base) for _base in DynamicVMamba.__bases__][:-1]
    overlapped_attrs = []
    for _attr in dir(DynamicVMamba):
        if _attr not in public_attrs and sum([_attr in _base_attrs for _base_attrs in bases_attrs]) > 1:
            overlapped_attrs.append(_attr)
    if overlapped_attrs:
        raise ValueError(f"Attribute(s) {overlapped_attrs} overlapped in different mixins.")

    return DynamicVMamba


class DynamicVMambaBase(VSSM):
    def __init__(
        self,
        patch_size=4,
        in_chans=3,
        num_classes=1000,
        depths=None,
        dims=None,
        ssm_d_state=16,
        ssm_ratio=2.0,
        ssm_dt_rank="auto",
        ssm_act_layer="silu",
        ssm_conv=3,
        ssm_conv_bias=True,
        ssm_drop_rate=0.0,
        ssm_init="v0",
        forward_type="v2",
        mlp_ratio=4.0,
        mlp_act_layer="gelu",
        mlp_drop_rate=0.0,
        gmlp=False,
        drop_path_rate=0.1,
        patch_norm=True,
        norm_layer="LN",
        downsample_version: str = "v2",
        patchembed_version: str = "v1",
        use_checkpoint=False,
        posembed=False,
        imgsize=224,
        _SS2D=SS2D,
        **kwargs,
    ):
        super().__init__(
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=num_classes,
            depths=depths,
            dims=dims,
            ssm_d_state=ssm_d_state,
            ssm_ratio=ssm_ratio,
            ssm_dt_rank=ssm_dt_rank,
            ssm_act_layer=ssm_act_layer,
            ssm_conv=ssm_conv,
            ssm_conv_bias=ssm_conv_bias,
            ssm_drop_rate=ssm_drop_rate,
            ssm_init=ssm_init,
            forward_type=forward_type,
            mlp_ratio=mlp_ratio,
            mlp_act_layer=mlp_act_layer,
            mlp_drop_rate=mlp_drop_rate,
            gmlp=gmlp,
            drop_path_rate=drop_path_rate,
            patch_norm=patch_norm,
            norm_layer=norm_layer,
            downsample_version=downsample_version,
            patchembed_version=patchembed_version,
            use_checkpoint=use_checkpoint,
            posembed=posembed,
            imgsize=imgsize,
            _SS2D=_SS2D,
            **kwargs,
        )

        self.forward_mode: Literal["teacher", "student"] = "teacher"
        self.stage_list = depths
        self.proxy = None

        for m in self.modules():
            assert not isinstance(m, _BatchNorm), "`BatchNorm` is not supposed to be used in ViT."

        self._post_initialize()

    def forward(self, x: Tensor) -> Tensor:
        if self.forward_mode == "teacher":
            return self._forward_impl_teacher(x)
        elif self.forward_mode == "student":
            return self._forward_impl_student(x)
        else:
            raise ValueError("forward mode must be teacher or student")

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
                ctx = cast(DynamicVMambaBase, args[0])
                assert isinstance(ctx, DynamicVMambaBase), "The first argument must be of `DynamicVMambaBase` type."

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
        x = self.patch_embed(x)
        if self.pos_embed is not None:
            pos_embed = self.pos_embed.permute(0, 2, 3, 1) if not self.channel_first else self.pos_embed
            x = x + pos_embed
        for layer in self.layers:
            x = layer(x)
        x = self.classifier(x)
        return x

    _forward_impl_student = _forward_impl_teacher


class MixIn:
    __DynamicVMamba: str = "Union[MixIn, DynamicVMambaBase]"

    def _post_initialize(self: __DynamicVMamba):
        pass


class MaskedWidthProxySpaceMixIn(MixIn):
    __dimension__ = "w_masked"
    __proxy_space__ = "w_masked"
    __DynamicVMamba = "Union[MaskedWidthProxySpaceMixIn, DynamicVMambaBase]"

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

    if cfg.msk_config.extreme_merge:

        class ExtremeGps(list):
            __ori_gps: list["MaskedWidthProxySpaceMixIn.DependencyGroup"]

            # noinspection PyMethodOverriding
            def index(self, __value) -> int:
                return self.__ori_gps.index(__value)

            def set_ori_gps(self, ori_gps: list["MaskedWidthProxySpaceMixIn.DependencyGroup"]):
                self.__ori_gps = ori_gps

    @dataclass
    class DependencyGroup(DependencyGroup_[nn.Linear | nn.Conv2d | Linear2d]):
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

        if cfg.msk_config.extreme_merge:
            __states__ += ("sub_gps",)
            sub_gps: list["MaskedWidthProxySpaceMixIn.DependencyGroup"] = field(default_factory=list)

        # TODO: Refactor the pickling of `sub_gps`.
        def load_state_dict(self, state):
            try:
                if (s_n := set(state["layers"].keys())) != (c_n := set(self.layers.keys())):
                    warnings.warn(
                        f"Layer names mismatched:\nLoaded: {s_n}\nCurrent: {c_n}\n"
                        f"Check the checkpoint carefully before further processing.",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            except AttributeError:
                self.layers = state["layers"]

            del state["layers"]
            if hasattr(self, "sub_gps"):
                for gp_c, gp_s in zip(self.sub_gps, state["sub_gps"]):
                    gp_c.load_state_dict(gp_s.state_dict())
                del state["sub_gps"]
            [setattr(self, k, v) for k, v in state.items()]

        @property
        def device(self) -> torch.device:
            try:
                rep = next(iter(self.layers.values()))
                if isinstance(rep, (nn.Linear, nn.Conv2d)):
                    return rep.weight.device
                else:
                    assert isinstance(rep, WindowAttention)
                    return rep.qkv.weight.device
            except StopIteration:
                if cfg.msk_config.extreme_merge:
                    return self.sub_gps[0].device
                raise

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

    ForwardMeta = MBV3MaskedWidthProxySpaceMixIn_.ForwardMeta
    _dep_groups: list[DependencyGroup]

    Conv2d = MBV3MaskedWidthProxySpaceMixIn_.Conv2d
    ClsLinear = MaskedWidthProxySpaceMixIn_.Linear

    class Linear2d(Linear2d, MBV3MaskedWidthProxySpaceMixIn_.Linear): ...

    class LayerNorm2d(LayerNorm2d): ...

    class DropPath(DropPath): ...

    class ForwardCoreV2(SS2D.ForwardCoreV2): ...

    class Flatten(nn.Flatten): ...

    Proxy = MaskedWidthProxySpaceMixIn_.Proxy
    SubnetInfo = MaskedWidthProxySpaceMixIn_.SubnetInfo

    _cur_subnet: SubnetInfo
    _pool: list[SubnetInfo] = []

    if cfg.msk_config.ip_dw:
        _cur_depth: tuple[int, ...]

    STECeil = MBV3MaskedWidthProxySpaceMixIn_.STECeil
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

    def sample_subnet(self: __DynamicVMamba, **kwargs) -> SubnetInfo:
        if cfg.msk_config.iterative_pruning:
            return next(self._subnet_sampler)
        elif len(self._pool) < cfg.msk_config.pool_size:
            raise RuntimeError("The pool is not full yet. Please generate anchors first.")
        else:
            # noinspection PyArgumentList
            return DynamicVMambaBase.sample_subnet(self, **kwargs)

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

    _cls_fc_core_forward = MaskedWidthProxySpaceMixIn_._fc_core_forward
    _cls_fc_forward = MultiBindMethod(
        DynamicVMambaBase.student_only(nn.Linear.forward)(
            MaskedWidthProxySpaceMixIn_._fc_forward.__func__.__wrapped__.__wrapped__
        )
    )

    _conv2d_core_forward = MBV3MaskedWidthProxySpaceMixIn_._conv2d_core_forward
    _conv2d_forward = MultiBindMethod(
        DynamicVMambaBase.student_only(nn.Conv2d.forward)(
            MBV3MaskedWidthProxySpaceMixIn_._conv2d_forward.__func__.__wrapped__.__wrapped__
        )
    )
    _conv2d_get_oc_rep = MBV3MaskedWidthProxySpaceMixIn_._conv2d_get_oc_rep
    _conv2d_get_oc_rep_sigmoid = MBV3MaskedWidthProxySpaceMixIn_._conv2d_get_oc_rep_sigmoid
    _conv2d_get_out_indices = MBV3MaskedWidthProxySpaceMixIn_._conv2d_get_out_indices

    @MultiBindMethod
    def _fc2d_core_forward(
        ctx: __DynamicVMamba,
        self: Linear2d,
        input: Tensor,
        in_indices: SliceType = None,
        out_indices: SliceType = None,
    ) -> Tensor:
        weight, bias = self.weight, self.bias
        if out_indices is not None:
            weight = weight[out_indices]
            bias = bias[out_indices] if bias is not None else None
        if in_indices is not None:
            weight = weight[:, in_indices]

        return F.conv2d(input, weight[:, :, None, None], bias)

    @MultiBindMethod
    @DynamicVMambaBase.student_only(Linear2d.forward)
    def _fc2d_forward(
        ctx: __DynamicVMamba,
        self: Linear2d,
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
                expanded_diff_mask = diff_mask[None, :, None, None]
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
                output.numel() / output.size(1),
            )
            ctx._all_soft_flops += soft_flops
            ctx._all_flops += all_flops
            group.gp_flops[self._name] = (soft_flops.item(), all_flops)

            expanded_diff_mask = diff_mask[None, :, None, None]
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
            real_params = input.size(1) * output.size(1) + (output.size(1) if self.bias is not None else 0)
            ctx._param_stat[0] += real_params
            ctx._param_stat[1] += total_params

        return TensorWithMeta(output, forward_meta)

    _fc2d_get_oc_rep = MBV3MaskedWidthProxySpaceMixIn_._fc_get_oc_rep
    _fc2d_get_out_indices = MBV3MaskedWidthProxySpaceMixIn_._fc_get_out_indices

    @MultiBindMethod
    @DynamicVMambaBase.student_only(LayerNorm2d.forward)
    def _ln2d_forward(
        ctx: __DynamicVMamba,
        self: LayerNorm2d,
        input: TensorWithMeta,
    ) -> TensorWithMeta:
        input_tensor, in_meta = input.tensor, input.meta_data
        input_tensor = input_tensor.permute(0, 2, 3, 1)
        # TODO: More generalized case for the `normalized_shape`.
        normalized_shape = input_tensor.size(-1)

        weight, bias = self.weight, self.bias
        in_indices = in_meta.out_indices
        if in_indices is not None:
            weight, bias = weight[in_indices], bias[in_indices]

        output = F.layer_norm(input_tensor, (normalized_shape,), weight, bias, self.eps)

        if ctx._req_param_stat:
            total_params, real_params = 0, 0

            if self.weight is not None:
                total_params += self.weight.numel()
                real_params += output.size(-1)
            if self.bias is not None:
                total_params += self.bias.numel()
                real_params += output.size(-1)

            ctx._param_stat[0] += real_params
            ctx._param_stat[1] += total_params

        return TensorWithMeta(output.permute(0, 3, 1, 2), in_meta)

    @MultiBindMethod
    @DynamicVMambaBase.student_only(DropPath.forward)
    def _dp_forward(
        ctx: __DynamicVMamba,
        self: DropPath,
        input: TensorWithMeta,
    ) -> TensorWithMeta:
        input_tensor, in_meta = input.tensor, input.meta_data
        output = DropPath.forward(self, input_tensor)
        return TensorWithMeta(output, in_meta)

    @MultiBindMethod
    @DynamicVMambaBase.student_only(SS2D.ForwardCoreV2.forward)
    def _s2dfcv2_forward(
        ctx: __DynamicVMamba,
        self: ForwardCoreV2,
        input: TensorWithMeta,
    ) -> TensorWithMeta:
        input_tensor, in_meta = input.tensor, input.meta_data
        in_meta = cast(ctx.ForwardMeta, in_meta)
        in_indices = in_meta.out_indices

        x_proj_weight = self.x_proj_weight[:, :, in_indices]
        dt_projs_weight = self.dt_projs_weight[:, in_indices, :]
        dt_projs_bias = self.dt_projs_bias[:, in_indices]
        A_logs = self.A_logs.view(self.k_group, -1, 1)[:, in_indices, :].view(-1, self.d_state)
        Ds = self.Ds.view(self.k_group, -1)[:, in_indices].view(-1)

        force_fp32 = False
        ssoflex = True
        selective_scan_backend = None
        scan_force_torch = False
        _scan_mode = 0
        delta_softplus = True
        channel_first = self.channel_first
        to_fp32 = lambda *args: (_a.to(torch.float32) for _a in args)

        B, D, H, W = input_tensor.shape
        N = self.d_state
        K, _, R = self.k_group, self.d_inner, self.dt_rank
        L = H * W

        def selective_scan(u, delta, A, B, C, D=None, delta_bias=None, delta_softplus=True):
            return selective_scan_fn(
                u, delta, A, B, C, D, delta_bias, delta_softplus, ssoflex, backend=selective_scan_backend
            )

        x_proj_bias = getattr(self, "x_proj_bias", None)
        xs = cross_scan_fn(
            input_tensor, in_channel_first=True, out_channel_first=True, scans=_scan_mode, force_torch=scan_force_torch
        )
        x_dbl = F.conv1d(
            xs.view(B, -1, L),
            x_proj_weight.view(-1, D, 1),
            bias=(x_proj_bias.view(-1) if x_proj_bias is not None else None),
            groups=K,
        )
        dts, Bs, Cs = torch.split(x_dbl.view(B, K, -1, L), [R, N, N], dim=2)
        if hasattr(self, "dt_projs_weight"):
            dts = F.conv1d(dts.contiguous().view(B, -1, L), dt_projs_weight.view(K * D, -1, 1), groups=K)

        xs = xs.view(B, -1, L)
        dts = dts.contiguous().view(B, -1, L)
        As = -A_logs.to(torch.float).exp()  # (k * c, d_state)
        Ds = Ds.to(torch.float)  # (K * c)
        Bs = Bs.contiguous().view(B, K, N, L)
        Cs = Cs.contiguous().view(B, K, N, L)
        delta_bias = dt_projs_bias.view(-1).to(torch.float)

        if force_fp32:
            xs, dts, Bs, Cs = to_fp32(xs, dts, Bs, Cs)

        ys: torch.Tensor = selective_scan(xs, dts, As, Bs, Cs, Ds, delta_bias, delta_softplus).view(B, K, -1, H, W)

        y: torch.Tensor = cross_merge_fn(
            ys, in_channel_first=True, out_channel_first=True, scans=_scan_mode, force_torch=scan_force_torch
        )

        y = y.view(B, -1, H, W)
        if not channel_first:
            y = y.view(B, -1, H * W).transpose(dim0=1, dim1=2).contiguous().view(B, H, W, -1)  # (B, L, C)

        if ctx._req_param_stat:
            total_params, params = 0, 0

            params += self.x_proj_weight.numel() / self.d_inner * D
            params += self.dt_projs_weight.numel() / self.d_inner * D
            params += self.dt_projs_bias.numel() / self.d_inner * D
            params += self.A_logs.numel() / self.d_inner * D
            params += self.Ds.numel() / self.d_inner * D

            total_params += self.x_proj_weight.numel()
            total_params += self.dt_projs_weight.numel()
            total_params += self.dt_projs_bias.numel()
            total_params += self.A_logs.numel()
            total_params += self.Ds.numel()

            ctx._param_stat[0] += params
            ctx._param_stat[1] += total_params

        if not ctx._req_hard_forward:
            ctx._all_soft_flops += ctx._get_s2dfcv2_flops(self, (B, in_meta.soft_in_channels, H, W))
            ctx._all_flops += ctx._get_s2dfcv2_flops(self, (B, self.d_inner, H, W))

        return TensorWithMeta(y.to(input_tensor.dtype), in_meta)

    @MultiBindMethod
    @DynamicVMambaBase.student_only(nn.Flatten.forward)
    def _flatten_forward(
        ctx: __DynamicVMamba,
        self: Flatten,
        input: TensorWithMeta,
    ) -> TensorWithMeta:
        input_tensor, in_meta = input.tensor, input.meta_data
        return TensorWithMeta(nn.Flatten.forward(self, input_tensor), in_meta)

    def _dp_flops_hook(ctx: __DynamicVMamba, module: DropPath, args, output):
        input = args[0]
        if isinstance(input, TensorWithMeta):
            input = input.tensor

        module.total_ops += input.numel()

    def _s2dfcv2_flops_hook(ctx: __DynamicVMamba, module: ForwardCoreV2, args, output):
        input = args[0]
        if isinstance(input, TensorWithMeta):
            input = input.tensor

        if isinstance(input, (tuple, list)):
            flops = ctx._get_s2dfcv2_flops(module, input)
        else:
            flops = ctx._get_s2dfcv2_flops(module, input.size())

        module.total_ops += flops

    def _get_s2dfcv2_flops(self, module: ForwardCoreV2, in_size: tuple | list):
        B, D, H, W = in_size
        flops = 0
        flops += D * (module.x_proj_weight.numel() / module.d_inner) * (B * H * W)
        flops += module.dt_rank * (D * module.k_group) * (B * H * W)
        flops += 9 * B * (H * W) * (D * module.k_group) * module.d_state + B * (H * W) * (D * module.k_group)
        return flops

    # noinspection PyUnresolvedReferences
    __pre_batch_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__pre_batch_hook
    # noinspection PyUnresolvedReferences
    __student_pre_backward_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__student_pre_backward_hook
    # noinspection PyUnresolvedReferences
    __post_student_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__post_student_hook

    def _post_initialize(self: __DynamicVMamba):
        # Dependency extraction.
        self._dep_groups = self._dependency_extract()

        # Postponed class modification.
        self.ClsLinear._core_forward = self._cls_fc_core_forward
        self.ClsLinear.forward = self._cls_fc_forward
        self.Conv2d._core_forward = self._conv2d_core_forward
        self.Conv2d.forward = self._conv2d_forward
        self.Conv2d._get_oc_rep = self._conv2d_get_oc_rep
        self.Conv2d._get_oc_rep_sigmoid = self._conv2d_get_oc_rep_sigmoid
        self.Conv2d._get_out_indices = self._conv2d_get_out_indices
        self.Linear2d._core_forward = self._fc2d_core_forward
        self.Linear2d.forward = self._fc2d_forward
        self.Linear2d._get_oc_rep = self._fc2d_get_oc_rep
        self.Linear2d._get_out_indices = self._fc2d_get_out_indices
        self.LayerNorm2d.forward = self._ln2d_forward
        self.DropPath.forward = self._dp_forward
        self.ForwardCoreV2.forward = self._s2dfcv2_forward
        self.Flatten.forward = self._flatten_forward

        # Register forward methods to modules.
        for n, m in self.named_modules():
            if isinstance(m, LayerNorm2d):
                m.__class__ = self.LayerNorm2d
            elif isinstance(m, nn.Conv2d) and "patch_embed.0" not in n:
                m.__class__ = self.Conv2d
            elif isinstance(m, DropPath):
                m.__class__ = self.DropPath
            elif isinstance(m, SS2D.ForwardCoreV2):
                m.__class__ = self.ForwardCoreV2
            elif isinstance(m, Linear2d):
                m.__class__ = self.Linear2d
            elif isinstance(m, nn.Linear) and "classifier.head" in n:
                m.__class__ = self.ClsLinear
            elif isinstance(m, nn.Flatten):
                m.__class__ = self.Flatten

        # Register some `torch.nn.functional` functions
        self._register_indexed_torch_functional("gelu")
        self._register_indexed_torch_functional("silu")
        self._register_indexed_torch_functional("dropout")
        self._register_indexed_torch_functional("adaptive_avg_pool2d")

        def _count_linear(module: nn.Linear, input, output):
            input = input[0]
            if isinstance(input, TensorWithMeta):
                input = input.tensor
            if isinstance(output, TensorWithMeta):
                output = output.tensor

            module.total_ops += LinearFLOPsHelper.infer_mask_flops(
                module,
                input.size(-1),
                output.size(-1),
                *(1, 1),
                functools.reduce(operator.mul, input.size()[:-1]),
            )[0]

        def _count_linear2d(module: nn.Linear, input, output):
            input = input[0]
            if isinstance(input, TensorWithMeta):
                input = input.tensor
            if isinstance(output, TensorWithMeta):
                output = output.tensor

            module.total_ops += LinearFLOPsHelper.infer_mask_flops(
                module,
                input.size(1),
                output.size(1),
                *(1, 1),
                input.numel() / input.size(1),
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

        # TODO: GELU, SiLU
        thop.profile = functools.partial(
            thop.profile,
            custom_ops={
                self.LayerNorm2d: self._get_indexed_thop_hook(th_hooks, "count_normalization"),
                nn.AdaptiveAvgPool2d: self._get_indexed_thop_hook(th_hooks, "count_adap_avgpool"),
                self.Linear2d: _count_linear2d,
                self.ClsLinear: _count_linear,
                self.Conv2d: _count_conv2d,
                self.ForwardCoreV2: self._s2dfcv2_flops_hook,
                self.DropPath: self._dp_flops_hook,
            },
        )

        def _fetch_ch(_module: nn.Linear | nn.Conv2d | Linear2d) -> int:
            if isinstance(_module, (nn.Linear, Linear2d)):
                return _module.out_features
            elif isinstance(_module, nn.Conv2d):
                return _module.out_channels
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
            assert isinstance(module, (nn.Linear, nn.Conv2d, Linear2d))
            if isinstance(module, (nn.Linear, Linear2d)):
                max_dim = module.out_features
                _dep_group.l1_order = torch.arange(module.out_features)
            else:
                assert isinstance(module, nn.Conv2d)
                max_dim = module.out_channels
                _dep_group.l1_order = torch.arange(module.out_channels)
            _dep_group.channel_nums, _dep_group.ch_divisor = self._divide_channel(max_dim, ch_divisor)
            _dep_group.order_initialized = torch.tensor(False)
            _dep_group.mask = {}
            _dep_group.to(torch.device(torch.cuda.current_device()))

        cfg.register_pre_batch_hook(self.__pre_batch_hook)
        cfg.register_student_pre_backward_hook(self.__student_pre_backward_hook)
        cfg.register_post_student_hook(self.__post_student_hook)

        if cfg.msk_config.extreme_merge:
            raise NotImplementedError

        if cfg.msk_config.iterative_pruning:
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

            if cfg.msk_config.ip_pool_rand_div:
                self._subnet_sampler._alter_divisor_pool_rand()

            divisor_to_print = " ".join(
                f"{int(gp.ch_divisor)}/{int(gp.channel_nums[-1])}"
                for gp in cast(list[self.DependencyGroup], self._dep_groups)
            )
            cfg.rt_logger.info(f"The divisor/channel of groups: <{divisor_to_print}>")

    def _dependency_extract(self: __DynamicVMamba) -> List[DependencyGroup]:
        class _Tracer(fx.Tracer):
            def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:
                su_is_leaf = super().is_leaf_module(m, module_qualified_name)
                return su_is_leaf or any(isinstance(m, leaf) for leaf in extra_leaf)

        extra_leaf = {SS2D.ForwardCoreV2, DropPath, Linear2d, LayerNorm2d}
        graph = _Tracer().trace(self)
        gps = get_dep_groups(self, graph, self.DependencyGroup)

        new_gps = []
        for gp in gps:
            if "classifier.head" in gp.layers or "patch_embed.0" in gp.layers:
                continue

            new_gps.append(gp)
            for _l in gp.layers.values():
                _l._group = gp

        if cfg.msk_config.merge_gp:
            raise NotImplementedError

        return new_gps

    _divide_channel = MBV3MaskedWidthProxySpaceMixIn_._divide_channel
    _mod_mask_init = MBV3MaskedWidthProxySpaceMixIn_._mod_mask_init
    _decoupled_kl_loss = staticmethod(MBV3MaskedWidthProxySpaceMixIn_._decoupled_kl_loss)
    _solve_mask_border = staticmethod(MBV3MaskedWidthProxySpaceMixIn_._solve_mask_border)

    def _forward_impl_student(self: __DynamicVMamba, x: Tensor) -> Tensor:
        x = self.patch_embed[0](x)
        x = TensorWithMeta(x, self.ForwardMeta(torch.arange(x.size(1), device=x.device)))
        x = self.patch_embed[1:](x)

        if self.pos_embed is not None:
            pos_embed = self.pos_embed.permute(0, 2, 3, 1) if not self.channel_first else self.pos_embed
            x = x + pos_embed

        for i, layer in enumerate(self.layers):
            for j, blk in enumerate(layer.blocks):
                if cfg.msk_config.iterative_pruning and cfg.msk_config.ip_dw and j >= self._cur_depth[i]:
                    break
                x = blk(x)
            x = layer.downsample(x)

        x = self.classifier(x)
        return x


__all__ = ["vit_vmamba"]


def vit_vmamba(**kwargs):
    img_size = cfg.img_size
    patch_size = 4 if img_size == 32 else 8
    return create_dynamic_vmamba(**kwargs)(
        patch_size=patch_size,
        in_chans=3,
        num_classes=cfg.num_classes,
        depths=[2, 2, 5, 2],
        dims=96,
        ssm_d_state=1,
        ssm_ratio=2.0,
        ssm_rank_ratio=2.0,
        ssm_dt_rank="auto",
        ssm_act_layer="silu",
        ssm_conv=3,
        ssm_conv_bias=False,
        ssm_drop_rate=0.0,
        ssm_init="v0",
        forward_type="v05_noz",
        mlp_ratio=4.0,
        mlp_act_layer="gelu",
        mlp_drop_rate=0.0,
        drop_path_rate=float(os.environ.get("VSSM_DROP_PATH", 0.4)),
        patch_norm=True,
        norm_layer="ln2d",
        downsample_version="v3",
        patchembed_version="v2",
        gmlp=False,
        use_checkpoint=False,
        posembed=False,
        imgsize=img_size,
    )


if __name__ == "__main__":
    pass
