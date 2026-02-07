import contextlib
import functools
import itertools
import math
import operator
import types
from collections import defaultdict
from dataclasses import dataclass, field, replace
from types import ModuleType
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

import einops
import einops.layers.torch as einops_torch
import numpy as np
import thop
import torch
import torch.nn.functional as F
from einops import rearrange, repeat
from thop.vision import basic_hooks as th_hooks
from torch import Tensor, einsum, fx, nn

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
    MaskedWidthProxySpaceMixIn as MaskedWidthProxySpaceMixIn_,
)
from .bnit import Attention, ViTBN
from .mobilenet_v3_ddp import (
    FLOPsHelper as LinearFLOPsHelper,
)
from .mobilenet_v3_ddp import (
    MaskedWidthProxySpaceMixIn as MBV3MaskedWidthProxySpaceMixIn_,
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
            is_bound = issubclass(type(module), (nn.modules.conv._ConvNd, Attention, nn.Linear))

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

    return tuple(selected_mixins) + (DynamicViTBase,)


def create_dynamic_vit(**kwargs):
    class DynamicViT(*get_supers()):
        def _post_initialize(self):
            for _super in self.__class__.__bases__:
                if (su_init := getattr(_super, "_post_initialize", None)) is not None:
                    su_init(self)

    # Sanity check, ensure that no attribute is overlapped in different mixins.
    public_attrs = dir(MixIn)
    bases_attrs = [dir(_base) for _base in DynamicViT.__bases__][:-1]
    overlapped_attrs = []
    for _attr in dir(DynamicViT):
        if _attr not in public_attrs and sum([_attr in _base_attrs for _base_attrs in bases_attrs]) > 1:
            overlapped_attrs.append(_attr)
    if overlapped_attrs:
        raise ValueError(f"Attribute(s) {overlapped_attrs} overlapped in different mixins.")

    return DynamicViT


class DynamicViTBase(ViTBN):
    def __init__(
        self,
        *,
        img_size,
        patch_size,
        num_classes,
        dim,
        depth,
        heads,
        mlp_dim_ratio,
        channels,
        dim_head,
        dropout=0.0,
        emb_dropout=0.0,
    ):
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            num_classes=num_classes,
            dim=dim,
            depth=depth,
            heads=heads,
            mlp_dim_ratio=mlp_dim_ratio,
            channels=channels,
            dim_head=dim_head,
            dropout=dropout,
            emb_dropout=emb_dropout,
        )

        self.forward_mode: Literal["teacher", "student"] = "teacher"
        self.stage_list = [
            depth // 3,
        ] * 3
        self.proxy = None

        nn.SyncBatchNorm.convert_sync_batchnorm(self)
        self.apply(lambda _m: setattr(_m, "track_running_stats", False) if isinstance(_m, nn.SyncBatchNorm) else None)

        self._post_initialize()

    # TakeNote: Repeat the definition due to the requirement of the `__global__` during `fx` tracing.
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
                assert isinstance(
                    ctx := cast(DynamicViTBase, args[0]), DynamicViTBase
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
        x = self.to_patch_embedding(x)

        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, "() n d -> b n d", b=b)

        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, : (n + 1)]
        x = self.dropout(x)

        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)

        return self.mlp_head(x[:, 0])

    _forward_impl_student = _forward_impl_teacher


class MixIn:
    __DynamicViT: str = "Union[MixIn, DynamicViTBase]"

    def _post_initialize(self: __DynamicViT):
        pass


class MaskedWidthProxySpaceMixIn(MixIn):
    __dimension__ = "w_masked"
    __proxy_space__ = "w_masked"
    __DynamicViT = "Union[MaskedWidthProxySpaceMixIn, DynamicViTBase]"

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
    class DependencyGroup(DependencyGroup_[Attention | nn.Linear]):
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
            prune_metric: defaultdict[str, AverageMeter] = field(default_factory=lambda: defaultdict(AverageMeter))
            sub_flops: float = field(default=1.0)

        @property
        def device(self) -> torch.device:
            rep = next(iter(self.layers.values()))
            if isinstance(rep, nn.Linear):
                return rep.weight.device
            else:
                assert isinstance(rep, Attention)
                return rep.to_qkv.weight.device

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
    class ForwardMeta(MBV3MaskedWidthProxySpaceMixIn_.ForwardMeta):
        attn_out_channels: Optional[float] = field(default=None)

    _dep_groups: list[DependencyGroup]

    Linear = MBV3MaskedWidthProxySpaceMixIn_.Linear
    ClsLinear = MaskedWidthProxySpaceMixIn_.Linear
    SyncBatchNorm = MaskedWidthProxySpaceMixIn_.SyncBatchNorm

    class Attention(Attention):
        _name: str
        _group: "MaskedWidthProxySpaceMixIn.DependencyGroup"
        total_ops: float
        tmp_flops: float

        def _get_oc_rep(
            self,
            input: Tensor,
            in_meta: "MaskedWidthProxySpaceMixIn.ForwardMeta",
            dep_info: "MaskedWidthProxySpaceMixIn.DependencyInfo",
        ) -> int | Tensor:
            """
            Return a representative for output head numbers in the form of either an `int` or a `Tensor`.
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

    Proxy = MaskedWidthProxySpaceMixIn_.Proxy
    SubnetInfo = MaskedWidthProxySpaceMixIn_.SubnetInfo

    _cur_subnet: SubnetInfo
    _pool: list[SubnetInfo] = []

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

    def sample_subnet(self: __DynamicViT, **kwargs) -> SubnetInfo:
        if cfg.msk_config.iterative_pruning:
            return next(self._subnet_sampler)
        elif len(self._pool) < cfg.msk_config.pool_size:
            raise RuntimeError("The pool is not full yet. Please generate anchors first.")
        else:
            # noinspection PyArgumentList
            return DynamicViTBase.sample_subnet(self, **kwargs)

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
    _fc_forward = MultiBindMethod(
        DynamicViTBase.student_only(nn.Linear.forward)(
            MBV3MaskedWidthProxySpaceMixIn_._fc_forward.__func__.__wrapped__.__wrapped__
        )
    )
    _fc_get_oc_rep = MBV3MaskedWidthProxySpaceMixIn_._fc_get_oc_rep
    _fc_get_out_indices = MBV3MaskedWidthProxySpaceMixIn_._fc_get_out_indices

    _cls_fc_core_forward = MaskedWidthProxySpaceMixIn_._fc_core_forward
    _cls_fc_forward = MultiBindMethod(
        DynamicViTBase.student_only(nn.Linear.forward)(
            MaskedWidthProxySpaceMixIn_._fc_forward.__func__.__wrapped__.__wrapped__
        )
    )

    _sync_bn_core_forward = MaskedWidthProxySpaceMixIn_._sync_bn_core_forward
    _sync_bn_forward = MultiBindMethod(
        DynamicViTBase.student_only(nn.SyncBatchNorm.forward)(
            MaskedWidthProxySpaceMixIn_._sync_bn_forward.__func__.__wrapped__.__wrapped__
        )
    )

    @staticmethod
    def _cal_attn_flops(b: int, nq: int, nk: int, d: int, h: int | Tensor):
        # TODO: Simplify the calculation of FLOPs.
        total_flops: int | Tensor = 0

        # Q * K -> A: batch * (mul + add)
        total_flops += b * nq * nk * h * (d + (d - 1))

        # Scaling
        total_flops += b * nq * nk * h

        # Softmax: batch * (exp + add + div)
        total_flops += b * nq * h * (nk + (nk - 1) + nk)

        # A * V: batch * (mul + add)
        total_flops += b * nq * d * h * (nk + (nk - 1))

        return total_flops

    @MultiBindMethod
    @DynamicViTBase.student_only(Attention.forward)
    def _attn_forward(
        ctx: __DynamicViT,
        self: Attention,
        input: TensorWithMeta,
    ) -> TensorWithMeta:
        in_meta: ctx.ForwardMeta
        input, in_meta = input.tensor, input.meta_data
        group: ctx.DependencyGroup = self._group
        dep_info: Optional[ctx.DependencyInfo] = group.dep_info

        """ Handling `to_qkv` """

        req_soft_fd = ctx._req_soft_forward or (cfg.msk_config.solidify and not group.solidified[ctx._cur_subnet.idx])
        use_relu_mask = cfg.msk_config.relu_mask or (
            cfg.msk_config.solidify and cfg.msk_config.solidify_relu and group.solidified[ctx._cur_subnet.idx]
        )

        if dep_info.out_indices is None:
            if cfg.msk_config.iterative_pruning:
                dep_info.soft_out_channels = dep_info.soft_out_channels * self.dim_head
                soft_out_channels = int(dep_info.soft_out_channels.item())
                ctx._cur_subnet.proxy[self._name] = soft_out_channels
                ctx._cur_subnet.proxy._cur[ctx._dep_groups.index(group)] = soft_out_channels
                hard_mask_single = torch.zeros(self.inner_dim, device=input.device, dtype=torch.float32)
                hard_mask_single[:soft_out_channels] = 1.0
                dep_info.diff_mask = hard_mask_single[None, :].repeat(3, 1).flatten()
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

        in_indices = in_meta.out_indices

        # Unified output calculation for both hard/soft forward
        weight, bias = self.to_qkv.weight, self.to_qkv.bias
        if out_indices is not None:
            weight = weight[out_indices]
            bias = bias[out_indices] if bias is not None else None
        if in_indices is not None:
            weight = weight[:, in_indices]
        output = F.linear(input, weight, bias)
        output_ch_num = output.size(-1) // 3
        out_indices = out_indices[:output_ch_num]

        post_attn_mask = cfg.msk_config.post_attn_mask

        soft_flops = 0
        all_flops = 0
        if ctx._req_hard_forward:
            forward_meta = ctx.ForwardMeta(out_indices)
            if req_soft_fd:
                expanded_diff_mask = diff_mask[(None,) * (output.ndim - 1) + (slice(None, None, None),)]
                if use_relu_mask:
                    forward_meta = ctx.ForwardMeta(
                        out_indices,
                        mask=expanded_diff_mask[
                            (slice(None, None, None),) * (output.ndim - 1) + (slice(None, output_ch_num, None),)
                        ],
                    )
                elif not post_attn_mask:
                    output = output * expanded_diff_mask
        else:
            soft_in_channels = in_meta.soft_in_channels
            if soft_in_channels is None:  # Handle the first block conv layer
                soft_in_channels = self.to_qkv.in_features
            soft_out_channels = dep_info.soft_out_channels
            soft_flops, all_flops = LinearFLOPsHelper.infer_mask_flops(
                self.to_qkv,
                soft_in_channels,
                soft_out_channels * 3,
                *(1, 1),
                functools.reduce(operator.mul, output.size()[:-1]),
            )

            expanded_diff_mask = diff_mask[(None,) * (output.ndim - 1) + (slice(None, None, None),)]
            if use_relu_mask:
                forward_meta = ctx.ForwardMeta(
                    out_indices,
                    soft_out_channels,
                    expanded_diff_mask[
                        (slice(None, None, None),) * (output.ndim - 1) + (slice(None, output_ch_num, None),)
                    ],
                    self._name,
                )
            else:
                if not post_attn_mask:
                    output = output * expanded_diff_mask
                forward_meta = ctx.ForwardMeta(out_indices, soft_out_channels)

        if ctx._req_param_stat:
            total_params = self.to_qkv.weight.numel() + (
                self.to_qkv.bias.numel() if self.to_qkv.bias is not None else 0
            )
            real_params = input.size(-1) * output.size(-1) + (output.size(-1) if self.to_qkv.bias is not None else 0)
            ctx._param_stat[0] += real_params
            ctx._param_stat[1] += total_params

        """ Handling QKV inner product """

        qkv = output.chunk(3, dim=-1)
        oh_num = output_ch_num // self.dim_head
        q, k, v = map(
            lambda t: rearrange(t, "b n (h d) -> b h n d", h=oh_num, d=self.dim_head),
            qkv,
        )

        dots = einsum("b h i d, b h j d -> b h i j", q, k) * self.scale
        attn = self.attend(dots)
        # TODO: The V in attention may possess an individual mask out of the Q and K.
        output = cast(torch.Tensor, einsum("b h i j, b h j d -> b h i d", attn, v))
        output = rearrange(output, "b h n d -> b n (h d)")

        if (not ctx._req_hard_forward or req_soft_fd) and not use_relu_mask and post_attn_mask:
            # noinspection PyUnboundLocalVariable
            output = (
                output
                * expanded_diff_mask[
                    (slice(None, None, None),) * (output.ndim - 1) + (slice(None, output_ch_num, None),)
                ]
            )

        # Accumulate FLOPs of QKV inner product.
        if not ctx._req_hard_forward:
            b, _, nq, d = q.shape
            _, _, nk, _ = k.shape
            soft_out_heads = dep_info.soft_out_channels / self.dim_head

            soft_flops += ctx._cal_attn_flops(b, nq, nk, d, soft_out_heads)
            all_flops += ctx._cal_attn_flops(b, nq, nk, d, self.heads)
            ctx._all_soft_flops += soft_flops
            ctx._all_flops += all_flops
            group.gp_flops[self._name] = (soft_flops.item(), all_flops)

        """ Handling `to_out` """

        output = cast(TensorWithMeta, self.to_out(TensorWithMeta(output, forward_meta)))
        out_i: ctx.ForwardMeta
        output, out_i = output.tensor, output.meta_data
        return TensorWithMeta(output, replace(out_i, attn_out_channels=output_ch_num))

    @MultiBindMethod
    def _attn_get_oc_rep(
        ctx: __DynamicViT,
        self: Attention,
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
        expanded_prob_single = ctx._gw.watch(
            torch.repeat_interleave(keep_prob, gp.repeat_nums * self.dim_head),
            f"{self._name}<get_oc_rep>: expanded_prob",
        )
        expanded_prob = expanded_prob_single[None, :].repeat(3, 1).flatten()

        ch_divisor = cfg.msk_config.attn_ceil_divisor
        if ch_divisor == "same":
            ch_divisor = gp.ch_divisor

        soft_out_heads = ctx.STECeil.apply(torch.dot(norm_mask, gp.channel_nums.float()), ch_divisor, self.heads)
        soft_out_channels = soft_out_heads * self.dim_head
        hard_mask_single = torch.zeros(self.inner_dim, dtype=torch.float32, device=input.device)
        hard_mask_single[: int(soft_out_channels.item())] = 1.0
        hard_mask = hard_mask_single[None, :].repeat(3, 1).flatten()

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
    def _attn_get_out_indices(
        ctx: __DynamicViT,
        self: Attention,
        input: Tensor,
        in_meta: ForwardMeta,
        dep_info: DependencyInfo,
        new_out: Tensor,
    ) -> SliceType:
        """
        Return the importance order of the channels. Note that it is not the output indices.
        """
        if cfg.msk_config.trivial_l1_order:
            return torch.arange(self.inner_dim * 3, device=input.device)

        gp = cast(ctx.DependencyGroup, self._group)

        fix_l1_order = cfg.msk_config.fix_l1_order
        if fix_l1_order and gp.order_initialized:
            return gp.l1_order

        weight = rearrange(
            self.to_qkv.weight.detach(),
            "(c h d) i -> h (c d i)",
            c=3,
            h=self.heads,
            d=self.dim_head,
        )
        weight_l1 = weight.abs().sum(dim=-1)
        h_order = torch.argsort(weight_l1, descending=True)
        l1_order_single = torch.cat(
            [
                torch.arange(
                    i * self.dim_head,
                    (i + 1) * self.dim_head,
                    device=self.to_qkv.weight.device,
                )
                for i in h_order
            ],
            dim=0,
        )
        l1_order = torch.cat([l1_order_single + i * self.inner_dim for i in range(3)], dim=0)

        if fix_l1_order:
            gp.l1_order.copy_(l1_order)
            gp.order_initialized = torch.ones_like(gp.order_initialized, dtype=torch.bool)

        return l1_order

    def _attn_flops_hook(ctx: __DynamicViT, module: Attention, args, output):
        total_flops = 0

        # The FLOPs of `to_qkv`
        input = args[0]

        if isinstance(input, TensorWithMeta):
            assert isinstance(output, TensorWithMeta)
            meta: ctx.ForwardMeta
            input = input.tensor
            meta = output.meta_data
            oc = meta.attn_out_channels * 3
            oh = meta.attn_out_channels // module.dim_head
        else:
            oc = module.to_qkv.out_features
            oh = module.heads

        total_flops += LinearFLOPsHelper.infer_mask_flops(
            module.to_qkv,
            input.size(-1),
            oc,
            *(1, 1),
            functools.reduce(operator.mul, input.size()[:-1]),
        )[0]

        # The FLOPs of QKV inner product
        b, n, _ = input.shape
        # TODO: What if not self-attention?
        total_flops += ctx._cal_attn_flops(b, n, n, module.dim_head, oh)

        # For the out-projection linear
        total_flops += module.to_out[0].total_ops if isinstance(module.to_out, nn.Sequential) else 0

        module.total_ops += total_flops

    # noinspection PyUnresolvedReferences
    __pre_batch_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__pre_batch_hook
    # noinspection PyUnresolvedReferences
    __student_pre_backward_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__student_pre_backward_hook
    # noinspection PyUnresolvedReferences
    __post_student_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__post_student_hook

    def _post_initialize(self: __DynamicViT):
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
        self.Attention.forward = self._attn_forward
        self.Attention._get_oc_rep = self._attn_get_oc_rep
        self.Attention._get_out_indices = self._attn_get_out_indices

        # Register forward methods to modules.
        for n, m in self.named_modules():
            if isinstance(m, nn.SyncBatchNorm):
                m.__class__ = self.SyncBatchNorm
            elif isinstance(m, nn.Linear):
                if "to_qkv" in n:
                    continue
                elif "mlp_head" in n:
                    m.__class__ = self.ClsLinear
                else:
                    m.__class__ = self.Linear
            elif isinstance(m, Attention):
                m.__class__ = self.Attention

        # Register some `torch.nn.functional` functions
        self._register_indexed_torch_functional("gelu")
        self._register_indexed_torch_functional("dropout")

        # Alter some `thop` hooks
        # TODO: Add FLOPs hooks for `GELU`.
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

        thop.profile = functools.partial(
            thop.profile,
            custom_ops={
                self.SyncBatchNorm: self._get_indexed_thop_hook(th_hooks, "count_normalization"),
                nn.Softmax: self._get_indexed_thop_hook(th_hooks, "zero_ops"),
                nn.Linear: self._get_indexed_thop_hook(th_hooks, "zero_ops"),
                self.Linear: _count_linear,
                self.ClsLinear: _count_linear,
                self.Attention: self._attn_flops_hook,
            },
        )

        def _fetch_ch(_module: Attention | nn.Linear) -> int:
            if isinstance(_module, Attention):
                return _module.inner_dim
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
            assert isinstance(module, (Attention, nn.Linear))
            # TODO: Other dimensions for `Attention` except `heads`.
            max_dim = module.out_features if isinstance(module, nn.Linear) else module.heads
            _dep_group.channel_nums, _dep_group.ch_divisor = self._divide_channel(max_dim, ch_divisor)
            _dep_group.l1_order = torch.arange(
                module.out_features if isinstance(module, nn.Linear) else module.inner_dim * 3
            )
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

    def _dependency_extract(self: __DynamicViT) -> List[DependencyGroup]:
        class _Tracer(fx.Tracer):
            def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:
                su_is_leaf = super().is_leaf_module(m, module_qualified_name)
                return su_is_leaf or any(isinstance(m, leaf) for leaf in extra_leaf)

        def _extend_extra_nn_module(single: set[Type[nn.Module]], modules: set[ModuleType]):
            return single | {
                value
                for name, value in itertools.chain(*[m.__dict__.items() for m in modules])
                if not name.startswith("_") and isinstance(value, type) and issubclass(value, nn.Module)
            }

        extra_leaf = _extend_extra_nn_module({Attention}, {einops_torch})
        graph = _Tracer(autowrap_modules=cast(tuple[ModuleType], (math, einops))).trace(self)
        gps = get_dep_groups(self, graph, self.DependencyGroup)

        new_gps = []
        for gp in gps:
            if "mlp_head.1" in gp.layers:
                continue

            if "to_patch_embedding.1" in gp.layers:
                new_gp = self.DependencyGroup({})
                for name, layer in gp.layers.items():
                    if isinstance(layer, Attention):
                        assert not isinstance(layer.to_out, nn.Identity)
                        new_gp.layers[name + ".to_out.0"] = layer.to_out[0]

                        # Additional attention-only group.
                        attn_gp = self.DependencyGroup({name: layer})
                        new_gps.append(attn_gp)
                        cast(self.Attention, layer)._group = attn_gp
                    else:
                        new_gp.layers[name] = layer
                gp = new_gp

            new_gps.append(gp)
            for l in gp.layers.values():
                l._group = gp

        return new_gps

    _divide_channel = MBV3MaskedWidthProxySpaceMixIn_._divide_channel
    _mod_mask_init = MBV3MaskedWidthProxySpaceMixIn_._mod_mask_init
    _decoupled_kl_loss = staticmethod(MBV3MaskedWidthProxySpaceMixIn_._decoupled_kl_loss)
    _solve_mask_border = staticmethod(MBV3MaskedWidthProxySpaceMixIn_._solve_mask_border)

    def _forward_impl_student(self: __DynamicViT, x: Tensor) -> Tensor:
        x = self.to_patch_embedding[0](x)
        x = TensorWithMeta(x, self.ForwardMeta(torch.arange(x.size(-1), device=x.device)))
        x = cast(TensorWithMeta, self.to_patch_embedding[1](x))

        x, x_meta = x.tensor, x.meta_data
        b, n, _ = x.shape

        cls_tokens = repeat(self.cls_token, "() n d -> b n d", b=b)
        cls_tokens = cls_tokens[:, :, x_meta.out_indices]

        x = torch.cat((cls_tokens, x), dim=1)
        x += self.pos_embedding[:, : (n + 1)][:, :, x_meta.out_indices]
        x = self.dropout(x)

        x = TensorWithMeta(x, x_meta)
        x = self.stage1(x)
        x = self.stage2(x)
        x = cast(TensorWithMeta, self.stage3(x))
        x, x_meta = x.tensor, x.meta_data
        x = x[:, 0]

        return self.mlp_head(TensorWithMeta(x, x_meta))


__all__ = ["bnit"]


def bnit(**kwargs):
    img_size = cfg.img_size
    patch_size = 4 if img_size == 32 else 8
    return create_dynamic_vit(**kwargs)(
        img_size=img_size,
        patch_size=patch_size,
        num_classes=cfg.num_classes,
        dim=192,
        depth=9,
        heads=12,
        mlp_dim_ratio=2,
        channels=3,
        dim_head=16,
    )


if __name__ == "__main__":
    pass
