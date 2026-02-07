import contextlib
import functools
import math
import operator
import os
import types
import warnings
from collections import defaultdict
from dataclasses import dataclass, field, replace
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
from einops import rearrange
from thop.vision import basic_hooks as th_hooks
from torch import Tensor, fx, nn
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils import checkpoint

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
    MaskedWidthProxySpaceMixIn as MaskedWidthProxySpaceMixIn_,
)
from .mobilenet_v3_ddp import (
    FLOPsHelper as LinearFLOPsHelper,
)
from .mobilenet_v3_ddp import (
    MaskedWidthProxySpaceMixIn as MBV3MaskedWidthProxySpaceMixIn_,
)
from .swin import (
    BasicLayer,
    PatchEmbed,
    PatchMerging,
    SwinTransformer,
    SwinTransformerBlock,
    WindowAttention,
    window_partition,
    window_reverse,
)
from .vit_ddp import MaskedWidthProxySpaceMixIn as ViTMaskedWidthProxySpaceMixIn_

_GT = TypeVar("_GT")


@contextlib.contextmanager
def modified_environ(*remove, **update):
    """
    Temporarily updates the ``os.environ`` dictionary in-place.

    The ``os.environ`` dictionary is updated in-place so that the modification
    is sure to work in all situations.

    :param remove: Environment variables to remove.
    :param update: Dictionary of environment variables and values to add/update.
    """
    env = os.environ
    update = update or {}
    remove = remove or []

    # List of environment variables being updated or removed.
    stomped = (set(update.keys()) | set(remove)) & set(env.keys())
    # Environment variables and values to restore on exit.
    update_after = {k: env[k] for k in stomped}
    # Environment variables and values to remove on exit.
    remove_after = frozenset(k for k in update if k not in env)

    try:
        env.update(update)
        [env.pop(k, None) for k in remove]
        yield
    finally:
        env.update(update_after)
        [env.pop(k) for k in remove_after]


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
                (nn.modules.conv._ConvNd, nn.Linear, WindowAttention, PatchMerging),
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

    return tuple(selected_mixins) + (DynamicSwinBase,)


def create_dynamic_swin(**kwargs):
    class DynamicSwin(*get_supers()):
        def _post_initialize(self):
            for _super in self.__class__.__bases__:
                if (su_init := getattr(_super, "_post_initialize", None)) is not None:
                    su_init(self)

    # Sanity check, ensure that no attribute is overlapped in different mixins.
    public_attrs = dir(MixIn)
    bases_attrs = [dir(_base) for _base in DynamicSwin.__bases__][:-1]
    overlapped_attrs = []
    for _attr in dir(DynamicSwin):
        if _attr not in public_attrs and sum([_attr in _base_attrs for _base_attrs in bases_attrs]) > 1:
            overlapped_attrs.append(_attr)
    if overlapped_attrs:
        raise ValueError(f"Attribute(s) {overlapped_attrs} overlapped in different mixins.")

    return DynamicSwin


class DynamicSwinBase(SwinTransformer):
    def __init__(
        self,
        img_size=224,
        patch_size=4,
        in_chans=3,
        num_classes=1000,
        embed_dim=96,
        depths=None,
        num_heads=None,
        window_size=7,
        mlp_ratio=4.0,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.1,
        norm_layer=nn.LayerNorm,
        patch_norm=True,
        use_checkpoint=False,
    ):
        super().__init__(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=in_chans,
            num_classes=num_classes,
            embed_dim=embed_dim,
            depths=depths,
            num_heads=num_heads,
            window_size=window_size,
            mlp_ratio=mlp_ratio,
            qkv_bias=qkv_bias,
            qk_scale=qk_scale,
            drop_rate=drop_rate,
            attn_drop_rate=attn_drop_rate,
            drop_path_rate=drop_path_rate,
            norm_layer=norm_layer,
            patch_norm=patch_norm,
            use_checkpoint=use_checkpoint,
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
                ctx = cast(DynamicSwinBase, args[0])
                assert isinstance(ctx, DynamicSwinBase), "The first argument must be of `DynamicWideResNetBase` type."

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

        x = x + self.absolute_pos_embed
        x = self.pos_drop(x)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)  # B L C
        x = self.avgpool(x.transpose(1, 2))  # B C 1
        x = torch.flatten(x, 1)
        x = self.head(x)

        return x

    _forward_impl_student = _forward_impl_teacher


class MixIn:
    __DynamicSwin: str = "Union[MixIn, DynamicSwinBase]"

    def _post_initialize(self: __DynamicSwin):
        pass


class MaskedWidthProxySpaceMixIn(MixIn):
    __dimension__ = "w_masked"
    __proxy_space__ = "w_masked"
    __DynamicSwin = "Union[MaskedWidthProxySpaceMixIn, DynamicSwinBase]"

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
    class DependencyGroup(DependencyGroup_[WindowAttention | nn.Linear | nn.Conv2d]):
        __states__ = (
            "l1_order",
            "order_initialized",
            "mask",
            "head_l1_order",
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
        head_l1_order: Optional[Tensor] = field(default=None)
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
            if self.head_l1_order is not None:
                self.head_l1_order = self.head_l1_order.to(device)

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

    Conv2d = MBV3MaskedWidthProxySpaceMixIn_.Conv2d
    Linear = MBV3MaskedWidthProxySpaceMixIn_.Linear
    ClsLinear = MaskedWidthProxySpaceMixIn_.Linear
    LayerNorm = ViTMaskedWidthProxySpaceMixIn_.LayerNorm

    class WindowAttention(WindowAttention):
        _name: str
        _group: "MaskedWidthProxySpaceMixIn.DependencyGroup"
        total_ops: float

        def _get_oc_rep(
            self,
            input: Tensor,
            in_meta: "MaskedWidthProxySpaceMixIn.ForwardMeta",
            dep_info: "MaskedWidthProxySpaceMixIn.DependencyInfo",
        ) -> tuple[Tensor, Tensor]:
            """
            Return a representative for output head numbers in the form of `Tensor`.
            """
            ...

        def _get_out_indices(
            self,
            input: Tensor,
            in_meta: "MaskedWidthProxySpaceMixIn.ForwardMeta",
            dep_info: "MaskedWidthProxySpaceMixIn.DependencyInfo",
            new_out: int | Tensor,
        ) -> tuple[SliceType, SliceType]:
            """
            Return a representative for output indices in the form of either the order of output channels or a `slice`.
            """
            ...

    class SwinTransformerBlock(SwinTransformerBlock): ...

    class PatchMerging(PatchMerging): ...

    class PatchEmbed(PatchEmbed): ...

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

    def sample_subnet(self: __DynamicSwin, **kwargs) -> SubnetInfo:
        if cfg.msk_config.iterative_pruning:
            return next(self._subnet_sampler)
        elif len(self._pool) < cfg.msk_config.pool_size:
            raise RuntimeError("The pool is not full yet. Please generate anchors first.")
        else:
            # noinspection PyArgumentList
            return DynamicSwinBase.sample_subnet(self, **kwargs)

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
        DynamicSwinBase.student_only(nn.Linear.forward)(
            MBV3MaskedWidthProxySpaceMixIn_._fc_forward.__func__.__wrapped__.__wrapped__
        )
    )
    _fc_get_oc_rep = MBV3MaskedWidthProxySpaceMixIn_._fc_get_oc_rep
    _fc_get_out_indices = MBV3MaskedWidthProxySpaceMixIn_._fc_get_out_indices

    _cls_fc_core_forward = MaskedWidthProxySpaceMixIn_._fc_core_forward
    _cls_fc_forward = MultiBindMethod(
        DynamicSwinBase.student_only(nn.Linear.forward)(
            MaskedWidthProxySpaceMixIn_._fc_forward.__func__.__wrapped__.__wrapped__
        )
    )

    _conv2d_core_forward = MBV3MaskedWidthProxySpaceMixIn_._conv2d_core_forward
    _conv2d_forward = MultiBindMethod(
        DynamicSwinBase.student_only(nn.Conv2d.forward)(
            MBV3MaskedWidthProxySpaceMixIn_._conv2d_forward.__func__.__wrapped__.__wrapped__
        )
    )
    _conv2d_get_oc_rep = MBV3MaskedWidthProxySpaceMixIn_._conv2d_get_oc_rep
    _conv2d_get_oc_rep_sigmoid = MBV3MaskedWidthProxySpaceMixIn_._conv2d_get_oc_rep_sigmoid
    _conv2d_get_out_indices = MBV3MaskedWidthProxySpaceMixIn_._conv2d_get_out_indices

    _ln_forward = MultiBindMethod(
        DynamicSwinBase.student_only(nn.LayerNorm.forward)(
            ViTMaskedWidthProxySpaceMixIn_._ln_forward.__func__.__wrapped__.__wrapped__
        )
    )

    @MultiBindMethod
    @DynamicSwinBase.student_only(SwinTransformerBlock.forward)
    def _block_forward(
        ctx: __DynamicSwin,
        self: SwinTransformerBlock,
        x: TensorWithMeta,
    ) -> TensorWithMeta:
        x_tensor, in_meta = x.tensor, x.meta_data
        B, L, C = x_tensor.shape
        H = int(math.sqrt(L))

        shortcut = x
        x = self.norm1(x)
        x_tensor, in_meta = x.tensor, x.meta_data
        x = x_tensor.view(B, H, H, C)

        if self.shift_size > 0:
            shifted_x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        else:
            shifted_x = x

        x_windows = window_partition(shifted_x, self.window_size)
        x_windows = x_windows.view(-1, self.window_size * self.window_size, C)

        x_windows = TensorWithMeta(x_windows, in_meta)
        attn_windows = self.attn(x_windows, mask=self.attn_mask)

        attn_windows, in_meta = attn_windows.tensor, attn_windows.meta_data
        attn_windows = attn_windows.view(-1, self.window_size, self.window_size, C)
        shifted_x = window_reverse(attn_windows, self.window_size, H, H)

        if self.shift_size > 0:
            x = torch.roll(shifted_x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        else:
            x = shifted_x
        x = x.view(B, L, C)

        x = TensorWithMeta(x, in_meta)
        x = shortcut + self.drop_path(x)
        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x

    @MultiBindMethod
    @DynamicSwinBase.student_only(PatchMerging.forward)
    def _patch_merging_forward(
        ctx: __DynamicSwin,
        self: PatchMerging,
        x: TensorWithMeta,
    ) -> TensorWithMeta:
        H, W = self.input_resolution
        in_meta: ctx.ForwardMeta
        x_tensor, in_meta = x.tensor, x.meta_data
        B, L, C = x_tensor.shape
        x = x_tensor.view(B, H, W, C)

        x0 = x[:, 0::2, 0::2, :]
        x1 = x[:, 1::2, 0::2, :]
        x2 = x[:, 0::2, 1::2, :]
        x3 = x[:, 1::2, 1::2, :]
        x = torch.cat([x0, x1, x2, x3], -1)
        x = x.view(B, -1, 4 * C)

        out_indices = in_meta.out_indices
        # noinspection PyTypeChecker
        out_indices_cat = (
            torch.cat([out_indices + i * self.dim for i in range(4)], dim=0) if out_indices is not None else None
        )

        new_soft_in_channels = None if in_meta.soft_in_channels is None else torch.mul(in_meta.soft_in_channels, 4)
        x = TensorWithMeta(
            x,
            replace(
                in_meta,
                out_indices=out_indices_cat,
                soft_in_channels=new_soft_in_channels,
            ),
        )
        x = self.norm(x)
        x = self.reduction(x)

        return x

    @MultiBindMethod
    @DynamicSwinBase.student_only(PatchEmbed.forward)
    def _patch_embed_forward(
        ctx: __DynamicSwin,
        self: PatchEmbed,
        x: Tensor,
    ) -> TensorWithMeta:
        x = TensorWithMeta(x, ctx.ForwardMeta(torch.arange(x.size(1), device=x.device)))
        x = self.proj(x)
        x, in_meta = x.tensor, x.meta_data
        x = x.flatten(2).transpose(1, 2)
        x = TensorWithMeta(x, in_meta)
        if self.norm is not None:
            x = self.norm(x)
        return x

    @MultiBindMethod
    @DynamicSwinBase.student_only(WindowAttention.forward)
    def _attn_forward(
        ctx: __DynamicSwin,
        self: WindowAttention,
        x: TensorWithMeta,
        mask: Optional[Tensor] = None,
    ) -> TensorWithMeta:
        in_meta: ctx.ForwardMeta
        input, in_meta = x.tensor, x.meta_data
        group: ctx.DependencyGroup = self._group
        dep_info: Optional[ctx.DependencyInfo] = group.dep_info

        """ Handling `qkv` """

        req_soft_fd = ctx._req_soft_forward or (cfg.msk_config.solidify and not group.solidified[ctx._cur_subnet.idx])
        use_relu_mask = cfg.msk_config.relu_mask or (
            cfg.msk_config.solidify and cfg.msk_config.solidify_relu and group.solidified[ctx._cur_subnet.idx]
        )

        if dep_info.out_indices is None:
            if cfg.msk_config.iterative_pruning:
                if cfg.msk_config.attn_wd_rep == "head_num":
                    dep_info.soft_out_channels, soft_out_heads = (
                        dep_info.soft_out_channels * (self.dim // self.num_heads),
                        dep_info.soft_out_channels,
                    )
                    # noinspection PyUnresolvedReferences
                    soft_out_channels = int(dep_info.soft_out_channels.item())
                    soft_out_heads = int(soft_out_heads.item())
                    hard_mask_single = torch.zeros(self.dim, dtype=torch.float32, device=input.device)
                    hard_mask_single[:soft_out_channels] = 1.0
                    hard_mask_head = torch.zeros(self.num_heads, dtype=torch.float32, device=input.device)
                    hard_mask_head[:soft_out_heads] = 1.0
                    dep_info.diff_mask, dep_info.head_diff_mask = (
                        hard_mask_single[None, :].repeat(3, 1).flatten(),
                        hard_mask_head,
                    )
                elif cfg.msk_config.attn_wd_rep == "head_dim":
                    dim_head = self.dim // self.num_heads
                    dep_info.soft_out_channels, int_soft_out_head_dim = (
                        dep_info.soft_out_channels * self.num_heads,
                        dep_info.soft_out_channels,
                    )
                    # noinspection PyUnresolvedReferences
                    soft_out_channels = int(dep_info.soft_out_channels.item())
                    int_soft_out_head_dim = int(int_soft_out_head_dim.item())
                    hard_mask_single = torch.zeros(self.dim, dtype=torch.float32, device=input.device)
                    chosen_indices = torch.cat(
                        [
                            torch.arange(
                                dim_head * i,
                                dim_head * i + int_soft_out_head_dim,
                                device=input.device,
                            )
                            for i in range(self.num_heads)
                        ]
                    )
                    hard_mask_single[chosen_indices] = 1.0
                    dep_info.diff_mask, dep_info.head_diff_mask = (
                        hard_mask_single[None, :].repeat(3, 1).flatten(),
                        None,
                    )
                else:
                    raise NotImplementedError
                ctx._cur_subnet.proxy[self._name] = soft_out_channels
                ctx._cur_subnet.proxy._cur[ctx._dep_groups.index(group)] = soft_out_channels
                dep_info.out_indices, dep_info.head_out_indices = self._get_out_indices(
                    input, in_meta, dep_info, dep_info.diff_mask
                )
            else:
                dep_info.diff_mask, dep_info.head_diff_mask = self._get_oc_rep(input, in_meta, dep_info)
                dep_info.out_indices, dep_info.head_out_indices = self._get_out_indices(
                    input, in_meta, dep_info, dep_info.diff_mask
                )

        diff_mask = dep_info.diff_mask
        head_diff_mask = dep_info.head_diff_mask
        out_order = dep_info.out_indices
        head_out_order = dep_info.head_out_indices

        if not req_soft_fd or cfg.msk_config.iterative_pruning:
            diff_mask_bool = diff_mask.bool()
            diff_mask = diff_mask[diff_mask_bool]
            out_indices = out_order[diff_mask_bool]
        else:
            out_indices = out_order

        if cfg.msk_config.attn_wd_rep == "head_num":
            if not req_soft_fd or cfg.msk_config.iterative_pruning:
                head_diff_mask_bool = head_diff_mask.bool()
                head_out_indices = head_out_order[head_diff_mask_bool]
            else:
                head_out_indices = head_out_order
        elif cfg.msk_config.attn_wd_rep == "head_dim":
            head_out_indices = None
        else:
            raise NotImplementedError

        in_indices = in_meta.out_indices

        # Unified output calculation for both hard/soft forward
        weight, bias = self.qkv.weight, self.qkv.bias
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
                soft_in_channels = self.qkv.in_features
            soft_out_channels = dep_info.soft_out_channels
            soft_flops, all_flops = LinearFLOPsHelper.infer_mask_flops(
                self.qkv,
                soft_in_channels,
                soft_out_channels * 3,
                *(1, 1),
                functools.reduce(operator.mul, output.size()[:-1]),
            )

            expanded_diff_mask = diff_mask[(None,) * (output.ndim - 1) + (slice(None, None, None),)]
            if use_relu_mask:
                # noinspection PyTypeChecker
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
                # noinspection PyTypeChecker
                forward_meta = ctx.ForwardMeta(out_indices, soft_out_channels)

        # TODO: Add parameters of positional embeddings and class tokens.
        if ctx._req_param_stat:
            total_params = self.qkv.weight.numel() + (self.qkv.bias.numel() if self.qkv.bias is not None else 0)
            real_params = input.size(-1) * output.size(-1) + (output.size(-1) if self.qkv.bias is not None else 0)
            ctx._param_stat[0] += real_params
            ctx._param_stat[1] += total_params

        """ Handling QKV inner product """

        B_, N, _ = input.shape
        if cfg.msk_config.attn_wd_rep == "head_num":
            dim_head = self.dim // self.num_heads
            oh_num = output_ch_num // dim_head
        elif cfg.msk_config.attn_wd_rep == "head_dim":
            dim_head = output_ch_num // self.num_heads
            oh_num = self.num_heads
        else:
            raise NotImplementedError
        qkv = output.reshape(B_, N, 3, oh_num, dim_head).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * self.scale

        attn = q @ k.transpose(-2, -1)

        relative_position_bias = self.relative_position_bias_table[self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1],
            -1,
        )
        if head_out_indices is not None:
            relative_position_bias = relative_position_bias[:, :, head_out_indices]
        relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous()
        attn = attn + relative_position_bias.unsqueeze(0)

        if mask is not None:
            nW = mask.shape[0]
            attn = attn.view(B_ // nW, nW, oh_num, N, N) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, oh_num, N, N)
            attn = self.softmax(attn)
        else:
            attn = self.softmax(attn)

        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B_, N, oh_num * dim_head)

        if (not ctx._req_hard_forward or req_soft_fd) and not use_relu_mask and post_attn_mask:
            # noinspection PyUnboundLocalVariable
            out = (
                out
                * expanded_diff_mask[
                    (slice(None, None, None),) * (output.ndim - 1) + (slice(None, output_ch_num, None),)
                ]
            )

        # Accumulate FLOPs of QKV inner product.
        if not ctx._req_hard_forward:
            b, _, nq, d = q.shape
            _, _, nk, _ = k.shape
            if cfg.msk_config.attn_wd_rep == "head_num":
                soft_out_heads = dep_info.soft_out_channels / dim_head
                # noinspection PyTypeChecker
                soft_flops += ctx._cal_attn_flops(b, nq, nk, d, soft_out_heads)
                all_flops += ctx._cal_attn_flops(b, nq, nk, d, self.num_heads)
                ctx._all_soft_flops += soft_flops
                ctx._all_flops += all_flops
                group.gp_flops[self._name] = (soft_flops.item(), all_flops)
            elif cfg.msk_config.attn_wd_rep == "head_dim":
                soft_out_head_dim = dep_info.soft_out_channels / self.num_heads
                max_head_dim = self.dim // self.num_heads
                # noinspection PyTypeChecker
                soft_flops += ctx._cal_attn_flops(b, nq, nk, soft_out_head_dim, self.num_heads)
                all_flops += ctx._cal_attn_flops(b, nq, nk, max_head_dim, self.num_heads)
                ctx._all_soft_flops += soft_flops
                ctx._all_flops += all_flops
                group.gp_flops[self._name] = (soft_flops.item(), all_flops)
            else:
                raise NotImplementedError

        """ Handling `to_out` """

        output = cast(TensorWithMeta, self.proj_drop(self.proj(TensorWithMeta(out, forward_meta))))
        out_i: ctx.ForwardMeta
        output, out_i = output.tensor, output.meta_data
        return TensorWithMeta(output, replace(out_i, attn_out_channels=output_ch_num))

    @MultiBindMethod
    def _attn_get_oc_rep(
        ctx: __DynamicSwin,
        self: WindowAttention,
        input: Tensor,
        in_meta: ForwardMeta,
        dep_info: DependencyInfo,
    ) -> tuple[Tensor, Tensor]:
        # mask[0] -> the probability to prune `out_channels - 1` most non-significant channels
        # mask[1] -> the probability to prune `out_channels - 2` most non-significant channels
        # ...
        # mask[out_channels - 2] -> the probability to prune the most non-significant channel
        # mask[out_channels - 1] -> the probability to keep all channels
        mask_idx = ctx._cur_subnet.idx
        assert mask_idx is not None, "The mask index should not be None when the output number is not specified."

        gp = cast(ctx.DependencyGroup, self._group)
        mask = gp.get_mask(mask_idx)

        ch_divisor = cfg.msk_config.attn_ceil_divisor
        if ch_divisor == "same":
            ch_divisor = gp.ch_divisor

        if cfg.msk_config.max_init and not gp.order_initialized:
            ctx._mod_mask_init(self, mask, gp, ch_divisor)

        if cfg.msk_config.gp_grad_norm == "t1":
            mask = mask / len(gp)
        elif cfg.msk_config.gp_grad_norm == "t2":
            bp_mask = mask / len(gp)
            mask = torch.sub(mask, bp_mask).detach() + bp_mask

        dim_head = self.dim // self.num_heads

        norm_mask = ctx._gw.watch(
            F.softmax(torch.div(mask, cfg.msk_config.softmax_temp), dim=0),
            f"{self._name}<get_oc_rep>: norm_mask",
        )
        keep_prob = ctx._gw.watch(
            torch.cumsum(norm_mask.flip(0), 0),
            f"{self._name}<get_oc_rep>: cumsum",
        ).flip(0)

        if cfg.msk_config.attn_wd_rep == "head_num":
            expanded_prob_single = ctx._gw.watch(
                torch.repeat_interleave(keep_prob, gp.repeat_nums * dim_head),
                f"{self._name}<get_oc_rep>: expanded_prob",
            )
            expanded_prob_head = ctx._gw.watch(
                torch.repeat_interleave(keep_prob, gp.repeat_nums),
                f"{self._name}<get_oc_rep>: expanded_prob",
            )
            expanded_prob = expanded_prob_single[None, :].repeat(3, 1).flatten()

            soft_out_heads = ctx.STECeil.apply(
                torch.dot(norm_mask, gp.channel_nums.float()),
                ch_divisor,
                self.num_heads,
            )
            soft_out_channels = soft_out_heads * dim_head
            hard_mask_single = torch.zeros(self.dim, dtype=torch.float32, device=input.device)
            hard_mask_single[: int(soft_out_channels.item())] = 1.0
            hard_mask = hard_mask_single[None, :].repeat(3, 1).flatten()
            hard_mask_head = torch.zeros(self.num_heads, dtype=torch.float32, device=input.device)
            hard_mask_head[: int(soft_out_heads.item())] = 1.0
        elif cfg.msk_config.attn_wd_rep == "head_dim":
            expanded_prob_single = ctx._gw.watch(
                torch.repeat_interleave(keep_prob, gp.repeat_nums),
                f"{self._name}<get_oc_rep>: expanded_prob",
            )
            expanded_prob_single = expanded_prob_single[None, :].repeat(self.num_heads, 1).flatten()
            expanded_prob_head = None
            expanded_prob = expanded_prob_single[None, :].repeat(3, 1).flatten()

            soft_out_head_dim = ctx.STECeil.apply(torch.dot(norm_mask, gp.channel_nums.float()), ch_divisor, dim_head)
            soft_out_channels = soft_out_head_dim * self.num_heads
            hard_mask_single = torch.zeros(self.dim, dtype=torch.float32, device=input.device)
            int_soft_out_head_dim = int(soft_out_head_dim.item())
            chosen_indices = torch.cat(
                [
                    torch.arange(
                        dim_head * i,
                        dim_head * i + int_soft_out_head_dim,
                        device=input.device,
                    )
                    for i in range(self.num_heads)
                ]
            )
            hard_mask_single[chosen_indices] = 1.0
            hard_mask = hard_mask_single[None, :].repeat(3, 1).flatten()
            hard_mask_head = None
        else:
            raise NotImplementedError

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
            (
                ctx._gw.watch(
                    (hard_mask - expanded_prob).detach() + expanded_prob,
                    f"{self._name}<get_oc_rep>: returned_mask",
                ),
                ctx._gw.watch(
                    (hard_mask_head - expanded_prob_head).detach() + expanded_prob_head,
                    f"{self._name}<get_oc_rep>: returned_head_mask",
                )
                if hard_mask_head is not None
                else None,
            )
            if not req_soft_fd or (cfg.msk_config.straight_solidify and gp.solidified[mask_idx])
            else (expanded_prob, expanded_prob_head)
        )

    @MultiBindMethod
    def _attn_get_out_indices(
        ctx: __DynamicSwin,
        self: WindowAttention,
        input: Tensor,
        in_meta: ForwardMeta,
        dep_info: DependencyInfo,
        new_out: Tensor,
    ) -> tuple[SliceType, SliceType]:
        """
        Return the importance order of the channels. Note that it is not the output indices.
        """
        if cfg.msk_config.trivial_l1_order:
            return torch.arange(self.dim * 3, device=input.device), torch.arange(self.num_heads, device=input.device)

        gp = cast(ctx.DependencyGroup, self._group)
        dim_head = self.dim // self.num_heads

        fix_l1_order = cfg.msk_config.fix_l1_order
        if fix_l1_order and gp.order_initialized:
            return gp.l1_order, gp.head_l1_order

        if cfg.msk_config.attn_wd_rep == "head_num":
            weight = rearrange(
                self.qkv.weight.detach(),
                "(c h d) i -> h (c d i)",
                c=3,
                h=self.num_heads,
                d=dim_head,
            )
            weight_l1 = weight.abs().sum(dim=-1)
            h_order = torch.argsort(weight_l1, descending=True)
            l1_order_single = torch.cat(
                [
                    torch.arange(
                        i * dim_head,
                        (i + 1) * dim_head,
                        device=self.qkv.weight.device,
                    )
                    for i in h_order
                ],
                dim=0,
            )
            # noinspection PyTypeChecker
            l1_order = torch.cat([l1_order_single + i * self.dim for i in range(3)], dim=0)
        elif cfg.msk_config.attn_wd_rep == "head_dim":
            weight = rearrange(
                self.qkv.weight.detach(),
                "(c h d) i -> d (c h i)",
                c=3,
                h=self.num_heads,
                d=dim_head,
            )
            weight_l1 = weight.abs().sum(dim=-1)
            h_dim_order = torch.argsort(weight_l1, descending=True)
            # noinspection PyTypeChecker
            l1_order_single = torch.cat([h_dim_order + i * dim_head for i in range(self.num_heads)], dim=0)
            # noinspection PyTypeChecker
            l1_order = torch.cat([l1_order_single + i * self.dim for i in range(3)], dim=0)
            h_order = gp.head_l1_order
        else:
            raise NotImplementedError

        if fix_l1_order:
            gp.l1_order.copy_(l1_order)
            gp.head_l1_order.copy_(h_order)
            gp.order_initialized = torch.ones_like(gp.order_initialized, dtype=torch.bool)

        return l1_order, h_order

    def _attn_flops_hook(ctx: __DynamicSwin, module: WindowAttention, args, output):
        total_flops = 0

        # The FLOPs of `qkv`
        input = args[0]

        if isinstance(input, TensorWithMeta):
            assert isinstance(output, TensorWithMeta)
            meta: ctx.ForwardMeta
            input = input.tensor
            meta = output.meta_data
            oc = meta.attn_out_channels * 3
            if cfg.msk_config.attn_wd_rep == "head_num":
                dim_head = module.dim // module.num_heads
                oh = meta.attn_out_channels // dim_head
            elif cfg.msk_config.attn_wd_rep == "head_dim":
                dim_head = meta.attn_out_channels // module.num_heads
                oh = module.num_heads
            else:
                raise NotImplementedError
        else:
            oc = module.qkv.out_features
            dim_head = module.dim // module.num_heads
            oh = module.num_heads

        total_flops += LinearFLOPsHelper.infer_mask_flops(
            module.qkv,
            input.size(-1),
            oc,
            *(1, 1),
            functools.reduce(operator.mul, input.size()[:-1]),
        )[0]

        # The FLOPs of QKV inner product
        b, n, _ = input.shape
        # TODO: What if not self-attention?
        total_flops += ctx._cal_attn_flops(b, n, n, dim_head, oh)

        # For the out-projection linear
        total_flops += module.proj.total_ops

        module.total_ops += total_flops

    # noinspection PyUnresolvedReferences
    __pre_batch_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__pre_batch_hook
    # noinspection PyUnresolvedReferences
    __student_pre_backward_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__student_pre_backward_hook
    # noinspection PyUnresolvedReferences
    __post_student_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__post_student_hook

    def _post_initialize(self: __DynamicSwin):
        # Dependency extraction.
        self._dep_groups = self._dependency_extract()

        # Postponed class modification.
        self.Linear._core_forward = self._fc_core_forward
        self.Linear.forward = self._fc_forward
        self.Linear._get_oc_rep = self._fc_get_oc_rep
        self.Linear._get_out_indices = self._fc_get_out_indices
        self.ClsLinear._core_forward = self._cls_fc_core_forward
        self.ClsLinear.forward = self._cls_fc_forward
        self.Conv2d._core_forward = self._conv2d_core_forward
        self.Conv2d.forward = self._conv2d_forward
        self.Conv2d._get_oc_rep = self._conv2d_get_oc_rep
        self.Conv2d._get_oc_rep_sigmoid = self._conv2d_get_oc_rep_sigmoid
        self.Conv2d._get_out_indices = self._conv2d_get_out_indices
        self.LayerNorm.forward = self._ln_forward
        self.WindowAttention.forward = self._attn_forward
        self.WindowAttention._get_oc_rep = self._attn_get_oc_rep
        self.WindowAttention._get_out_indices = self._attn_get_out_indices
        self.SwinTransformerBlock.forward = self._block_forward
        self.PatchMerging.forward = self._patch_merging_forward
        self.PatchEmbed.forward = self._patch_embed_forward

        # Register forward methods to modules.
        for n, m in self.named_modules():
            if isinstance(m, nn.LayerNorm):
                m.__class__ = self.LayerNorm
            elif isinstance(m, nn.Linear):
                if "qkv" in n:
                    continue
                elif n == "head":
                    m.__class__ = self.ClsLinear
                else:
                    m.__class__ = self.Linear
            elif isinstance(m, nn.Conv2d):
                m.__class__ = self.Conv2d
            elif isinstance(m, WindowAttention):
                m.__class__ = self.WindowAttention
            elif isinstance(m, SwinTransformerBlock):
                m.__class__ = self.SwinTransformerBlock
            elif isinstance(m, PatchMerging):
                m.__class__ = self.PatchMerging
            elif isinstance(m, PatchEmbed):
                m.__class__ = self.PatchEmbed

        # Register some `torch.nn.functional` functions
        self._register_indexed_torch_functional("gelu")
        self._register_indexed_torch_functional("dropout")
        self._register_indexed_torch_functional("adaptive_avg_pool1d")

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
                self.LayerNorm: self._get_indexed_thop_hook(th_hooks, "count_normalization"),
                nn.Softmax: self._get_indexed_thop_hook(th_hooks, "zero_ops"),
                nn.AdaptiveAvgPool1d: self._get_indexed_thop_hook(th_hooks, "count_adap_avgpool"),
                nn.Linear: self._get_indexed_thop_hook(th_hooks, "zero_ops"),
                self.Linear: _count_linear,
                self.ClsLinear: _count_linear,
                self.Conv2d: _count_conv2d,
                self.WindowAttention: self._attn_flops_hook,
            },
        )

        def _fetch_ch(_module: WindowAttention | nn.Linear | nn.Conv2d) -> int:
            if isinstance(_module, WindowAttention):
                return _module.dim
            elif isinstance(_module, nn.Linear):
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
            assert isinstance(module, (WindowAttention, nn.Linear, nn.Conv2d))
            if isinstance(module, WindowAttention):
                _dep_group.l1_order = torch.arange(module.dim * 3)
                _dep_group.head_l1_order = torch.arange(module.num_heads)
                if cfg.msk_config.attn_wd_rep == "head_num":
                    max_dim = module.num_heads
                elif cfg.msk_config.attn_wd_rep == "head_dim":
                    max_dim = module.dim // module.num_heads
                else:
                    raise NotImplementedError
            elif isinstance(module, nn.Linear):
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

        # manual_div = [3, 2, 4, 3, 1, 6, 52, 25, 22]
        # device = cast(self.DependencyGroup, self._dep_groups[0]).channel_nums.device
        #
        # def _get_new_ch_nums(md_: int, div_: int) -> Tensor:
        #     re_ = md_ % div_
        #     min_ = re_ + div_
        #     return torch.arange(min_, md_ + 1, div_, device=device)
        #
        # for i, (div_, gp) in enumerate(zip(manual_div, self._dep_groups)):
        #     gp = cast(self.DependencyGroup, gp)
        #     gp.channel_nums = _get_new_ch_nums(gp.channel_nums[-1].item(), div_)
        #     gp.ch_divisor.copy_(div_)

        cfg.register_pre_batch_hook(self.__pre_batch_hook)
        cfg.register_student_pre_backward_hook(self.__student_pre_backward_hook)
        cfg.register_post_student_hook(self.__post_student_hook)

        if cfg.msk_config.extreme_merge:
            # noinspection PyArgumentList
            new_gps, ori_gps = (
                self.ExtremeGps(
                    [
                        self.DependencyGroup({}, sub_gps=operator.itemgetter(*indices)(self._dep_groups))
                        for indices in ((0, 1, 8), (2, 3, 7), (4, 5, 6))
                    ]
                ),
                self._dep_groups,
            )
            new_gps.set_ori_gps(ori_gps)
            self._dep_groups = new_gps
            width_granularity = cfg.msk_config.width_granularity
            width_granularity = (
                [width_granularity] * len(self._dep_groups)
                if not isinstance(width_granularity, list)
                else width_granularity
            )
            if len(width_granularity) != len(self._dep_groups):
                err_msg = (
                    f"The length of `width_granularity` should be equal to the number of groups, "
                    f"but got {len(width_granularity)} and {len(self._dep_groups)}."
                )
                raise ValueError(err_msg)
            for _dep_group, _wg in zip(self._dep_groups, width_granularity):
                _dep_group = cast(self.DependencyGroup, _dep_group)
                _dep_group.channel_nums = torch.arange(cfg.msk_config.min_width, 1.0 + _wg, _wg)
                _dep_group.ch_divisor = torch.tensor(_wg)
                _dep_group.to(torch.device(torch.cuda.current_device()))
                _dep_group.mask = {}
            # Reset the proxy space.
            self.SubnetInfo.set_groups(self._dep_groups)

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

    def _dependency_extract(self: __DynamicSwin) -> List[DependencyGroup]:
        class _Tracer(fx.Tracer):
            def is_leaf_module(self, m: torch.nn.Module, module_qualified_name: str) -> bool:
                su_is_leaf = super().is_leaf_module(m, module_qualified_name)
                return su_is_leaf or any(isinstance(m, leaf) for leaf in extra_leaf)

        extra_leaf = {WindowAttention, PatchMerging}
        graph = _Tracer().trace(self)
        gps = get_dep_groups(self, graph, self.DependencyGroup)

        new_gps = []
        for gp in gps:
            if "head" in gp.layers:
                continue

            elif any(isinstance(_l, WindowAttention) for _l in gp.layers.values()):
                new_gp = self.DependencyGroup({})
                for name, layer in gp.layers.items():
                    if isinstance(layer, WindowAttention):
                        new_gp.layers[name + ".proj"] = layer.proj

                        # Additional attention-only group.
                        attn_gp = self.DependencyGroup({name: layer})
                        new_gps.append(attn_gp)
                        cast(self.WindowAttention, layer)._group = attn_gp
                    elif isinstance(layer, PatchMerging):
                        new_gp.layers[name + ".reduction"] = layer.reduction
                    else:
                        new_gp.layers[name] = layer
                gp = new_gp

            new_gps.append(gp)
            for _l in gp.layers.values():
                _l._group = gp

        if cfg.msk_config.merge_gp:

            def _merge(id_s: int, id_e: int):
                assert id_s < id_e
                return functools.reduce(operator.or_, (gp.layers for gp in new_gps[id_s:id_e]))

            merged_gps = [
                # layers.0.attn
                self.DependencyGroup(_merge(0, 2)),
                # layers.0.proj
                self.DependencyGroup(_merge(2, 3)),
                # layers.1.attn
                self.DependencyGroup(_merge(3, 9)),
                # layers.1.proj
                self.DependencyGroup(_merge(9, 10)),
                # layers.2.attn
                self.DependencyGroup(_merge(10, 14)),
                # layers.2.proj
                self.DependencyGroup(_merge(14, 15)),
                # layers.2.fc
                self.DependencyGroup(_merge(15, 19)),
                # layers.1.fc
                self.DependencyGroup(_merge(19, 25)),
                # layers.0.fc
                self.DependencyGroup(_merge(25, 27)),
            ]

            new_gps = merged_gps
            [setattr(_l, "_group", gp) for gp in new_gps for _l in gp.layers.values()]

        return new_gps

    _divide_channel = MBV3MaskedWidthProxySpaceMixIn_._divide_channel
    _mod_mask_init = MBV3MaskedWidthProxySpaceMixIn_._mod_mask_init
    _decoupled_kl_loss = staticmethod(MBV3MaskedWidthProxySpaceMixIn_._decoupled_kl_loss)
    _solve_mask_border = staticmethod(MBV3MaskedWidthProxySpaceMixIn_._solve_mask_border)

    @staticmethod
    def _cal_attn_flops(b: int, nq: int, nk: int, d: int | Tensor, h: int | Tensor):
        # TODO: Simplify the calculation of FLOPs.
        total_flops: int | Tensor = 0

        # Q * K -> A: batch * (mul + add)
        total_flops += b * nq * nk * h * (d + (d - 1))

        # Scaling, relative position bias, and mask
        total_flops += b * nq * nk * h * 3

        # Softmax: batch * (exp + add + div)
        total_flops += b * nq * h * (nk + (nk - 1) + nk)

        # A * V: batch * (mul + add)
        total_flops += b * nq * d * h * (nk + (nk - 1))

        return total_flops

    def _forward_impl_student(self: __DynamicSwin, x: Tensor) -> Tensor:
        x = cast(TensorWithMeta, self.patch_embed(x))

        x, in_meta = x.tensor, x.meta_data
        x = x + self.absolute_pos_embed[:, :, in_meta.out_indices]
        x = self.pos_drop(x)

        x = TensorWithMeta(x, in_meta)
        for j, layer in enumerate(self.layers):
            layer = cast(BasicLayer, layer)
            for i, blk in enumerate(layer.blocks):
                if cfg.msk_config.iterative_pruning and cfg.msk_config.ip_dw and i >= self._cur_depth[j]:
                    break
                if layer.use_checkpoint:
                    x = checkpoint.checkpoint(blk, x)
                else:
                    x = blk(x)
            if layer.downsample is not None:
                x = layer.downsample(x)

        x = self.norm(x)
        x = self.avgpool(torch.transpose(x, 1, 2))
        x = torch.flatten(x, 1)
        x = self.head(x)

        return x


__all__ = ["swin"]


def swin(**kwargs):
    img_size = cfg.img_size
    patch_size = 2 if img_size == 32 else 4
    drop_path_rate = kwargs.get("drop_path_rate", 0)
    return create_dynamic_swin(**kwargs)(
        img_size=img_size,
        patch_size=patch_size,
        num_classes=cfg.num_classes,
        depths=[2, 6, 4],
        num_heads=[3, 6, 12],
        window_size=4,
        mlp_ratio=2,
        drop_path_rate=drop_path_rate,
    )


if __name__ == "__main__":
    pass
