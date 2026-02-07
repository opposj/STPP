import contextlib
import functools
import operator
import types
from collections import defaultdict
from typing import List, Literal, Type, TypeVar, Union, cast

import numpy as np
import thop
import torch
import torch.fx as fx
import torch.nn as nn
from thop.vision import basic_hooks as th_hooks
from torch import Tensor

from config import cfg
from train import AverageMeter

from .big_resnet_ddp import (
    DynamicResNetBase,
    GradWatcher,
    MultiBindMethod,
    TensorWithMeta,
)
from .big_resnet_ddp import (
    MaskedWidthProxySpaceMixIn as MaskedWidthProxySpaceMixIn_,
)
from .wide_resnet import WideResNet

_GT = TypeVar("_GT")


# A no-attention version.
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
            is_bound = issubclass(type(module), (nn.modules.conv._ConvNd, nn.Linear))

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

    return tuple(selected_mixins) + (DynamicWideResNetBase,)


def create_dynamic_resnet(**kwargs):
    class DynamicWideResNet(*get_supers()):
        def _post_initialize(self):
            for _super in self.__class__.__bases__:
                if (su_init := getattr(_super, "_post_initialize", None)) is not None:
                    su_init(self)

    # Sanity check, ensure that no attribute is overlapped in different mixins.
    public_attrs = dir(MixIn)
    bases_attrs = [dir(_base) for _base in DynamicWideResNet.__bases__][:-1]
    overlapped_attrs = []
    for _attr in dir(DynamicWideResNet):
        if _attr not in public_attrs and sum([_attr in _base_attrs for _base_attrs in bases_attrs]) > 1:
            overlapped_attrs.append(_attr)
    if overlapped_attrs:
        raise ValueError(f"Attribute(s) {overlapped_attrs} overlapped in different mixins.")

    return DynamicWideResNet


class DynamicWideResNetBase(WideResNet):
    def __init__(self, depth: int, widen_factor: int, num_classes: int, dropout_rate: float = 0.0):
        super().__init__(depth, widen_factor, num_classes, dropout_rate)

        self.forward_mode: Literal["teacher", "student"] = "teacher"
        self.stage_list = [(depth - 4) / 6] * 3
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
                    ctx := cast(DynamicWideResNetBase, args[0]), DynamicWideResNetBase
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
        out = self.conv1(x)
        out = self.stage1(out)
        out = self.stage2(out)
        out = self.stage3(out)
        out = self.relu(self.bn1(out))
        out = self.avg_pool(out)
        out = torch.flatten(out, 1)
        out = self.linear(out)

        return out

    _forward_impl_student = _forward_impl_teacher


class MixIn:
    __DynamicWideResNet: str = "Union[MixIn, DynamicWideResNetBase]"

    def _post_initialize(self: __DynamicWideResNet):
        pass


class MaskedWidthProxySpaceMixIn(MixIn):
    __dimension__ = "w_masked"
    __proxy_space__ = "w_masked"
    __DynamicWideResNet = "Union[MaskedWidthProxySpaceMixIn, DynamicWideResNetBase]"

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
    DependencyGroup = MaskedWidthProxySpaceMixIn_.DependencyGroup
    ForwardMeta = MaskedWidthProxySpaceMixIn_.ForwardMeta

    _dep_groups: list[DependencyGroup]

    Linear = MaskedWidthProxySpaceMixIn_.Linear
    SyncBatchNorm = MaskedWidthProxySpaceMixIn_.SyncBatchNorm
    Conv2d = MaskedWidthProxySpaceMixIn_.Conv2d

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

    def sample_subnet(self: __DynamicWideResNet, **kwargs) -> SubnetInfo:
        if cfg.msk_config.iterative_pruning:
            return next(self._subnet_sampler)
        elif len(self._pool) < cfg.msk_config.pool_size:
            raise RuntimeError("The pool is not full yet. Please generate anchors first.")
        else:
            # noinspection PyArgumentList
            return DynamicWideResNetBase.sample_subnet(self, **kwargs)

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
        DynamicWideResNetBase.student_only(nn.Linear.forward)(
            MaskedWidthProxySpaceMixIn_._fc_forward.__func__.__wrapped__.__wrapped__
        )
    )
    _sync_bn_core_forward = MaskedWidthProxySpaceMixIn_._sync_bn_core_forward
    _sync_bn_forward = MultiBindMethod(
        DynamicWideResNetBase.student_only(nn.SyncBatchNorm.forward)(
            MaskedWidthProxySpaceMixIn_._sync_bn_forward.__func__.__wrapped__.__wrapped__
        )
    )
    _conv2d_core_forward = MaskedWidthProxySpaceMixIn_._conv2d_core_forward
    _conv2d_forward = MultiBindMethod(
        DynamicWideResNetBase.student_only(nn.Conv2d.forward)(
            MaskedWidthProxySpaceMixIn_._conv2d_forward.__func__.__wrapped__.__wrapped__
        )
    )
    _conv2d_get_oc_rep = MaskedWidthProxySpaceMixIn_._conv2d_get_oc_rep
    _conv2d_get_oc_rep_sigmoid = MaskedWidthProxySpaceMixIn_._conv2d_get_oc_rep_sigmoid
    _conv2d_get_out_indices = MaskedWidthProxySpaceMixIn_._conv2d_get_out_indices

    # noinspection PyUnresolvedReferences
    __pre_batch_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__pre_batch_hook
    # noinspection PyUnresolvedReferences
    __student_pre_backward_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__student_pre_backward_hook
    # noinspection PyUnresolvedReferences
    __post_student_hook = MaskedWidthProxySpaceMixIn_._MaskedWidthProxySpaceMixIn__post_student_hook

    def _post_initialize(self: __DynamicWideResNet):
        # Dependency extraction.
        self._dep_groups = self._dependency_extract()

        # Postponed class modification.
        self.Linear._core_forward = self._fc_core_forward
        self.Linear.forward = self._fc_forward
        self.SyncBatchNorm._core_forward = self._sync_bn_core_forward
        self.SyncBatchNorm.forward = self._sync_bn_forward
        self.Conv2d._core_forward = self._conv2d_core_forward
        self.Conv2d.forward = self._conv2d_forward
        self.Conv2d._get_oc_rep = self._conv2d_get_oc_rep
        self.Conv2d._get_oc_rep_sigmoid = self._conv2d_get_oc_rep_sigmoid
        self.Conv2d._get_out_indices = self._conv2d_get_out_indices

        # Register forward methods to Conv2d, SyncBatchNorm and the last linear layer.
        for n, m in self.named_modules():
            if isinstance(m, nn.Conv2d) and n != "conv1":
                m.__class__ = self.Conv2d
            elif isinstance(m, nn.SyncBatchNorm):
                m.__class__ = self.SyncBatchNorm
            elif n == "linear":
                m.__class__ = self.Linear

        # Register some `torch.nn.functional` functions
        self._register_indexed_torch_functional("relu")
        self._register_indexed_torch_functional("dropout")
        self._register_indexed_torch_functional("adaptive_avg_pool2d")

        # Alter some `thop` hooks
        from .big_resnet_ddp import FLOPsHelper
        from .mobilenet_v3_ddp import FLOPsHelper as LinearFLOPsHelper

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

            module.total_ops += FLOPsHelper.infer_mask_flops(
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
                nn.Conv2d: self._get_indexed_thop_hook(th_hooks, "zero_ops"),
                nn.SyncBatchNorm: self._get_indexed_thop_hook(th_hooks, "zero_ops"),
                self.Conv2d: _count_conv2d,
                self.SyncBatchNorm: self._get_indexed_thop_hook(th_hooks, "count_normalization"),
                nn.AdaptiveAvgPool2d: self._get_indexed_thop_hook(th_hooks, "count_adap_avgpool"),
                self.Linear: _count_linear,
            },
        )

        # Setting up the auxiliary classes.
        self.Proxy.set_max(
            tuple(next(iter(_dep_group.layers.values())).out_channels for _dep_group in self._dep_groups)
        )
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
            assert isinstance(module, nn.Conv2d)
            # noinspection PyArgumentList
            _dep_group.channel_nums, _dep_group.ch_divisor = self._divide_channel(module.out_channels, ch_divisor)
            _dep_group.l1_order = torch.arange(module.out_channels)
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

    def _dependency_extract(self: __DynamicWideResNet) -> List[DependencyGroup]:
        graph = fx.Tracer().trace(self)
        gps = get_dep_groups(self, graph, self.DependencyGroup)
        new_gps = []
        for gp in gps:
            if "conv1" in gp.layers or "linear" in gp.layers:
                continue
            new_gps.append(gp)
            for l in gp.layers.values():
                l._group = gp
        return new_gps

    _divide_channel = MaskedWidthProxySpaceMixIn_._divide_channel
    _mod_mask_init = MaskedWidthProxySpaceMixIn_._mod_mask_init
    _decoupled_kl_loss = staticmethod(MaskedWidthProxySpaceMixIn_._decoupled_kl_loss)
    _solve_mask_border = staticmethod(MaskedWidthProxySpaceMixIn_._solve_mask_border)

    def _forward_impl_student(self: __DynamicWideResNet, x: Tensor) -> Tensor:
        out = self.conv1(x)
        out = TensorWithMeta(out, self.ForwardMeta(torch.arange(out.shape[1], device=out.device)))

        for i, layer in enumerate(self.stage1):
            if cfg.msk_config.iterative_pruning and cfg.msk_config.ip_dw and i >= self._cur_depth[0]:
                break
            out = layer(out)

        for i, layer in enumerate(self.stage2):
            if cfg.msk_config.iterative_pruning and cfg.msk_config.ip_dw and i >= self._cur_depth[1]:
                break
            out = layer(out)

        for i, layer in enumerate(self.stage3):
            if cfg.msk_config.iterative_pruning and cfg.msk_config.ip_dw and i >= self._cur_depth[2]:
                break
            out = layer(out)

        out = self.relu(self.bn1(out))
        out = self.avg_pool(out)
        out = torch.flatten(out, 1)
        out = self.linear(out)

        return out


__all__ = ["wide_resnet_16_8", "wide_resnet_28_10"]


def wide_resnet_16_8(**kwargs):
    dropout_rate = kwargs.get("dropout_rate", 0.0)
    return create_dynamic_resnet(**kwargs)(
        depth=16,
        widen_factor=8,
        num_classes=cfg.num_classes,
        dropout_rate=dropout_rate,
    )


def wide_resnet_28_10(**kwargs):
    dropout_rate = kwargs.get("dropout_rate", 0.0)
    return create_dynamic_resnet(**kwargs)(
        depth=28,
        widen_factor=10,
        num_classes=cfg.num_classes,
        dropout_rate=dropout_rate,
    )


if __name__ == "__main__":
    pass
