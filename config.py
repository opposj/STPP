import copy
import logging
import math
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Union

import pyrallis
import torch
import torch.distributed as dist
from torch import nn
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from stuffs import PlaceHolder, SmartConfig, TempVariable, broadcast_one_object

# TODO: Backward compatibility for old `complete_args.yaml` if missing fields are detected.


@dataclass
class MaskConfig(SmartConfig):
    # The divisor of channels, which is the minimum number of channels in a subnet,
    # e.g. --msk_config.ch_divisor=8. E-value: 0
    ch_divisor: int = field(default=8)
    # Whether to use a fixed `ch_divisor` overall with the highest priority or not,
    # e.g. --msk_config.fix_ch_divisor=True. E-value: 0
    fix_ch_divisor: bool = field(default=False)
    # The channel fraction when determine a `ch_divisor`, e.g. --msk_config.ch_frac=0.1. E-value: 0
    ch_frac: float = field(default=0.01)
    # Whether to use a fixed `ch_frac` overall with the second-highest priority or not,
    # e.g. --msk_config.fix_ch_frac=True. E-value: 0
    fix_ch_frac: bool = field(default=False)
    # The minimum target FLOPs for all-layer loss calculation, e.g. --msk_config.min_flops=0.1. E-value: 0
    min_flops: float = field(default=0.05)
    # Per-layer target FLOPs, represented by fractions, e.g. --msk_config.target_flops=0.1. E-value: 0
    target_flops: float = field(default=0.1)
    # The maximum target FLOPs for all-layer loss calculation, e.g. --msk_config.max_flops=0.9. E-value: 0
    max_flops: float = field(default=0.15)
    # The FLOPs loss coefficient, e.g. --msk_config.flops_loss_coef=0.1. E-value: 0
    flops_loss_coef: float = field(default=0)
    # The mask L1 norm loss coefficient, e.g. --msk_config.norm_loss_coef=0.1. E-value: 0
    norm_loss_coef: float = field(default=0)
    # The mask entropy loss coefficient, e.g. --msk_config.entropy_loss_coef=0.1. E-value: 0
    entropy_loss_coef: float = field(default=0)
    # The start epoch, where upper/lower bound annealing starts, e.g. --msk_config.start_epoch=10. E-value: 0
    start_epoch: int = field(default=10)
    # The end epoch, where upper/lower bound annealing ends, e.g. --msk_config.end_epoch=20. E-value: 0
    end_epoch: int = field(default=400)
    # The epoch, where hard policy fine tuning starts, e.g. --msk_config.hard_ft_epoch=200. E-value: 0
    hard_ft_epoch: int = field(default=math.inf)
    # The temperature for mask Softmax normalization, e.g. --msk_config.softmax_temp=1.0. E-value: 0
    softmax_temp: float = field(default=1.0)
    # For `w_masked`, whether fix the L1 order when it is calculated for the first time,
    # e.g. --msk_config.fix_l1_order=True. E-value: 0
    fix_l1_order: bool = field(default=False)
    # For `w_masked`, whether to use the trivial sequential L1 order, this is prior to `fix_l1_order`,
    # e.g. --msk_config.trivial_l1_order=True. E-value: 0
    trivial_l1_order: bool = field(default=False)
    # Whether enable the gradient watcher or not, e.g. --msk_config.enable_gw=False. E-value: 0
    enable_gw: bool = field(default=False)
    # The number of subnets in the `Pool` instance, e.g. --msk_config.pool_size=200. E-value: 0
    pool_size: int = field(default=200)
    # The type of mask initializer, e.g. --msk_config.init_type=gaussian. E-value: 0
    init_type: str = field(default="zeros", metadata={"custom_args": {"choices": ["zeros", "gaussian"]}})
    # The standard value for initializing the mask, e.g. --msk_config.init_std=1.0. E-value: 0
    init_std: float = field(default=1.0)
    # The maximum number of recorded historical subnets, e.g. --msk_config.history_num=100. E-value: 0
    history_num: int = field(default=100)
    # The relaxed range of the FLOPs target, e.g. --msk_config.flops_relax=0.05. E-value: 0
    flops_relax: float = field(default=0.05)
    # The scaling factor for `dis_norm / flops_norm`, e.g. --msk_config.dis_flops_scale=1.0. E-value: 0
    dis_flops_scale: float = field(default=1.0)
    # The scaling factor for `flops_norm / norm_norm`, e.g. --msk_config.flops_norm_scale=1.0. E-value: 0
    flops_norm_scale: float = field(default=1.0)
    # The scaling factor for `flops_norm / entropy_norm`, e.g. --msk_config.flops_entropy_scale=1.0. E-value: 0
    flops_entropy_scale: float = field(default=1.0)
    # The scaling factor for `param_norm / grad_norm` (for faster optimization),
    # e.g. --msk_config.param_grad_scale=1.0. E-value: 0
    param_grad_scale: float = field(default=1.0)
    # Whether to save a checkpoint when the pool is initialized, e.g. --msk_config.save_init_pool=False. E-value: 0
    save_init_pool: bool = field(default=False)
    # Load an initialized pool from the given checkpoint,
    # it will not overwrite corresponding pool information in `pretrained`,
    # e.g. --msk_config.load_init_pool=/path/to/pool. E-value: 0
    load_init_pool: Optional[str] = field(default=None)
    # The one-hot target of the ground-truth mask for subnet optimization,
    # e.g. --msk_config.one_hot_target=0.9. E-value: 0
    one_hot_target: float = field(default=0.9)
    # The one-hot target supplementary coefficient for pool generation (`one_hot_target = 1 - one_hot_supp`),
    # e.g. --msk_config.one_hot_supp=1e-3. E-value: 0
    one_hot_supp: float = field(default=1e-2)
    # Check interval for the dynamic parameter-gradient scale factor, e.g. --msk_config.pgs_interval=5. E-value: 0
    pgs_interval: int = field(default=5)
    # The multiplier for the dynamic parameter-gradient scale factor, e.g. --msk_config.pgs_multiplier=2. E-value: 0
    pgs_multiplier: float = field(default=2.0)
    # Whether to use dynamic parameter-gradient scale factor or not, e.g. --msk_config.dy_pgs=False. E-value: 0
    dy_pgs: bool = field(default=True)
    # The maximum dynamic parameter-gradient scale factor, e.g. --msk_config.pgs_max=16. E-value: 0
    pgs_max: float = field(default=16.0)
    # Whether to use the orthogonal combination of distillation and FLOPs loss,
    # e.g. --msk_config.orthogonal=False. E-value: 0
    orthogonal: bool = field(default=False)
    # Apply the mask after `ReLU` (`True`) or `Conv2d` (`False`), e.g. --msk_config.relu_mask=False. E-value: 0
    relu_mask: bool = field(default=False)
    # The method used to customize gradient update, e.g. --msk_config.cus_update=norm. E-value: 0
    cus_update: str = field(
        default="default",
        metadata={"custom_args": {"choices": ["default", "var", "norm"]}},
    )
    # The maximum 2-norm of each mask when using `norm`, e.g. --msk_config.max_norm=2.5. E-value: 0
    max_norm: float = field(default=5.0)
    # Whether to use learning rate decay during customized gradient update,
    # e.g. --msk_config.lr_decay=True. E-value: 0
    lr_decay: bool = field(default=False)
    # Whether to use soft forward by default, e.g. --msk_config.soft_forward=True. E-value: 0
    soft_forward: bool = field(default=True)
    # The auxiliary loss coefficient for additional hard forward, e.g. --msk_config.aux_loss_coef=0.1. E-value: 0
    aux_loss_coef: float = field(default=1.0)
    # Whether to use the auto temperature trick for hard forward or not, e.g. --msk_config.auto_t=True. E-value: 0
    auto_t: bool = field(default=False)
    # Whether to use mutual distillation for hard forward or not, e.g. --msk_config.mutual_dis=False. E-value: 0
    mutual_dis: bool = field(default=False)
    # The method to fuse distillation and FLOPs grad, e.g. --msk_config.grad_fuse=default. E-value: 0
    grad_fuse: str = field(
        default="default",
        metadata={
            "custom_args": {
                "choices": [
                    "default",
                    "slow_norm",
                    "fp_first",
                    "fp_only",
                    "bal_only",
                    "bal_only_v2",
                    "no_dis",
                    "no_flops",
                    "global_bal_only",
                    "global_bal_only_v2",
                    "global_bal_only_v3",
                    "fp_same_norm_bal_only",
                    "global_fp_same_norm_bal_only",
                    "post_bal_only",
                    "post_bal_only_v2",
                    "post_fp_only",
                    "align_dis",
                    "align_dis_no_norm",
                    "global_align_dis",
                    "global_align_dis_no_norm",
                    "global_align_dis_v2",
                ]
            }
        },
    )
    # The way to apply group gradient normalization for masks, e.g. --msk_config.gp_grad_norm=t1. E-value: 0
    gp_grad_norm: str = field(
        default="default",
        metadata={"custom_args": {"choices": ["default", "t1", "t2", "t3"]}},
    )
    # Enable the solidification mode, which gradually hardens the mask, e.g. --msk_config.solidify=True. E-value: 0
    solidify: bool = field(default=False)
    # The interval indicating [solidification starts (in epochs), solidification ends (in epochs)],
    # e.g. --msk_config.solidify_interval=[20,180]. E-value: 0
    solidify_interval: list[int] = field(default_factory=lambda: [100, 400])
    # The solidification threshold, e.g. --msk_config.solidify_threshold=0.8. E-value: 0
    solidify_threshold: float = field(default=0.0)
    # Whether to use the straight-forward (only main->soft, and the soft one gradually converts to hard)
    # solidification or not, e.g. --msk_config.straight_solidify=True. E-value: 0
    straight_solidify: bool = field(default=False)
    # Whether to enable the gradient of the solidified masks or not, e.g. --msk_config.solidify_grad=True. E-value: 0
    solidify_grad: bool = field(default=False)
    # The strategy to pick a mask for solidification, e.g. --msk_config.pick_mask=backward. E-value: 0
    pick_mask: str = field(
        default="default",
        metadata={"custom_args": {"choices": ["default", "backward", "min_gap", "max_gap"]}},
    )
    # Whether to enforce the `relu_mask` when the mask is solidified or not,
    # e.g. --msk_config.solidify_relu=True. E-value: 0
    solidify_relu: bool = field(default=False)
    # Whether to continue updating the masks after all masks being solidified or not,
    # e.g. --msk_config.update_after_solidify=True. E-value: 0
    update_after_solidify: bool = field(default=False)
    # The weight decay for learnable masks, using `same` to follow the weight decay of main parameters,
    # e.g. --msk_config.msk_weight_decay=3e-5. E-value: 0
    msk_weight_decay: Union[float, str] = field(default="same")
    # The learning rate for learnable masks, using `same` to follow the learning rate of main parameters,
    # e.g. --msk_config.msk_lr=0.05. E-value: 0
    msk_lr: Union[float, str] = field(default="same")
    # TODO: Move `auto_divisor`, `divisor_range`, and `ceil_divisor`, to networks besides the MBV3.
    # Whether to use the automatic channel divisor or not, e.g. --msk_config.auto_divisor=True. E-value: 0
    auto_divisor: bool = field(default=False)
    # A list containing the minimum channel group number and the maximum one,
    # only available when `auto_divisor` is `True`, e.g. --msk_config.divisor_range=[4,8]. E-value: 0
    divisor_range: list[int] = field(default_factory=lambda: [4, 8])
    # The divisor, to which the `STECeil` should round up to satisfy,
    # the default choice is the same as the group divisor, e.g. --msk_config.ceil_divisor=8. E-value: 0
    ceil_divisor: Union[int, str] = field(default="same")
    # The divisor for `Attention` layers, to which the `STECeil` should round up to satisfy,
    # the default choice is the same as the group divisor, e.g. --msk_config.attn_ceil_divisor=1. E-value: 0
    attn_ceil_divisor: Union[int, str] = field(default="same")
    # Whether to use cosine rule for determining solidify epochs or not, e.g. --msk_config.cosine_gap=True. E-value: 0
    cosine_gap: bool = field(default=False)
    # Enable this option to synchronize the mask learning rate schedule with the main learning rate schedule,
    # e.g. --msk_config.sync_schedule=False. E-value: 0
    sync_schedule: bool = field(default=True)
    # Whether to use the automatic learning rate for masks or not.
    # `flops_loss_coef` and `msk_lr` would be invalidated when this option is enabled,
    # e.g. --msk_config.auto_lr=True. E-value: 0
    auto_lr: bool = field(default=False)
    # The config for learning rate exploration when using `auto_lr`.
    # It is a list indicating:
    # [start_lr, end_lr, iterations, threshold_interval, pre_max_remain_number, min_variant_number, max_remain_number].
    # The learning rate explorer starts from `start_lr`, waits for `threshold_interval` iterations.
    # If the architecture is not altered for `pre_max_remain_number`,
    # the learning rate will be scaled by `(end_lr / start_lr) ** (1 / iterations)`.
    # If the architecture continuously changes for `min_variant_number` times,
    # the exploration ends with the current learning rate.
    # After the search, if the architecture remains unchanged for `max_remain_number` times,
    # the learning rate will be scaled by `end_lr / start_lr`.
    # If the learning rate reaches `end_lr`, the exploration ends with the `end_lr`.
    # e.g. --msk_config.auto_lr_config=[1e-3,1,10,100,1,5,20]. E-value: 0
    auto_lr_config: list[float] = field(default_factory=lambda: [1e-3, 1, 10, 100, 1, 5, 20])
    # The mapping x-coordinate part in learning rate decay method for `auto_lr`, which is based on FLOPs loss,
    # e.g. --msk_config.auto_lr_decay_map=linear. E-value: 0
    auto_lr_decay_map: str = field(default="log", metadata={"custom_args": {"choices": ["log", "linear"]}})
    # The decay function part in learning rate decay method for `auto_lr`, which is based on FLOPs loss,
    # e.g. --msk_config.auto_lr_decay_func=sin. E-value: 0
    auto_lr_decay_func: str = field(
        default="sin",
        metadata={"custom_args": {"choices": ["exp", "none", "sin", "log", "step"]}},
    )
    # The minimum decay rate for `auto_lr`, e.g. --msk_config.auto_lr_min_decay=0.1. E-value: 0
    auto_lr_min_decay: float = field(default=0.0001)
    # The additional relaxed range of the FLOPs target for `auto_lr`,
    # e.g. --msk_config.auto_lr_flops_relax=0.01. E-value: 0
    auto_lr_flops_relax: float = field(default=0.01)
    # The width representative for attention layers, e.g. --msk_config.attn_wd_rep=head_dim. E-value: 0
    attn_wd_rep: str = field(
        default="head_num",
        metadata={"custom_args": {"choices": ["head_num", "head_dim"]}},
    )
    # Whether to initialize the mask with maximum channels or not, e.g. --msk_config.max_init=True. E-value: 0
    max_init: bool = field(default=False)
    # The specific method used for maximum initialization, e.g. --msk_config.max_init_method=default. E-value: 0
    max_init_method: str = field(
        default="default",
        metadata={"custom_args": {"choices": ["default", "max_entr", "min_var", "min_2_norm"]}},
    )
    # Whether to keep the mask norm smallest after each optimizer update or not,
    # e.g. --msk_config.keep_min_norm=True. E-value: 0
    keep_min_norm: bool = field(default=False)
    # The norm to be minimized when `keep_min_norm` is enabled, e.g. --msk_config.min_norm_type=inf. E-value: 0
    min_norm_type: Union[int, str] = field(default=2, metadata={"custom_args": {"choices": ["inf", 2]}})
    # The buffer type for mask optimization, e.g. --msk_config.buffer_type=none. E-value: 0
    buffer_type: str = field(
        default="dis",
        metadata={"custom_args": {"choices": ["none", "dis", "flops", "dis_flops", "grad"]}},
    )
    # Whether to use the post attention soft mask or not, e.g. --msk_config.post_attn_mask=True. E-value: 0
    post_attn_mask: bool = field(default=False)
    # Use multiple FLOPs target to optimize masks in the pool.
    # Default `None` means single target following `target_flops`.
    # Note that `pool_size` should be the same as the length of `multi_target`,
    # e.g. --msk_config.multi_target=[0.15,0.25,0.35,0.45,0.55,0.65,0.75,0.85,0.95]. E-value: 0
    multi_target: Optional[list[float]] = field(default=None)
    # Disable the forward pass of the main network, directly supervise the soft network with the ground-truth,
    # e.g. --msk_config.disable_mainnet=True. E-value: 0
    disable_mainnet: bool = field(default=False)
    # Whether to use the decoupled KL divergence for distillation soft to hard or not,
    # e.g. --msk_config.decoupled_kl=True. E-value: 0
    decoupled_kl: bool = field(default=False)
    # The scaling factor between `sup_soft_grad` and `dis_grad`, "inf" is supported, which is interpreted as a float,
    # e.g. --msk_config.sup_soft_dis_scale=0. E-value: 0
    sup_soft_dis_scale: float = field(default=1.0)
    # The type of decoupled KL divergence, e.g. --msk_config.decoupled_kl_type=t3. E-value: 0
    decoupled_kl_type: str = field(
        default="t1",
        metadata={"custom_args": {"choices": ["t1", "t2", "t3", "t4", "t5", "t6"]}},
    )
    # When the `auto_lr` is `True`, only enable the learning rate schedule designed for `auto_lr`,
    # e.g. --msk_config.auto_lr_schedule_only=True. E-value: 0
    auto_lr_schedule_only: bool = field(default=False)
    # The modifier of the mask learning rate after automatic learning rate exploration,
    # the new learning rate is calculated by `the_old_one * this_modifier`,
    # e.g. --msk_config.auto_lr_shift=0.5. E-value: 0
    auto_lr_shift: float = field(default=1.0)
    # Whether to use the random-sampled scale factor for `dis_flops_scale` or not,
    # e.g. --msk_config.rand_bal=False. E-value: 0
    rand_bal: bool = field(default=False)
    # The config for the random-sampled scale factor, which is a list indicating:
    # [init_mean, end_mean, var, trans_epoch],
    # e.g. --msk_config.rand_bal_config=[2,1,0.1,50]. E-value: 0
    rand_bal_config: list[Union[float, str]] = field(default_factory=lambda: [2, 1, 0.1, 50])
    # The type of the random distribution used for sampling scale factor,
    # e.g. --msk_config.rand_bal_type=fixed. E-value: 0
    rand_bal_type: str = field(
        default="gamma",
        metadata={"custom_args": {"choices": ["fixed", "gamma", "uniform"]}},
    )
    # The transition manner of the mean value for the random-sampled scale factor,
    # e.g. --msk_config.rand_bal_trans_type=linear. E-value: 0
    rand_bal_trans_type: str = field(default="linear", metadata={"custom_args": {"choices": ["linear"]}})
    # When enabling the random-sampled scale factor and the decoupled KL divergence,
    # this option attempts to alter the `sup_soft_dis_scale` from `1:0` to `0:1` linearly,
    # synchronized with the `trans_epoch` of `rand_bal_config`, e.g. --msk_config.dkl_sync_rand_bal=True. E-value: 0
    dkl_sync_rand_bal: bool = field(default=False)
    # Whether to enable the equal-scale mask update or not, e.g. --msk_config.equal_msk_update=True. E-value: 0
    equal_msk_update: bool = field(default=False)
    # The cardinal for the equal-scale mask update, e.g. --msk_config.emu_coef=0.01. E-value: 0
    emu_coef: float = field(default=1e-4)
    # The solver for the equal-scale mask learning rate, e.g. --msk_config.emu_solver=taylor-1. E-value: 0
    emu_solver: str = field(
        default="taylor-1",
        metadata={"custom_args": {"choices": ["default"]}},
    )
    # The buffer update coefficient for the variance used in the equal-scale mask update,
    # i.e., `new_var = old_var * (1 - coef) + cur_var * coef`, e.g. --msk_config.emu_var_buf=1.0. E-value: 0
    emu_var_buf: float = field(default=1.0)
    # Enable the tensorboard logger for equal-scale mask update, e.g. --msk_config.emu_tb=True. E-value: 0
    emu_tb: bool = field(default=False)
    # The polarity of the variation factor for the equal-scale mask update, e.g. --msk_config.emu_polar=neg. E-value: 0
    emu_polar: str = field(default="pos", metadata={"custom_args": {"choices": ["pos", "neg"]}})
    # A multiplier for the converge speed of the equal-scale mask update, e.g. --msk_config.emu_speed=10. E-value: 0
    emu_speed: float = field(default=1.0)
    # The rescaling method for the fused gradient, e.g. --msk_config.grad_rescale=flops_norm. E-value: 0
    grad_rescale: str = field(
        default="none",
        metadata={"custom_args": {"choices": ["none", "dis_norm", "flops_norm"]}},
    )
    # Enable this flag to entirely disable the optimization of masks,
    # e.g. --msk_config.disable_msk_optim=True. E-value: 0
    disable_msk_optim: bool = field(default=False)
    # When loading checkpoints, only load the mask part, e.g. --msk_config.load_mask_only=True. E-value: 0
    load_mask_only: bool = field(default=False)
    # Whether to use the sigmoid-based mask or not, e.g. --msk_config.sigmoid_mask=True. E-value: 0
    sigmoid_mask: bool = field(default=False)
    # Enable this flag to apply iterative pruning, e.g. --msk_config.iterative_pruning=True. E-value: 0
    iterative_pruning: bool = field(default=False)
    # The expected end epoch (in percentage) for iterative pruning, e.g. --msk_config.ip_end_epoch=0.75. E-value: 0
    ip_end_epoch: float = field(default=0.5)
    # The number of accumulated batches required to trigger a pruning operation for iterative pruning,
    # e.g. --msk_config.ip_prune_freq=10. E-value: 0
    ip_prune_freq: int = field(default=5)
    # Whether to enable the unified iterative pruning framework.
    # If enabled, the `multi_target` will be used,
    # and the `target_flops` should be equal to the first element of `multi_target`.
    # e.g. --msk_config.ip_unified=True. E-value: 0
    ip_unified: bool = field(default=False)
    # The metric(s) used for iterative pruning, e.g. --msk_config.ip_metric=gt. E-value: 0
    ip_metric: str = field(
        default="dis",
        metadata={"custom_args": {"choices": ["dis", "gt", "dis_gt", "acc"]}},
    )
    # Enable the reverse pruning mode for iterative pruning, e.g. --msk_config.ip_reverse=True. E-value: 0
    ip_reverse: bool = field(default=False)
    # Enable this flag to count parameters by default, e.g. --msk_config.count_param=True. E-value: 0
    count_param: bool = field(default=False)
    # Recalculate the channel divisor to satisfy a given constraint.
    # The `flops` means the FLOPs variation of each group is the same.
    # The `param` means the parameter variation of each group is the same.
    # e.g. --msk_config.recalc_divisor=flops. E-value: 0
    recalc_divisor: str = field(
        default="null",
        metadata={"custom_args": {"choices": ["null", "flops", "params"]}},
    )
    # Disable the `post_load_checkpoint` hook, e.g. --msk_config.disable_post_load=True. E-value: 0
    disable_post_load: bool = field(default=False)
    # The starting ratio for iterative pruning. For example, assuming an initialized base subnet `[10, 6, 8]`,
    # starting ratio 0.5 means the base subnet will start from `[5, 3, 4]` rather than `[10, 6, 8]`.
    # e.g. --msk_config.ip_start_ratio=0.5. E-value: 0
    ip_start_ratio: float = field(default=1.0)
    # Whether to record the metrics during pruning using tensorboard or not,
    # e.g. --msk_config.ip_tb=True. E-value: 0
    ip_tb: bool = field(default=False)
    # The metric used to measure the gap between soft and hard subnets, e.g. --msk_config.gap_metric=l1. E-value: 0
    gap_metric: str = field(default="dis", metadata={"custom_args": {"choices": ["dis", "l1", "l2"]}})
    # Whether to merge the dependency groups or not, e.g. --msk_config.merge_gp=True. E-value: 0
    merge_gp: bool = field(default=False)
    # The minimum channel ratio allowed in iterative pruning.
    # If set to `auto`, this is derived from `floor(sqrt(target_flops))`. e.g. --msk_config.ip_min_ch=auto. E-value: 0
    ip_min_ch: Union[float, str] = field(default=0.0)
    # The absolute minimum channel number allowed in iterative pruning,
    # if fractional minimum one is smaller than this one, apply this in priority,
    # e.g. --msk_config.ip_abs_min=16. E-value: 0
    ip_abs_min: int = field(default=0)
    # Using the ground truth to supervise subnets during the searching phase of iterative pruning,
    # e.g. --msk_config.ip_gt_search=True. E-value: 0
    ip_gt_search: bool = field(default=False)
    # When enabling `ip_gt_search`, whether to use the ground truth all over the training or not,
    # e.g. --msk_config.ip_gt_all=True. E-value: 0
    ip_gt_all: bool = field(default=False)
    # Whether to enable group metric balancing for iterative pruning or not, e.g. --msk_config.ip_bal=True. E-value: 0
    ip_bal: bool = field(default=False)
    # The EMA coefficient for `ip_bal`, `new_buffer = (1 - ip_bal_ema) * old_buffer + ip_bal_ema * new_buffer`,
    # e.g. --msk_config.ip_bal_ema=0.9. E-value: 0
    ip_bal_ema: float = field(default=1.0)
    # Whether to search for a divisor for each group in iterative pruning or not,
    # e.g. --msk_config.ip_search_div=True. E-value: 0
    ip_search_div: bool = field(default=False)
    # Whether to enable the dynamic divisor mode for iterative pruning or not,
    # e.g. --msk_config.ip_dy_div=True. E-value: 0
    ip_dy_div: bool = field(default=False)
    # The dynamic divisor range (low, high, ratio, step) for iterative pruning,
    # only available when `ip_dy_div` is `True`, e.g. --msk_config.ip_div_range=[2,8,0.1,2]. E-value: 0
    ip_div_range: list[int] = field(default_factory=lambda: [1, 16, 0.1, 1])
    # The frequency threshold (inc, dec) to increase or decrease the divisor for iterative pruning,
    # only available when `ip_dy_div` is `True`, e.g. --msk_config.ip_div_freq=[1,14]. E-value: 0
    ip_div_freq: list[int] = field(default_factory=lambda: [1, 5])
    # Whether to record the dynamic divisor variations during iterative pruning or not,
    # only available when `ip_dy_div` is `True`, e.g. --msk_config.ip_div_record=True. E-value: 0
    ip_div_record: bool = field(default=False)
    # Whether to use the radical strategy when `ip_dy_div` is enabled or not,
    # the radical strategy means when increasing or decreasing the divisor,
    # the another frequency counter will be cleared, e.g. --msk_config.ip_div_radical=True. E-value: 0
    ip_div_radical: bool = field(default=False)
    # Whether to enable the rewind mechanism for iterative pruning or not, e.g. --msk_config.ip_rewind=True. E-value: 0
    ip_rewind: bool = field(default=False)
    # The hyperparameters for `ip_rewind`, which is a list indicating:
    # [interval w.r.t. pruning, rewind number, number of excluded recent pruning],
    # e.g. --msk_config.ip_rewind_config=[10,5,10]. E-value: 0
    ip_rewind_config: list[int] = field(default_factory=lambda: [10, 5, 2])
    # The manner to exclude recent pruning operations for `ip_rewind`. Currently, it requires `ip_tb` to be enabled,
    # so that `dis` and `rewind` metrics can be accumulated. e.g. --msk_config.ip_rewind_exclude=latest. E-value: 0
    ip_rewind_exclude: str = field(
        default="common",
        metadata={"custom_args": {"choices": ["latest", "common", "null", "dis", "rewind"]}},
    )
    # Enable the gradient-based dynamic divisor for iterative pruning, e.g. --msk_config.ip_grad_div=True. E-value: 0
    ip_grad_div: bool = field(default=False)
    # Enable pool-based iterative pruning, e.g. --msk_config.ip_pool=True. E-value: 0
    ip_pool: bool = field(default=False)
    # The pool capacity when using `ip_pool`, e.g. --msk_config.ip_pool_size=10. E-value: 0
    ip_pool_size: int = field(default=10)
    # The enlarging mechanism for `ip_pool`, e.g. --msk_config.ip_pool_enlarge=search. E-value: 0
    ip_pool_enlarge: str = field(default="random", metadata={"custom_args": {"choices": ["random"]}})
    # The minimum metric counts when removing architectures from the pool when using `ip_pool`,
    # e.g. --msk_config.ip_pool_remove_min=5. E-value: 0
    ip_pool_remove_min: int = field(default=50)
    # The EMA coefficient for the pool metric when using `ip_pool`, it is used as the EMA of `AverageMeter`.
    # If set to `-1`, no EMA will be applied, using window average valued `ip_pool_remove_min` instead,
    # e.g. --msk_config.ip_pool_ema=0.9. E-value: 0
    ip_pool_ema: float = field(default=-1)
    # Randomly change the divisor after finding an architecture whne using `ip_pool`,
    # e.g. --msk_config.ip_pool_rand_div=True. E-value: 0
    ip_pool_rand_div: bool = field(default=False)
    # The buffer size for excessive architectures when using `ip_pool`, e.g. --msk_config.ip_pool_buffer=10. E-value: 0
    ip_pool_buffer: int = field(default=5)
    # Further merge dependency groups when using `merge_gp`, e.g. --msk_config.extreme_merge=True. E-value: 0
    extreme_merge: bool = field(default=False)
    # Minimum width of the subnet, represented by fractions, e.g. --msk_config.min_width=0.1. E-value: 0
    min_width: float = field(default=0.2)
    # The granularity of the subnet width, represented by fractions,
    # e.g. --msk_config.width_granularity=0.1. E-value: 0
    width_granularity: Union[list[float], float] = field(default=0.01)
    # Enable support subnet for iterative pruning, e.g. --msk_config.ip_sup_net=True. E-value: 0
    ip_sup_net: bool = field(default=False)
    # The minimum divisor for support net when using `ip_sup_net`, e.g. --msk_config.ip_sup_min_div=20. E-value: 0
    ip_sup_min_div: float = field(default=1.0)
    # Enable depth-wise pruning for iterative pruning, e.g. --msk_config.ip_dw=True. E-value: 0
    ip_dw: bool = field(default=False)
    # Whether to consider all possible depth for depth-wise pruning or not, e.g. --msk_config.ip_dw_all=True. E-value: 0
    ip_dw_all: bool = field(default=False)
    # Whether to use a fixed combination of depths for depth-wise pruning or not,
    # e.g. --msk_config.ip_dw_fixed=True. E-value: 0
    ip_dw_fixed: bool = field(default=False)
    # Whether to use the st depths space for iterative pruning or not, e.g. --msk_config.ip_dw_st=True. E-value: 0
    ip_dw_st: bool = field(default=False)
    # Whether to use metric broadcasting for iterative pruning or not, e.g. --msk_config.ip_broadcast=True. E-value: 0
    ip_broadcast: bool = field(default=False)
    # A coefficient for the sharpness of `ip_broadcast`, e.g. --msk_config.ip_broadcast_coef=0.1. E-value: 0
    ip_broadcast_coef: float = field(default=1.0)
    # Enable a fully random sampling schedule for iterative pruning,
    # e.g. --msk_config.ip_all_rand_sample=True. E-value: 0
    ip_all_rand_sample: bool = field(default=False)
    # Enable the experimental maybe buggy depth-independent `channel_nums` and `ch_divisor` for iterative pruning,
    # e.g. --msk_config.ip_dw_indie_ch=True. E-value: 0
    ip_dw_indie_ch: bool = field(default=False)
    # Enable Monte-Carlo Tree Search (MCTS) for iterative pruning,
    # currently only available when using `ip_dw_indie_ch`, e.g. --msk_config.ip_mcts=True. E-value: 0
    ip_mcts: bool = field(default=False)
    # The simulation number for MCTS, e.g. --msk_config.ip_mcts_sim=100. E-value: 0
    ip_mcts_sim: int = field(default=10)
    # The merging method used for the global MCTS metric and local distillation metric,
    # e.g. --msk_config.ip_mcts_merge=rank. E-value: 0
    ip_mcts_merge: str = field(default="rank", metadata={"custom_args": {"choices": ["rank", "add", "prob"]}})
    # The merging factor for the global MCTS metric and local distillation metric, the final metric is calculated by
    # `final_metric = global_metric * merge_factor + local_metric * (1 - merge_factor)`,
    # e.g. --msk_config.ip_mcts_merge_factor=0.8. E-value: 0
    ip_mcts_merge_factor: float = field(default=0.5)
    # The count coefficient used for Upper Confidence Trees (UCT) in MCTS,
    # e.g. --msk_config.ip_mcts_count_coef=0. E-value: 0
    ip_mcts_count_coef: float = field(default=1.0)
    # Using EMA instead averaging as the metric for iterative pruning, e.g. --msk_config.ip_force_ema=True. E-value: 0
    ip_force_ema: bool = field(default=False)
    # Enable random pruning baseline for iterative pruning, e.g. --msk_config.ip_rand_prune=True. E-value: 0
    ip_rand_prune: bool = field(default=False)
    # The temperature for the random pruning baseline, e.g. --msk_config.ip_rand_temp=1. E-value: 0
    ip_rand_temp: float = field(default=1.0)
    # Whether to recalibrate the subnet FLOPs after each pruning or not,
    # e.g. --msk_config.ip_recali_flops=True. E-value: 0
    ip_recali_flops: bool = field(default=False)
    # Add verbosity of `ip_recali_flops`, e.g. --msk_config.ip_recali_flops_verbose=True. E-value: 0
    ip_recali_flops_verbose: bool = field(default=False)
    # Whether to enforce a channel factor for all proxies or not, e.g. --msk_config.ip_enforce_ch=8. E-value: 0
    ip_enforce_ch: int = field(default=1)
    # A fraction to limit the minimum divisor a group, paired with `ip_enforce_ch`,
    # e.g. --msk_config.ip_enforce_ch_frac=0.2. E-value: 0
    ip_enforce_ch_frac: float = field(default=0.1)
    # The scaling for the recalculated channel numbers, e.g. --msk_config.ip_recalc_scale=4. E-value: 0
    ip_recalc_scale: int = field(default=1)
    # The warmup epochs for iterative pruning, e.g. --msk_config.ip_warm_up=50. E-value: 0
    ip_warm_up: int = field(default=0)
    # Enforce an iteration factor for dividing channels in iterative pruning, using `-1` to disable this feature,
    # e.g. --msk_config.ip_iter_factor=100. E-value: 0
    ip_iter_factor: int = field(default=-1)
    # Cleaning up metrics after each pruning operation for iterative pruning,
    # e.g. --msk_config.ip_clean=True. E-value: 0
    ip_clean: bool = field(default=False)
    # Using a new-style support network calculation for iterative pruning,
    # e.g. --msk_config.ip_new_sup=True. E-value: 0
    ip_new_sup: bool = field(default=False)


@dataclass
class AutoSTConfig(SmartConfig):
    # The number of subnets in the sampling space, e.g. --ast_config.subnet_num=200. E-value: 0
    subnet_num: int = field(default=200)
    # Minimum width of the subnet, represented by fractions, e.g. --ast_config.min_width=0.1. E-value: 0
    min_width: float = field(default=0.3)
    # The range defining the minimum~maximum subnets,
    # which can be automatically determined by the model's stage info and `min_width`,
    # e.g. --ast_config.subnet_range=auto, or manually assigned as [min_proxy, max_proxy] (`min_width` takes no effect),
    # e.g. --ast_config.subnet_range=[[[1,1,1,1],[0.3,0.3,0.3,0.3]],[[3,4,6,3],[1.0,1.0,1.0,1.0]]]. E-value: 0
    subnet_range: Union[list[list[Union[list[int], list[float]]]], str] = field(default="auto")
    # The granularity of the subnet width, represented by fractions,
    # e.g. --ast_config.width_granularity=0.01. E-value: 0
    width_granularity: float = field(default=0.1)
    # Target FLOPs, represented by fractions, e.g. --ast_config.target_flops=0.1. E-value: 0
    target_flops: float = field(default=0.1)
    # Bin count, the divided number of the sampling space, e.g. --ast_config.bin_count=3. E-value: 0
    bin_count: int = field(default=3)
    # The FLOPs range of each bin,
    # it could be automatically determined by min/max/target subnet FLOPs, e.g. --ast_config.bin_flops_range=auto,
    # or manually assigned as a list with length `len(bin_count) + 1`,
    # whose adjacent elements make up the border of a bin, e.g. --ast_config.bin_flops_range=[0.4, 0.6, 0.8, 1.0],
    # E-value: 0
    bin_flops_range: Union[list[float], str] = field(default="auto")
    # The subnet number in each bin, which can be automatically determined by passing 'auto', or manually assigned,
    # e.g. --ast_config.bin_subnet_num=[50, 100, 50]. E-value: 0
    subnet_num_per_bin: Union[list[int], str] = field(default="auto")
    # Sampling space build scheme, e.g. --ast_config.space_build_scheme=greedy_build. E-value: 0
    space_build_scheme: str = field(default="greedy_build")
    # Whether to include the minimum/maximum subnets in the sampling space,
    # e.g. --ast_config.include_min_max=True. E-value: 0
    include_min_max: bool = field(default=True)


@dataclass
class Config(SmartConfig):
    """
    Training configurations

    Using a config file: pass `--config_path=PATH_TO_CONFIG_FILE` to the command line.

    A general config file can be named as `MODEL_NAME`_`DATASET_NAME`_[`OTHERS`]+.yaml

    About `pyrallis` internal mechanism:
        1. Automatic arg_options:
            ```
            required = False
            dest = (Ignore top level Config)(Different levels of Configs).(field.name)
            default = field.default (dataclass.MISSING is available, and is turned into None)
            help = "magically generated by analyzing the sourcecode of the dataclass"
            type = field.type

            # Option string
            --dest
            ```

        2. Customized arg_options:
            ```
            options = field.metadata.get("custom_args", {})
            ```

        3. Priority:
            ```
            options = auto_arg_options()
            # Overwrite the auto-generated options with given ones, if any.
            options.update(custom_arg_options())
            # Only keep the arguments used by the Action constructor,
            # which is done by using `inspect` to get the full argspec of each action class
            action = options.get("action", "store")
            options = only_keep_action_args(options, action)
            ```

        4. Parsing:
            ```
            for arg in options:
                arg.action.type = 'str'

            raw_args = argparse.parse_args(options)
            args = yaml_parsing(raw_args)
            ```

    About "E-value" (Enforcement value):
        - 0 (e.g. `task`):
            - The default of `Config` will be used in most cases.
            - Config file placement is forbidden :D.
            - If a modification is needed, pass it from the command line.

        - 1 (e.g. `dataset`):
            - Prefer to be fixed in the config file.
            - Must be placed into the config file.
            - If a modification is needed, pass it from the command line.
            - About "1?CONFIG_NAME": The config may be placed in the config file or not,
              depending on the value of `CONFIG_NAME`.

        - 2 (e.g. `gpu`):
            - Prefer to be passed by the command line.
            - Config file placement is unnecessary. If you insist on putting it in the config file,
              please make sure that the value of the config is presented in the config file name.
            - Remember to pass it from the command line when it is used by the code.
            - About "2?CONFIG_NAME": The config may be recommended to be passed by the command line,
              depending on the value of `CONFIG_NAME`.

    Why do we need to consider the "E-value"?
        Currently, all the configs have three access path, which might be somehow confusing.
        The "E-value" is a way to remind us which config should be kept the same as its default value,
        which should be read from the config file and which should be passed by the command line manually.
    """

    """ General settings """
    # The tasks to be performed, e.g. --task=validate.
    # This config can also be a list, e.g. --task=[train,validate] (`[]` can be ignored]).
    # Any task supports additional "kwargs",
    # e.g. --task="'train(ARG=ARG_VALUE)'" (using "'...'" or '"..."' to wrap the value!).
    # Array-like `ARG_VALUE` should be wrapped by [...]; Map-like `ARG_VALUE` should be wrapped by {...}.
    # String `ARG_VALUE` should be wrapped by \"...\".
    # Note: Bash parsing tweaks
    #     1. Inside "..." wrapped string, `\"` will act as an escape inside the string.
    #     2. Inside '...' wrapped string, `\'` will act as an escape of the entire bash input.
    # E-value: 0
    task: str = field(default="train")
    # GPU ids for training, can be an integer or a list, e.g. --gpu=1. E-value: 2
    gpu: Union[list, int] = field(default=0)
    # Experiment name, e.g. --exp_name=debug. E-value: 2
    exp_name: str = field(default="temp")
    # Number of epochs, e.g. --epochs=500. E-value: 1
    epochs: int = field(default=200)
    # Batch size, e.g. --batch_size=64. For ddp, it is the global batch size. E-value: 1
    batch_size: int = field(default=128)
    # Batch size for validation, e.g. --val_batch_size=64. E-value: 1
    val_batch_size: Optional[int] = field(default=None)
    # Print frequency based on iterations, e.g. --print_freq=300. E-value: 1
    print_freq: int = field(default=100)
    # Random seed, e.g. --seed=42. To automatically generate a random seed, use --seed="". E-value: 1
    seed: Optional[int] = field(default=None)
    # Base directory for logging, e.g. --log_base_dir=log. E-value: 1
    log_base_dir: str = field(default="./.output")
    # Adopted training method, e.g. --train_way=legacy_st. E-value: 2
    train_way: str = field(
        default="typical_aug",
        metadata={"custom_args": {"choices": ["legacy_st"]}},
    )
    # A shortcut for assigning different sets of dispatch options, e.g. --dispatch_way="custom". E-value: 0
    dispatch_way: str = field(default="custom", metadata={"custom_args": {"choices": ["custom"]}})
    # Whether to reset batch statistics before testing or not, e.g. --reset_bn=False. E-value: 0
    reset_bn: bool = field(default=True)
    # A debug only parameter that skips all training logics,
    # and directly starts testing after assigned [iterations per epoch, epochs],
    # e.g. --debug_fast_test=[10,10]. E-value: 0
    debug_fast_test: list = field(default_factory=lambda: [-1, -1])
    # Whether to test subnets during training or not, e.g. --test_subnets=False. E-value: 0
    test_subnets: bool = field(default=False)
    # Whether to save the training scripts of each experiment or not, e.g. --save_scripts=False. E-value: 0
    save_scripts: bool = field(default=True)
    # Whether to use label smoothing during training or not, e.g. --label_smoothing=0.1. E-value: 0
    label_smoothing: float = field(default=0.0)
    # Whether to use cut-mix-up during training or not, e.g. --cutmixup=True. E-value: 0
    cutmixup: bool = field(default=False)
    # Enable this flag to occupy GPU memories completely, e.g. --exclusive_gpu=True. E-value: 0
    exclusive_gpu: bool = field(default=False)
    # The default checkpoint for tests. The given string should be the stem of the checkpoint without extensions,
    # and ".pth.tar" will be added automatically, e.g. --default_checkpoint=checkpoint. E-value: 2
    default_checkpoint: Optional[str] = field(default=None)
    # TODO: A flag denoting whether to use shared file system in multi-node DDP training or not.

    """ Model settings """
    # Model type, e.g. --model=resnet_56. E-value: 1
    model: str = field(
        default="wide_resnet_28_10",
        metadata={
            "custom_args": {
                "choices": [
                    "resnet_20",
                    "resnet_32",
                    "resnet_56",
                    "resnet_110",
                    "wide_resnet_16_8",
                    "wide_resnet_28_10",
                    "mobilenet_v3",
                    "resnet_34",
                    "resnet_50",
                    "vit_9",
                    "bnit",
                    "swin",
                    "vit_vmamba",
                ]
            }
        },
    )
    # The path to a trained model (used for evaluation), e.g. --checkpoint=/path/to/model.
    # Using --checkpoint="" to provide `None`. E-value: 0
    checkpoint: Optional[str] = field(default=None)
    # The path to a pretrained model (used for boosting training), e.g. --pretrained=/path/to/model.
    # Using --pretrained="" to provide `None`. E-value: 0
    pretrained: Optional[str] = field(default=None)
    # When loading a `pretrained` model, whether to resume the training state or not, e.g. --resume=False. E-value: 0
    resume: bool = field(default=False)
    # Enable the automatic resume mode, which attempts to resume the training from the latest checkpoint,
    # e.g. --auto_resume=True. E-value: 0
    auto_resume: bool = field(default=False)
    # During training, determine whether save the resuming information or not, e.g. --save_resume=False. E-value: 0
    save_resume: bool = field(default=False)
    # A list indicating the epochs, where checkpoints are saved individually instead of being overwritten,
    # e.g. --save_epochs=[100,200,300] (no space between elements!). E-value: 0
    save_epochs: Optional[list] = field(default=None)
    # The image size for Transformer-based models, e.g. --img_size=32. E-value: 1?model
    img_size: int = field(default=32)

    """ Dataset settings """
    # Dataset type, e.g. --dataset=cifar10. E-value: 1
    dataset: str = field(
        default="cifar100",
        metadata={"custom_args": {"choices": ["cifar10", "cifar100", "tinyimagenet", "imagenet"]}},
    )
    # Number of workers for data loading, e.g. --workers=8.
    # For ddp, it is the number of total workers w.r.t. all processes. E-value: 1
    workers: int = field(default=4)
    # Whether to use pin memory or not, e.g. --pin_memory=False. E-value: 0
    pin_memory: bool = field(default=True)
    # Path to the dataset, e.g. --data_path=/dataset/cifar100. E-value: 2
    data_path: str = field(default="/dataset/cifar100")
    # A list of resolutions for data augmentation, e.g. --resos=[128,144,160] (no space between elements!). E-value: 1
    resos: list = field(default_factory=lambda: [24, 28, 32])
    # Whether to use the load-to-memory dataset for specific datasets (such as the ImageNet) or not,
    # e.g. --load_to_mem=True. E-value: 0
    load_to_mem: bool = field(default=False)
    # Whether to enable the print-based debugging timer for specific datasets (such as the ImageNet) or not,
    # e.g. --enable_loader_timer=True. E-value: 0
    enable_loader_timer: bool = field(default=False)

    """ Optimizer settings """
    # Optimizer type, e.g. --optimizer=SGD. E-value: 1
    optimizer: str = field(default="SGD", metadata={"custom_args": {"choices": ["SGD", "adamw"]}})
    # Weight decay, e.g. --weight_decay=1e-3. E-value: 1
    weight_decay: float = field(default=5e-4)
    # Learning rate, e.g. --lr=0.05. E-value: 1
    lr: float = field(default=0.1)
    # Momentum (mostly for SGD only), e.g. --momentum=0.99. E-value: 1?optimizer
    momentum: float = field(default=0.9)
    # Whether to use Nesterov momentum or not (mostly for SGD only), e.g. --nesterov=False. E-value: 1?optimizer
    nesterov: bool = field(default=True)
    # The maximum norm of gradients, e.g. --grad_clip=5. E-value: 1?optimizer
    grad_clip: Optional[float] = field(default=None)

    """ Scheduler settings """
    # Learning rate scheduler type, e.g. --lr_scheduler=multistep. E-value: 1
    lr_scheduler: str = field(default="cosine", metadata={"custom_args": {"choices": ["cosine", "multistep"]}})
    # The learning rate decay factor (mostly for multistep only), e.g. --lr_gamma=0.1. E-value: 1?lr_scheduler
    lr_gamma: float = field(default=0.1)
    # A list of ratio-based learning rate decay steps (mostly for multistep only),
    # e.g. --lr_steps=[0.25,0.5,0.75] (no space between elements!). E-value: 1?lr_scheduler
    lr_steps: list = field(default_factory=lambda: [0.5, 0.75])
    # The T_max of cosine scheduler (mostly for cosine only), e.g. --cosine_T_max=200.
    # Use "None" denotes no cycling learning rate would be used. E-value: 1?lr_scheduler
    t_max: Optional[int] = field(default=None)
    # Warm up cosine if needed, e.g. --warm_up_cosine_epoch=10. E-value: 1?lr_scheduler
    warm_up_cosine_epoch: int = field(default=10)

    """ Baseline settings """
    # The coefficient for the main loss, e.g. --ct_main_coef=0.5. E-value: 0
    ct_main_coef: float = field(default=0.5)

    """ Legacy ST settings """
    # The coefficient for the main loss, e.g. --st_main_coef=2.0. E-value: 0
    st_main_coef: float = field(default=0.5)
    # The coefficient for the supplementary loss, e.g. --st_sup_coef=0.5. E-value: 0
    st_sup_coef: float = field(default=5.0)
    # The coefficient for the subnet-target loss, e.g. --st_tar_coef=1.0. E-value: 0
    st_tar_coef: float = field(default=0)
    # The warm-up epochs, where only the teacher is trained, e.g. --st_warmup_epochs=0. E-value: 0
    st_warmup_epochs: int = field(default=0)
    # Whether to use the auto temperature trick or not, e.g. --st_auto_t=True. E-value: 0
    st_auto_t: bool = field(default=False)
    # Whether to use the auto temperature trick for ground truth or not, e.g. --gt_auto_t=True. E-value: 0
    gt_auto_t: bool = field(default=False)

    """ Legacy ST dispatch settings """
    # For dynamic models, dispatch for sampling mode, where
    # 'd' for depth, 'w' for width, and 'dw' for depth-width, e.g. --dispatch=dw_basic. E-value: 0
    dimension: Optional[str] = field(
        default=None,
        metadata={
            "custom_args": {
                "choices": [
                    "null",
                    "d_basic",
                    "w_basic",
                    "w_mip",
                    "w_masked",
                    "dw_basic",
                ]
            }
        },
    )
    # The space used for subnet sampling, e.g. --proxy_space=dw_basic. E-value: 0
    proxy_space: Optional[str] = field(
        default=None,
        metadata={
            "custom_args": {
                "choices": [
                    "null",
                    "d_basic",
                    "w_basic",
                    "w_manual",
                    "w_mip",
                    "w_masked",
                    "dw_basic",
                    "dw_auto",
                    "dw_manual",
                ]
            }
        },
    )
    # The method used to generate the output indices, e.g. --output_indices=warm_up_l1. E-value: 0
    output_indices: Optional[str] = field(
        default=None,
        metadata={
            "custom_args": {
                "choices": [
                    "null",
                    "warm_up_l1",
                    "warm_up_l1_width",
                    "warm_up_l1_width_dep",
                ]
            }
        },
    )
    # Whether to track the runtime L1 of the weights, e.g. --st_track_l1=False. E-value: 0
    st_track_l1: bool = field(default=False)
    # Whether to track the weight L1 order and its grad order, e.g. --st_track_order=False. E-value: 0
    st_track_order: bool = field(default=False)
    # Whether to track the subnet performance during training, e.g. --st_track_subnet_perf=False. E-value: 0
    st_track_subnet_perf: bool = field(default=False)

    """ Nested settings """
    # Settings about AutoST.
    ast_config: AutoSTConfig = field(default_factory=AutoSTConfig)
    msk_config: MaskConfig = field(default_factory=MaskConfig)

    def __post_init__(self):
        """
        Post-initialization.
        Put all setting stuffs (w.r.t. the CMD arguments and config file) here
        """

        """ User settings """

        # Backup original settings
        self.original_cfg = copy.deepcopy(self)

        # Obtain the root directory of the project based on `pyrootutils`
        self.pj_root = os.environ["PROJECT_ROOT"]
        # Derive number of classes from dataset
        self.num_classes = {
            "cifar10": 10,
            "cifar100": 100,
            "tinyimagenet": 200,
            "imagenet": 1000,
        }[self.dataset]
        # Infer epoch-based steps for multistep scheduler and replace the ratio-based ones
        self.lr_steps = [int(step * self.epochs) for step in self.lr_steps]
        # Derive the log directory from log_base_dir and exp_name
        self.log_dir = os.path.join(self.log_base_dir, self.exp_name)

        """ DDP-based settings """

        self.is_ddp = isinstance(self.gpu, list) and len(self.gpu) > 1

        # Set some ddp parameters. It is expected to raise `KeyError` if the program is not launched by `torchrun`.
        self.group_rank = int(os.environ.get("GROUP_RANK", 0))
        self.rank = int(os.environ.get("RANK", 0))
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        self.role_rank = int(os.environ.get("ROLE_RANK", 0))
        self.world_size = int(os.environ.get("WORLD_SIZE", 1))
        self.local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
        self.role_world_size = int(os.environ.get("ROLE_WORLD_SIZE", 1))
        self.master_addr = os.environ.get("MASTER_ADDR", "localhost")
        self.master_port = int(os.environ.get("MASTER_PORT", -1))
        self.torchelastic_restart_count = int(os.environ.get("TORCHELASTIC_RESTART_COUNT", 0))
        self.torchelastic_max_restarts = int(os.environ.get("TORCHELASTIC_MAX_RESTARTS", 0))
        self.torchelastic_run_id = os.environ.get("TORCHELASTIC_RUN_ID", "")
        self.torchrun_args = os.environ.get("TORCHRUN_ARGS", "")

        # Set cuda device of current process
        if isinstance(self.gpu, int):
            self.device = self.gpu
        elif isinstance(self.gpu, list):
            self.device = self.gpu[self.local_rank]
        else:
            raise ValueError(f"Unknown gpu type: {self.gpu}")
        torch.cuda.set_device(self.device)

        # Initialize the process group
        dist.init_process_group("nccl")
        self.local_pg, self.all_local_pgs = dist.new_subgroups(self.local_world_size)

        # Revise the batch size for ddp training to obtain local batch size
        self.batch_size = self.batch_size // self.world_size
        # Revise the worker number for ddp training to obtain local worker number
        self.workers = max(self.workers // self.local_world_size, 0)
        # Revise the seed for ddp training to obtain local seed,
        # it is necessary to update the original seed (rank 0 seed) for reproducibility
        self.seed = (
            broadcast_one_object(
                (torch.seed() % 2**32 if self.seed is None else self.seed),
                0,
                self.is_ddp,
            )
            + self.rank
        )
        self.original_cfg.seed = broadcast_one_object(self.seed, 0, self.is_ddp)

        """ Initialization of runtime settings """

        # Predefine all runtime variables for type hinting
        self.rt_tmp_var: TempVariable = TempVariable()
        self.rt_epoch: int = 0
        self.rt_iter: int = 0
        self.rt_mode: str = "train"  # or "val" or "test" or "reset_bn"
        self.rt_logger: logging.Logger | PlaceHolder = PlaceHolder()
        self.rt_tb_logger: SummaryWriter | PlaceHolder = PlaceHolder()
        self.rt_train_loader: DataLoader | PlaceHolder = PlaceHolder()
        self.rt_val_loader: DataLoader | PlaceHolder = PlaceHolder()
        self.rt_model: nn.Module | PlaceHolder = PlaceHolder()
        self.rt_criterion: nn.Module | PlaceHolder = PlaceHolder()
        self.rt_optimizer: torch.optim.Optimizer | PlaceHolder = PlaceHolder()
        self.rt_lr_scheduler: torch.optim.lr_scheduler.LRScheduler | PlaceHolder = PlaceHolder()

        """ Hooks definition """

        # def _(globals: Dict, locals: Dict) -> None: ...
        self.pre_batch_hooks: list[Callable[[Dict, Dict], None]] = []
        self.pre_teacher_hooks: list[Callable[[Dict, Dict], None]] = []
        self.post_teacher_hooks: list[Callable[[Dict, Dict], None]] = []
        self.student_pre_backward_hooks: list[Callable[[Dict, Dict], None]] = []
        self.post_student_hooks: list[Callable[[Dict, Dict], None]] = []

        """ Register the runtime getter and setter """

        # Freeze the `Config` to avoid new value assignment except for `rt_` variables, and
        # bound the getter of the `Config` to allow keyword argument overwriting.
        for sub_cfg in filter(lambda x: isinstance(x, SmartConfig), vars(self).values()):
            sub_cls = type(sub_cfg)
            sub_cls.bound_kwargs()
            sub_cls.freeze_configs()

    def __hash__(self):
        # TODO: Better hash scheme?
        return hash(self.__repr__())

    def register_pre_batch_hook(self, hook: Callable[[Dict, Dict], None]) -> None:
        with Config.suppress_warn():
            self.pre_batch_hooks.append(hook)

    def register_pre_teacher_hook(self, hook: Callable[[Dict, Dict], None]) -> None:
        with Config.suppress_warn():
            self.pre_teacher_hooks.append(hook)

    def register_post_teacher_hook(self, hook: Callable[[Dict, Dict], None]) -> None:
        # TODO: addd `prepend` and `with_kwargs`
        with Config.suppress_warn():
            self.post_teacher_hooks.append(hook)

    def register_student_pre_backward_hook(self, hook: Callable[[Dict, Dict], None]) -> None:
        with Config.suppress_warn():
            self.student_pre_backward_hooks.append(hook)

    def register_post_student_hook(self, hook: Callable[[Dict, Dict], None]) -> None:
        with Config.suppress_warn():
            self.post_student_hooks.append(hook)


cfg: Config = pyrallis.parse(config_class=Config, config_path=None)
