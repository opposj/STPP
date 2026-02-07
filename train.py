"""
Training script

Recommendations:
    1) Avoid assigning new values to the global `_args` variable or changing an existing config.
    If necessary, assign the variable to `rt_tmp_var`. When accessing any `rt_` variable,
    make sure to fetch them at the beginning of the function, using `CONFIG_NAME = cfg.rt_CONFIG_NAME`.
    Actually, it seems that fetching all configs (not only runtime ones) in such a way is a good practice.
    2) For each new exploration, extra configurations had better be put in the `Config` class under an overall comment
    and start with a certain prefix, such as `\"\"\" New exploration settings \"\"\"` and `new_exp_CONFIG_NAME`.
    3) Try to fully utilize the functionality of `__post_init__` in the `Config` class to
    set up some stuffs automatically.
    4) Do not define other global variables other than `_args`.
    5) Whether we use or not, the interface had better be `(**kwargs)` for maximum
    flexibility. However, for signatures that really require some determined names,
    better to use `(..., **kwargs)` as the interface.
    6) Do not use `print` to print logs. Use the `info` of `rt_logger` instead.
    7) We do not need to use `global _args` frequently. Just fetch from the global as `cfg`.
    8) It is a good habit to write comments during coding :D.
    9) Make sure to pass each argument in the form of `ARG_NAME=ARG_VALUE`. In order to overwrite a `cfg` value via
    passing a keyword argument, remember to use the same name as the one in the `Config` class.
    10) The output log directory had better be './.output' under the project root directory,
    and all `nohup` output files be named as "*.out" under the output log directory. Otherwise, you need to modify
    the logic of excluding log files in the `set_log_and_save_config` function.
    11) Do not pass `**kwargs` to any function! If necessary, pass the arguments explicitly.
    The design philosophy lies in that `**kwargs` is only used to pass task arguments from the command line.

Git usage:
    Case 1: I want to start a new exploration.
        1) Create a new branch from the `master` branch or your own branch.
        (In Pycharm, just checkout the commit, where you want to start a new exploration, and create a new branch there.
        Pycharm will automatically checkout to the new branch.)
        2) Do anything you want without any worries :D, and commit your changes over and over again!

    Case 2: I have written some basically useful codes and want to merge it into another branch.
        1) Make sure your current workspace has no uncommitted changes.
        2) Checkout to the branch you want to merge into.
        3) Cherry-pick the commit you want to merge into the current branch.
        (You might need to cherry-pick multiple commits
        if your desired updates for the current branch depend on multiple commits.). If any conflict occurs,
        solve the Three-way merge and jump tp "step 7".
        4) Reset the current branch to the commit before cherry-picking, remember to choose the "soft" option.
        5) Open the "Commit" panel (which is on the left side of the Pycharm window) and commit your changes in detail.
        (You can open each file and see the changes you have made,
        there will be a selection box on the left side of each changed block.
        Just partially select the changes you want to commit!
        What is more, you can manually delete some changes so that those changes will not be committed.)
        6) Checkout back to your branch and just discard the changes that are not needed for the current branch.
        7) (Optional) Rebase your branch to the newly committed one in another branch,
        if any conflict occurs, select your changes.
        * Note that you can also use `git merge` to merge the changes from your branch into another branch
        if your branch is really messy.

    * For remote syncing after checkout, I highly recommend using the "Sync with Deployed to ..." in Pycharm. Although,
    most of the time, you just need to "Ctrl+S" again to sync with the remote server.
"""

""" Always keep `pyrootutils` and its `setup_root` at the top of the file """

import pyrootutils

pyrootutils.setup_root(
    __file__,
    indicator=".project-root",
    project_root_env_var=True,
    dotenv=False,
    pythonpath=True,
    cwd=True,
)

import builtins
import functools
import inspect
import itertools
import logging
import math
import operator
import os
import random
import re
import sys
import time
import warnings
from collections import defaultdict, deque
from contextlib import contextmanager
from functools import partial, reduce, update_wrapper
from typing import Union

import matplotlib.pyplot as plt
import numpy as np
import pyrallis
import thop
import torch
import torch.distributed as dist
import torch.nn.functional as F
from matplotlib import rcParams
from torch import nn
from torch.backends import cudnn
from torch.distributed.elastic.multiprocessing.errors import record
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

rcParams["font.family"] = "Times New Roman"

from stuffs import (
    REGISTRY,
    all_gather_one_object,
    broadcast_one_object,
    gather_one_object,
    isolate_random,
)
from config import Config, cfg

""" Put all snippets below this line. Classes first, then functions """

if os.environ.get("ISTP_VIZ_NET_CMP"):
    if _istp_viz_net_cmp_bin_number := os.environ.get("ISTP_VIZ_NET_CMP_BIN"):
        _istp_viz_net_cmp_pool = []
        _istp_viz_net_cmp_pool_path: str | None = f".output/_tmp_data/r50_pool_bin{_istp_viz_net_cmp_bin_number}.pkl"
        _istp_viz_net_cmp_additional_pool_path: str | None = (
            "./.output/r50_c100_st_ip_viz_sparse_pattern_and_net_search/subnet_bin_pools.pkl"
        )
        _istp_viz_net_cmp_total_num = 1000
        _istp_viz_net_cmp_target_range: tuple[float, float] | None = None
        _istp_viz_net_cmp_counter_limit = 50
    else:
        _istp_viz_net_cmp_pool = []
        _istp_viz_net_cmp_pool_path: str | None = ".output/_tmp_data/r50_pool_216.pkl"
        _istp_viz_net_cmp_additional_pool_path: str | None = (
            "./.output/r50_c100_st_ip_t0.15_freq400_p16_all/test_all_for_viz.txt"
        )
        _istp_viz_net_cmp_total_num = 200
        _istp_viz_net_cmp_target_range = (0.14, 0.16)
        _istp_viz_net_cmp_counter_limit = 50


if os.environ.get("DEBUG_NUMPY_OVERFLOW"):
    warnings.filterwarnings("error", category=RuntimeWarning, message="overflow")


class set_running_statistics:
    def __init__(self, model, train_loader):
        self._model: nn.Module = model
        self._train_loader: DataLoader = train_loader

        with self:
            self.__set_bn_stats()

    def __enter__(self):
        setattr(self, "_old_mode", cfg.rt_mode)
        setattr(self, "_old_training", self._model.training)

        with Config.suppress_warn():
            cfg.rt_mode = "reset_bn"

        self._model.train()
        self._model.apply(self.__adjust_bn_layers)

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._model.apply(self.__restore_bn_layers)
        self._model.train(getattr(self, "_old_training"))

        with Config.suppress_warn():
            cfg.rt_mode = getattr(self, "_old_mode")

        delattr(self, "_old_mode")
        delattr(self, "_old_training")

    def __set_bn_stats(self):
        cnt = 0
        with torch.no_grad():
            for batch_idx, (images, _, _) in enumerate(self._train_loader):
                self._model.apply(lambda m: self.__adjust_momentum(m, batch_idx))
                images = images.cuda(non_blocking=True)
                _ = self._model(images)
                cnt += images.size(0)
                if cnt >= (4000 // cfg.world_size):
                    break

    @staticmethod
    def __adjust_bn_layers(module: nn.Module):
        if isinstance(module, nn.SyncBatchNorm):
            setattr(module, "_old_momentum", module.momentum)
            setattr(module, "_old_training", module.training)
            setattr(module, "_old_track_running_stats", module.track_running_stats)

            module.momentum = 1.0
            module.training = True
            module.track_running_stats = True

            # This should be placed after setting `module.track_running_stats = True`
            module.reset_running_stats()

    @staticmethod
    def __restore_bn_layers(module: nn.Module):
        if isinstance(module, nn.SyncBatchNorm):
            module.momentum = getattr(module, "_old_momentum")
            module.training = getattr(module, "_old_training")
            module.track_running_stats = getattr(module, "_old_track_running_stats")

            delattr(module, "_old_momentum")
            delattr(module, "_old_training")
            delattr(module, "_old_track_running_stats")

    @staticmethod
    def __adjust_momentum(module: nn.Module, t):
        if isinstance(module, nn.SyncBatchNorm):
            module.momentum = 1 / (t + 1)


class local_rank_zero_only_context:
    """
    A decorator that make the contextmanager only executes its contents on local_rank 0.
    In addition, it is possible to cancel this behavior by calling `with local_rank_zero_only_context.cancel():`.
    """

    local_rank: int = int(os.environ.get("LOCAL_RANK", 0))
    cancelled: bool = False

    def __init__(self, cls):
        class Wrapper(cls):
            def __init__(self, *args, **kwargs):
                if local_rank_zero_only_context.activated():
                    super().__init__(*args, **kwargs)

            def __enter__(self):
                if local_rank_zero_only_context.activated():
                    return super().__enter__()
                else:
                    sys.settrace(lambda frame, event, arg: None)
                    inspect.currentframe().f_back.f_trace = self.__tmp_trace__

            def __exit__(self, exc_type, exc_val, exc_tb):
                if local_rank_zero_only_context.activated():
                    super().__exit__(exc_type, exc_val, exc_tb)
                else:
                    return True

            @staticmethod
            def __tmp_trace__(frame, event, arg):
                raise

        update_wrapper(self, cls)
        self.wrapped_cls = Wrapper

    def __call__(self, *args, **kwargs):
        return self.wrapped_cls(*args, **kwargs)

    @classmethod
    def activated(cls):
        return cls.cancelled or cls.local_rank == 0

    @classmethod
    @contextmanager
    def cancel(cls):
        cls.cancelled = True
        yield
        cls.cancelled = False


class local_rank_zero_only:
    """
    A decorator that only executes the decorated function on local_rank 0.
    In addition, it is possible to cancel this behavior by calling `with local_rank_zero_only.cancel():`.
    """

    local_rank: int = int(os.environ.get("LOCAL_RANK", 0))
    cancelled: bool = False

    def __init__(self, func):
        self.wrapped_func = func
        update_wrapper(self, func)

    def __call__(self, *args, **kwargs):
        result = self.wrapped_func(*args, **kwargs) if local_rank_zero_only.activated() else None
        return result

    def __get__(self, instance, owner):
        if isinstance is not None:
            return partial(self.__call__, instance)
        elif owner is not None:
            return partial(self.__call__, owner)
        else:
            return TypeError("__get__(None, None) is invalid")

    @classmethod
    def activated(cls):
        return cls.cancelled or cls.local_rank == 0

    @classmethod
    @contextmanager
    def cancel(cls):
        cls.cancelled = True
        yield
        cls.cancelled = False


class L1GapMetric(torch.nn.L1Loss):
    def __init__(self, size_average=None, reduce=None, reduction: str = "mean") -> None:
        if reduction == "batchmean":
            reduction = "mean"

        super().__init__(size_average, reduce, reduction)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return super().forward(input.exp(), target)


class L2GapMetric(torch.nn.MSELoss):
    def __init__(self, size_average=None, reduce=None, reduction: str = "mean") -> None:
        if reduction == "batchmean":
            reduction = "mean"

        super().__init__(size_average, reduce, reduction)

    def forward(self, input: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return super().forward(input.exp(), target)


class AverageMeter:
    """Computes and stores the average and current value"""

    val: Union[float, torch.Tensor]
    avg: Union[float, torch.Tensor]
    sum: Union[float, torch.Tensor]
    ema: Union[float, torch.Tensor]
    count: int

    __all: list[float] | list[torch.Tensor]
    __queue: deque[float] | deque[torch.Tensor]

    __cur_epoch: int
    __last_epoch: int
    __cur_iter: int
    __last_iter: int

    def __init__(
        self,
        save_all: bool = False,
        avg_window: int | None = None,
        epoch_fresh: int | None = None,
        iter_fresh: int | None = None,
        ema_coef: float | None = None,
    ):
        """
        Note that, the `ema_coef` works like: `ema = ema * ema_coef + val * (1 - ema_coef)`.
        """
        assert epoch_fresh is None or iter_fresh is None, "Only one of `epoch_fresh` and `iter_fresh` can be set!"

        self.__save_all = save_all
        self.__avg_window = avg_window
        self.__epoch_fresh = epoch_fresh
        self.__iter_fresh = iter_fresh
        self.__ema_coef = ema_coef

        self.reset()

    def __repr__(self):
        return (
            f"val: {self.val:.2f}, avg: {self.avg:.2f}, sum: {self.sum:.2f}, ema: {self.ema:.2f}, count: {self.count}"
        )

    def __len__(self):
        return self.count

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.ema = 0
        self.count = 0

        if self.__save_all:
            self.__all = []

        if self.__avg_window is not None:
            self.__queue = deque(maxlen=self.__avg_window)

        if self.__epoch_fresh is not None:
            self.__cur_epoch = self.__last_epoch = cfg.rt_epoch

        if self.__iter_fresh is not None:
            self.__cur_iter = self.__last_iter = cfg.rt_iter

    def update(self, val: Union[float, torch.Tensor], n: int = 1, n_as_batch: bool = True):
        if self.__epoch_fresh is not None:
            self.__cur_epoch = cfg.rt_epoch
            if (self.__cur_epoch - self.__last_epoch) >= self.__epoch_fresh:
                self.reset()

        if self.__iter_fresh is not None:
            self.__cur_iter = cfg.rt_iter
            if (self.__cur_iter - self.__last_iter) >= self.__iter_fresh:
                self.reset()

        self.val = val
        self.sum += val * n
        self.count += n

        if self.__save_all:
            self.__all.append(val)

        if self.__avg_window is not None:
            self.__queue.extend([val] * n) if not n_as_batch else self.__queue.append(val)
            self.avg = builtins.sum(self.__queue) / len(self.__queue)

            if self.__ema_coef is not None:
                self.ema = reduce(
                    lambda x, y: x * self.__ema_coef + y * (1 - self.__ema_coef),
                    self.__queue,
                )
        else:
            self.avg = self.sum / self.count

            if self.__ema_coef is not None:
                self.ema = reduce(
                    lambda x, y: x * self.__ema_coef + y * (1 - self.__ema_coef),
                    [self.ema] + (([val] * n) if not n_as_batch else [val]),
                )

    def gather_metrics(self, metric_names: list[str] | None = None, rt: bool = False):
        """Gather metrics from all ranks and average them."""
        # TODO: Better calculate `avg` via gathered `sum` and `count`.

        if not cfg.is_ddp:
            return {metric: getattr(self, metric) for metric in metric_names} if rt else None

        if metric_names is None:
            metric_names = ["val", "avg"]

        metrics: list[float] = [getattr(self, metric) for metric in metric_names]
        all_metrics = [metrics] * dist.get_world_size()
        dist.all_gather_object(all_metrics, metrics)

        avg_metrics = zip(metric_names, (np.mean(_m) for _m in zip(*all_metrics)))
        if rt:
            return dict(avg_metrics)
        else:
            [setattr(self, nm, m) for nm, m in avg_metrics]

    def sync_metrics(self):
        assert cfg.msk_config.iterative_pruning

        if not cfg.is_ddp:
            return

        metric_names = ("val", "ema", "sum", "count")
        metrics: list[float] = [getattr(self, metric) for metric in metric_names]
        all_metrics = [metrics] * dist.get_world_size()
        dist.all_gather_object(all_metrics, metrics)

        avg_metrics = zip(
            metric_names,
            (np.mean(_m) for _i, _m in enumerate(zip(*all_metrics))),
        )
        [setattr(self, nm, m) for nm, m in avg_metrics]
        self.avg = self.sum / self.count


class SmarterAppend(object):
    """
    A context manager for writing to a file, that can detect whether it is the first time to write to the file.
    If it is the first time, it will use 'w' to open the file, otherwise it will use 'a' to open the file.
    """

    _local_rank = int(os.environ.get("LOCAL_RANK", 0))
    _called_count = defaultdict(bool)

    def __init__(self, file_path):
        if not os.path.exists(dir_name := os.path.dirname(file_path)):
            os.makedirs(dir_name)
        self.file_path = file_path

    def __enter__(self):
        file_path = self.file_path if self._local_rank == 0 else os.devnull
        self.file = open(
            file_path,
            "w" if not self.__class__._called_count[self.file_path] else "a",
        )
        self.__class__._called_count[self.file_path] = True
        return self.file

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.file.close()


class CosineAnnealingWarmupRestarts(torch.optim.lr_scheduler.LRScheduler):
    """
    optimizer (Optimizer): Wrapped optimizer.
    first_cycle_steps (int): First cycle step size.
    cycle_mult(float): Cycle steps magnification. Default: -1.
    max_lr(float): First cycle's max learning rate. Default: 0.1.
    min_lr(float): Min learning rate. Default: 0.001.
    warmup_steps(int): Linear warmup step size. Default: 0.
    gamma(float): Decrease rate of max learning rate by cycle. Default: 1.
    last_epoch (int): The index of last epoch. Default: -1.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        first_cycle_steps: int,
        cycle_mult: float = 1.0,
        max_lr: float = 0.1,
        min_lr: float = 0.001,
        warmup_steps: int = 0,
        gamma: float = 1.0,
        last_epoch: int = -1,
    ):
        assert warmup_steps < first_cycle_steps

        self.first_cycle_steps = first_cycle_steps  # first cycle step size
        self.cycle_mult = cycle_mult  # cycle steps magnification
        self.base_max_lr = max_lr  # first max learning rate
        self.max_lr = max_lr  # max learning rate in the current cycle
        self.min_lr = min_lr  # min learning rate
        self.warmup_steps = warmup_steps  # warmup step size
        self.gamma = gamma  # decrease rate of max learning rate by cycle

        self.cur_cycle_steps = first_cycle_steps  # first cycle step size
        self.cycle = 0  # cycle count
        self.step_in_cycle = last_epoch  # step size of the current cycle

        super(CosineAnnealingWarmupRestarts, self).__init__(optimizer, last_epoch)

        # set learning rate min_lr
        self.init_lr()

    def init_lr(self):
        self.base_lrs = []
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.min_lr
            self.base_lrs.append(self.min_lr)

    def get_lr(self) -> float | list[float]:
        if self.step_in_cycle == -1:
            return self.base_lrs
        elif self.step_in_cycle < self.warmup_steps:
            return [
                (self.max_lr - base_lr) * self.step_in_cycle / self.warmup_steps + base_lr for base_lr in self.base_lrs
            ]
        else:
            return [
                base_lr
                + (self.max_lr - base_lr)
                * (
                    1
                    + math.cos(
                        math.pi * (self.step_in_cycle - self.warmup_steps) / (self.cur_cycle_steps - self.warmup_steps)
                    )
                )
                / 2
                for base_lr in self.base_lrs
            ]

    def step(self, epoch=None):
        if epoch is None:
            epoch = self.last_epoch + 1
            self.step_in_cycle = self.step_in_cycle + 1
            if self.step_in_cycle >= self.cur_cycle_steps:
                self.cycle += 1
                self.step_in_cycle = self.step_in_cycle - self.cur_cycle_steps
                self.cur_cycle_steps = (
                    int((self.cur_cycle_steps - self.warmup_steps) * self.cycle_mult) + self.warmup_steps
                )
        else:
            if epoch >= self.first_cycle_steps:
                if self.cycle_mult == 1.0:
                    self.step_in_cycle = epoch % self.first_cycle_steps
                    self.cycle = epoch // self.first_cycle_steps
                else:
                    n = int(
                        math.log(
                            (epoch / self.first_cycle_steps * (self.cycle_mult - 1) + 1),
                            self.cycle_mult,
                        )
                    )
                    self.cycle = n
                    self.step_in_cycle = epoch - int(
                        self.first_cycle_steps * (self.cycle_mult**n - 1) / (self.cycle_mult - 1)
                    )
                    self.cur_cycle_steps = self.first_cycle_steps * self.cycle_mult ** (n)
            else:
                self.cur_cycle_steps = self.first_cycle_steps
                self.step_in_cycle = epoch

        self.max_lr = self.base_max_lr * (self.gamma**self.cycle)
        self.last_epoch = math.floor(epoch)
        for param_group, lr in zip(self.optimizer.param_groups, self.get_lr()):
            param_group["lr"] = lr


class RASampler(torch.utils.data.Sampler):
    """
    Batch Sampler with Repeated Augmentations (RA)
    - dataset_len: original length of the dataset
    - batch_size
    - repetitions: instances per image
    - len_factor: multiplicative factor for epoch size
    """

    # noinspection PyMissingConstructor
    def __init__(
        self,
        dataset_len,
        batch_size,
        repetitions=1,
        len_factor=3.0,
        shuffle=False,
        drop_last=False,
    ):
        self.dataset_len = dataset_len
        self.batch_size = batch_size
        self.repetitions = repetitions
        self.len_images = int(dataset_len * len_factor)
        self.shuffle = shuffle
        self.drop_last = drop_last

    def shuffler(self):
        if self.shuffle:
            new_perm = lambda: iter(np.random.permutation(self.dataset_len))
        else:
            new_perm = lambda: iter(np.arange(self.dataset_len))
        shuffle = new_perm()
        while True:
            try:
                index = next(shuffle)
            except StopIteration:
                shuffle = new_perm()
                index = next(shuffle)
            for repetition in range(self.repetitions):
                yield index

    def __iter__(self):
        shuffle = iter(self.shuffler())
        seen = 0
        batch = []
        for _ in range(self.len_images):
            index = next(shuffle)
            batch.append(index)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def __len__(self):
        if self.drop_last:
            return self.len_images // self.batch_size
        else:
            return (self.len_images + self.batch_size - 1) // self.batch_size


class CheckpointSaver:
    __registers: defaultdict[str, defaultdict[str, float]] = defaultdict(lambda: defaultdict(float))

    @classmethod
    def save(cls, prec1, prec5, epoch, tag="", **kwargs):
        # Remember best prec@1 and save checkpoint
        register = cls.__registers[tag]
        pre_prec1, pre_prec5 = register["best_prec1"], register["best_prec5"]
        is_best = prec1 > pre_prec1
        register["best_prec1"] = max(prec1, pre_prec1)
        register["best_prec5"] = max(prec5, pre_prec5)

        # Save the checkpoint, including the resuming information if necessary
        things_to_save = {
            "epoch": epoch + 1,
            "state_dict": cfg.rt_model.state_dict(),
            "best_prec1": register["best_prec1"],
            "best_prec5": register["best_prec5"],
        }

        if cfg.save_resume:
            things_for_resume_no_gather = {
                "optimizer": cfg.rt_optimizer.state_dict(),
                "scheduler": cfg.rt_lr_scheduler.state_dict(),
            }
            things_for_resume_gather = dict(
                map(
                    lambda x: (
                        x[0],
                        gather_one_object(
                            x[1],
                            cfg.local_rank == 0,
                            0,
                            cfg.is_ddp,
                            cfg.local_pg,
                            is_group_rank=True,
                        ),
                    ),
                    {
                        "seed": cfg.seed,
                        "torch_rng_state": torch.get_rng_state(),
                        "torch_cuda_rng_state": torch.cuda.get_rng_state(cfg.device),
                        "torch_data_rng_state": cfg.rt_train_loader.generator.get_state(),
                        "numpy_rng_state": np.random.get_state(),
                        "python_rng_state": random.getstate(),
                    }.items(),
                )
            )
            things_for_resume = things_for_resume_no_gather | things_for_resume_gather
        else:
            things_for_resume = {}

        save_checkpoint(
            state=things_to_save,
            is_best=is_best,
            ckpt_name="checkpoint",
            resume_state=things_for_resume,
            tag=tag,
        )

    @classmethod
    def get(cls, tag="") -> tuple[float, float]:
        register = cls.__registers[tag]
        return register["best_prec1"], register["best_prec5"]

    @classmethod
    def load(cls, prec1, prec5, tag=""):
        register = cls.__registers[tag]
        register["best_prec1"] = prec1
        register["best_prec5"] = prec5


class CUDABenchmark:
    def __init__(self, device=None, stream=None, warmup=5, run=10):
        self.device = device if device is not None else torch.cuda.current_device()
        self.stream = stream if stream is not None else torch.cuda.current_stream()
        self.warmup = warmup
        self.run = run
        self.timings = []

    def about(self, desc="void", msg=True):
        if msg:

            def _record(func, *args, **kwargs):
                timings = self._benchmark(func, *args, **kwargs)
                self._print(desc)
                return timings

        else:

            def _record(func, *args, **kwargs):
                return self._benchmark(func, *args, **kwargs)

        return _record

    def _benchmark(self, func, *args, **kwargs):
        for i in range(self.warmup):
            func(*args, **kwargs)
        torch.cuda.synchronize(self.device)

        self.timings.clear()
        for i in range(self.run):
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(self.device)
            start_event.record(self.stream)
            start_time = time.perf_counter()
            func(*args, **kwargs)
            end_event.record(self.stream)
            torch.cuda.synchronize(self.device)
            end_time = time.perf_counter()
            gpu_time = start_event.elapsed_time(end_event)
            total_time = (end_time - start_time) * 1000
            self.timings.append(
                {
                    "iteration": i + 1,
                    "gpu_time_ms": gpu_time,
                    "total_time_ms": total_time,
                    "gpu_utilization": gpu_time / total_time * 100 if total_time > 0 else 0,
                }
            )

            del start_event, end_event

        return self.timings[::]

    def _print(self, desc="void", timings=None):
        if timings is None:
            timings = self.timings
        if not self.timings:
            return

        gpu_times = [t["gpu_time_ms"] for t in timings]
        total_times = [t["total_time_ms"] for t in timings]
        avg_gpu = sum(gpu_times) / len(gpu_times)
        avg_total = sum(total_times) / len(total_times)
        min_gpu = min(gpu_times)
        max_gpu = max(gpu_times)

        print(f"[{desc}] Profile (warmup {self.warmup}, run {self.run}):")
        print(f"\tAvg GPU      : {avg_gpu:.3f}ms")
        print(f"\tAvg Total    : {avg_total:.3f}ms")
        print(f"\tFastest GPU  : {min_gpu:.3f}ms")
        print(f"\tSlowest GPU  : {max_gpu:.3f}ms")
        print(
            f"\tGPU Variation: ±{(max_gpu - min_gpu) / 2:.3f}ms "
            f"(±{(((max_gpu - min_gpu) / (avg_gpu * 2)) * 100) if avg_gpu > 0 else 0:.1f}%)"
        )
        print(f"\tGPU Utility  : {(avg_gpu / avg_total * 100) if avg_total > 0 else 0:.1f}%")


def get_dis_loss_data(train_log: str):
    with open(train_log, "r") as f:
        f_content = f.readlines()

    loss_info = []
    for line in f_content:
        pattern = r".*Epoch: \[(\d+)\]\[(\d+)/782\].*Sup_Loss (\d+\.\d+) \((\d+\.\d+)\).*"
        match = re.match(pattern, line)
        if not match:
            continue
        ep, ep_it, sup_val, sup_avg = match.groups()
        if float(sup_avg) == 0:
            continue
        loss_info.append({"iter": int(ep) * 782 + int(ep_it), "sup_rt": float(sup_val), "sup_avg": float(sup_avg)})

    return loss_info


def get_search_bin_cmp_viz_data(bin_idx: list[int]):
    def search_bin_cmp(subnet_file: str):
        with open(subnet_file, "r") as f:
            f_content = f.readlines()

        pattern = r"Subnet:\((\(.*\)), '<(.*)>'\).*FLOPs:.*G\((.*?)%\).*Acc:(.*)$"
        pattern_wd = r"\d+/\d+"

        subnet_info = []
        for line in f_content:
            dp, wd, flops, acc = re.match(pattern, line).groups()
            subnet_info.append(
                {
                    "depth": eval(dp, globals(), locals()),
                    "width": tuple(tuple(map(int, _w.split("/"))) for _w in re.findall(pattern_wd, wd)),
                    "flops": float(flops),
                    "acc": float(acc),
                }
            )

        ours_num, others_num = len(subnet_info) - 1000, 1000
        ours_avg_acc = sum(sub["acc"] for sub in subnet_info[:ours_num]) / ours_num
        ours_avg_flops = sum(sub["flops"] for sub in subnet_info[:ours_num]) / ours_num
        better_frac = sum(sub["acc"] < ours_avg_acc for sub in subnet_info[ours_num:]) / others_num
        return ours_avg_acc, ours_avg_flops, better_frac

    bin_results: list[dict[str, float]] = []
    for idx in bin_idx:
        s_file = f"./.output/r50_c100_st_ip_viz_net_cmp_bin_{idx}/test_all.txt"
        avg_acc, avg_flops, better_fraction = search_bin_cmp(s_file)
        bin_results.append({"avg_acc": avg_acc, "avg_flops": avg_flops, "better_frac": better_fraction})

    return bin_results


def resolve_subnet_file(subnet_file: str, max_dp: tuple[int, ...]):
    import pickle

    with open(subnet_file, "r") as f:
        f_content = f.readlines()

    pattern = r"iter: (\d+), subnet: \((\(.*\)), '<(.*)>'\)"
    pattern_wd = r"\d+/\d+"
    subnet_info = list()
    cache = list()
    max_subnet = None
    normed_subnets = []
    for line in f_content:
        match = re.match(pattern, line)
        it, dp, wd = match.groups()
        it = int(it)
        dp = eval(dp, globals(), locals())
        wd = tuple(tuple(map(int, _w.split("/"))) for _w in re.findall(pattern_wd, wd))
        net = (dp, wd)
        if net in cache:
            continue
        cache.append(net)
        if max_subnet is None:
            max_subnet = np.array(max_dp + tuple(map(operator.itemgetter(1), wd)))
        normed_subnets.append(np.array(dp + tuple(map(operator.itemgetter(0), wd))) / max_subnet)
        subnet_info.append({"iter": it, "depth": dp, "width": wd})
    normed_subnets = np.stack(normed_subnets, axis=0)
    subnet_info = {"subnets": subnet_info, "normed_subnets": normed_subnets}

    with open(subnet_file + ".pkl", "wb") as f:
        # noinspection PyTypeChecker
        pickle.dump(subnet_info, f)

    return subnet_info


def get_bin_pool(subnet_file: str):
    import pickle

    with open(subnet_file, "r") as f:
        f_content = f.readlines()

    pattern = r"iter: (\d+), subnet: \((\(.*\)), '<(.*)>'\)"
    pattern_wd = r"\d+/\d+"
    depth_wise_subnet_info = defaultdict(list)
    for line in f_content:
        match = re.match(pattern, line)
        it, dp, wd = match.groups()
        it = int(it)
        dp = eval(dp, globals(), locals())
        wd = tuple(tuple(map(int, _w.split("/"))) for _w in re.findall(pattern_wd, wd))
        depth_wise_subnet_info[dp].append({"iter": it, "depth": dp, "width": wd})

    bin_subnets = dict()
    search_bins = [78200, 117300, 136850, 156400, 179860, 203320, 226780, 250000]
    for bin_iter in search_bins:
        bin_subnets[bin_iter] = [
            dp_sub
            for dp_list in depth_wise_subnet_info.values()
            for dp_sub, dp_sub_next in itertools.pairwise(dp_list)
            if dp_sub["iter"] <= bin_iter <= dp_sub_next["iter"]
        ]

    new_bin_subnets = dict()
    for bin_iter, bin_subnet in bin_subnets.items():
        depth_cache = []
        new_bin_subnet = []
        for sub in bin_subnet:
            if sub["depth"] in depth_cache:
                continue
            new_bin_subnet.append(
                f"iter: {sub['iter']}, "
                f"subnet: ({sub['depth']}, "
                f"'<{' '.join(f'{wd[0]}/{wd[1]}' for wd in sub['width'])}>')"
            )
            depth_cache.append(sub["depth"])
        new_bin_subnets[bin_iter] = new_bin_subnet

    with open(os.path.join(os.path.dirname(subnet_file), "subnet_bin_pools.pkl"), "wb") as f:
        # noinspection PyTypeChecker
        pickle.dump(new_bin_subnets, f)

    return new_bin_subnets


def occupy_gpu_memory(device: int):
    free_m = torch.cuda.mem_get_info(device)[0] / 1024 / 1024
    if free_m >= 1024:
        cfg.rt_logger.info("Occupying GPU memory...")
        tmp_tensor_list = []
        while 1:
            try:
                tmp_tensor_list.append(torch.empty(1024, 1024, device=torch.device(cfg.device)))
                free_m = torch.cuda.mem_get_info(device)[0] / 1024 / 1024
                if free_m < 1024:
                    break
            except (torch.cuda.OutOfMemoryError, RuntimeError):
                break
        del tmp_tensor_list


def get_optimizer_and_scheduler(**kwargs):
    model = cfg.rt_model
    train_loader = cfg.rt_train_loader

    if cfg.optimizer == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=cfg.lr,
            momentum=cfg.momentum,
            nesterov=cfg.nesterov,
            weight_decay=cfg.weight_decay,
        )
    elif cfg.optimizer == "adamw":
        if "mamba" in cfg.model:

            def check_keywords_in_name(name, keywords=()):
                isin = False
                for keyword in keywords:
                    if keyword in name:
                        isin = True
                return isin

            def set_weight_decay(model, skip_list=(), skip_keywords=()):
                has_decay = []
                no_decay = []
                no_decay_names = []

                for name, param in model.named_parameters():
                    if not param.requires_grad:
                        continue
                    if (
                        len(param.shape) == 1
                        or name.endswith(".bias")
                        or (name in skip_list)
                        or check_keywords_in_name(name, skip_keywords)
                    ):
                        no_decay.append(param)
                        no_decay_names.append(name)
                    else:
                        has_decay.append(param)
                return [{"params": has_decay}, {"params": no_decay, "weight_decay": 0.0}], no_decay_names

            parameters, no_decay_names = set_weight_decay(model, {"pos_embed"}, {})
            optimizer = torch.optim.AdamW(parameters, lr=cfg.lr, weight_decay=cfg.weight_decay)
        else:
            optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        raise NotImplementedError

    dataset_length = len(train_loader)
    if cfg.lr_scheduler == "multistep":
        lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=[lr_step * dataset_length for lr_step in cfg.lr_steps],
            gamma=cfg.lr_gamma,
        )
    elif cfg.lr_scheduler == "cosine":
        t_max = cfg.t_max if cfg.t_max is not None else dataset_length * cfg.epochs
        lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max)
    elif cfg.lr_scheduler == "warmup_cosine":
        num_steps = int(cfg.epochs * len(train_loader))
        warmup_steps = int(cfg.warm_up_cosine_epoch * len(train_loader))
        if "mamba" in cfg.model:
            from timm.scheduler import CosineLRScheduler

            lr_scheduler = CosineLRScheduler(
                optimizer,
                t_initial=(num_steps - warmup_steps),
                t_mul=1.0,
                lr_min=1.25e-6,
                warmup_lr_init=1.25e-7,
                warmup_t=warmup_steps,
                cycle_limit=1,
                t_in_epochs=False,
                warmup_prefix=True,
            )
        else:
            lr_scheduler = CosineAnnealingWarmupRestarts(
                optimizer,
                first_cycle_steps=num_steps,
                cycle_mult=1.0,
                max_lr=cfg.lr,
                min_lr=1e-6,
                warmup_steps=warmup_steps,
            )
    else:
        raise NotImplementedError

    return optimizer, lr_scheduler


def label_smooth(target, n_classes: int, label_smoothing=0.1) -> torch.Tensor:
    # convert to one-hot
    batch_size = target.size(0)
    target = torch.unsqueeze(target, 1)
    soft_target = torch.zeros((batch_size, n_classes), device=target.device)
    soft_target.scatter_(1, target, 1)
    # label smoothing
    soft_target = soft_target * (1 - label_smoothing) + label_smoothing / n_classes
    # noinspection PyTypeChecker
    return soft_target


def cross_entropy_loss_with_soft_target(pred, soft_target):
    if len(pred) == 0:
        return 0.0
    logsoftmax = nn.LogSoftmax(dim=1)
    return torch.mean(torch.sum(-soft_target * logsoftmax(pred), 1))


def cross_entropy_with_label_smoothing(pred, target, label_smoothing=0.1):
    soft_target = label_smooth(target, pred.size(1), label_smoothing)
    return cross_entropy_loss_with_soft_target(pred, soft_target)


def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1.0 - lam)
    cut_w = int(W * cut_rat)
    cut_h = int(H * cut_rat)

    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2


def mixup_data(x, y, alpha=1):
    """Returns mixed inputs, pairs of targets, and lambda"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]

    index = torch.randperm(batch_size).cuda()

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def cutmix_data(x, y, beta=1):
    """Returns mixed inputs, pairs of targets, and lambda"""
    if beta > 0:
        lam = np.random.beta(beta, beta)
    else:
        lam = 1

    batch_size = x.size()[0]

    index = torch.randperm(batch_size).cuda()

    y_a, y_b = y, y[index]

    bbx1, bby1, bbx2, bby2 = rand_bbox(x.size(), lam)
    x_sliced = x[index, :, bbx1:bbx2, bby1:bby2]
    # adjust lambda to exactly match pixel ratio
    lam = 1 - ((bbx2 - bbx1) * (bby2 - bby1) / (x.size()[-1] * x.size()[-2]))

    return [bbx1, bby1, bbx2, bby2], y_a, y_b, lam, x_sliced


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


# TODO: Check randomness in different machines
def remove_randomness(**kwargs):
    torch.use_deterministic_algorithms(True, warn_only=True)
    cudnn.deterministic = True
    cudnn.benchmark = False
    cudnn.enabled = True
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

    seed = cfg.seed

    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    data_seed_gen = torch.Generator()
    data_seed_gen.manual_seed(seed)

    return data_seed_gen


def setup_logger(**kwargs):
    logger = logging.getLogger(cfg.exp_name)
    logger.setLevel(logging.INFO)

    log_format = "%(asctime)s | %(message)s"
    formatter = logging.Formatter(log_format, datefmt="%m/%d %I:%M:%S %p")

    dist.barrier()
    file_handler = logging.FileHandler(os.path.join(cfg.log_dir, "train.log"), mode="w")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)

    # Only local_rank 0 can log
    logger._log = local_rank_zero_only(logger._log)

    # Set tensorboard logger, after clearing all the previous logs
    tb_log_dir = os.path.join(cfg.log_dir, "tb_logs")
    if cfg.local_rank == 0:
        os.system("rm -rf {}".format(tb_log_dir))
    dist.barrier()
    os.makedirs(tb_log_dir, exist_ok=True)
    for _n, _v in SummaryWriter.__dict__.items():
        if _n.startswith("add_") or _n == "_get_file_writer":
            setattr(SummaryWriter, _n, local_rank_zero_only(_v))
    tb_logger = SummaryWriter(log_dir=tb_log_dir)

    # Disable `tqdm` display on all ranks except for local_rank 0
    tqdm.display = local_rank_zero_only(tqdm.display)

    return logger, tb_logger


@local_rank_zero_only
def set_dir_and_save_config(**kwargs):
    # Create log directory
    if not os.path.exists(cfg.log_dir):
        os.makedirs(cfg.log_dir, exist_ok=True)
    abs_log_dir = os.path.abspath(cfg.log_dir)

    # Dump a generated complete config file to log_dir
    cfg_save_path = os.path.join(abs_log_dir, "complete_args.yaml")
    with open(cfg_save_path, "w") as f:
        pyrallis.dump(cfg.original_cfg, f)

    if cfg.save_scripts:
        # Copy all files and folders under `cfg.pj_root` to `cfg.log_dir/scripts`,
        # while excluding any log directory and any "*.out"/"*.pyc" file.
        # For overwriting the log directory, we need to check if current root is already under the log directory.
        # If so, we don't need to copy the codes again.
        script_dest = os.path.join(abs_log_dir, "scripts")
        if not cfg.pj_root == script_dest:
            # Using bash command `rync` to recursively copy files
            os.system(f"rm -rf {script_dest}")
            os.system(
                f'rsync -a --exclude="*.out" --exclude="*.log" --exclude="__pycache__" --exclude=".output" '
                f'--exclude=".ipynb_checkpoints" --exclude="{os.path.basename(abs_log_dir)}" --exclude="core*" '
                f"{cfg.pj_root}/ {script_dest}"
            )

        # Set up rerun command line arguments in addition with torchrun arguments
        rerun_script_path = os.path.join(script_dest, os.path.relpath(__file__, cfg.pj_root))
        rerun_exp_name = cfg.exp_name + r"_rerun_$curr_num"

        torchrun_args = '"{}"'.format(cfg.torchrun_args.replace(" ", '" "'))
        rerun_cmd = rf'torchrun {torchrun_args} "{rerun_script_path}" \
            --config_path="{cfg_save_path}" \
            --log_base_dir="{abs_log_dir}" \
            --exp_name="{rerun_exp_name}"'

        # Generate the `rerun.sh` script that utilizes the `*.py` and `*.yaml` files in `cfg.log_dir`.
        # The output dir of the rerun script is named after the current experiment name with a suffix of `_rerun_{idx}`.
        # The `idx` is the largest number of the existing rerun dirs plus 1.
        # What is more, it is possible to pass additional arguments to the rerun script.
        # Note:
        #   If you want to overwrite the log directory during rerun, you need to pass the
        #   `--log_base_dir=ORIGINAL_ONE --exp_name=ORIGINAL_ONE` to the rerun script manually.
        # TODO: Add support for revising torchrun args when using rerun
        rerun_log_file = os.path.join(abs_log_dir, r'rerun_$curr_num""_log.out')
        with open(os.path.join(abs_log_dir, "rerun.sh"), "w") as f:
            f.write(
                # fmt: off
                r"#! /bin/bash"
                "\n"
                "\n"
                r"max_num=0"
                "\n"
                f"for dir in {abs_log_dir}/*/; do"
                "\n"
                r"    if [[ $dir =~ .*_rerun_[0-9]+/$ ]]; then"
                "\n"
                r"        num=${dir##*_rerun_}"
                "\n"
                r"        num=${num%/}"
                "\n"
                r'          if [ "$num" -gt $max_num ]; then'
                "\n"
                r"              max_num=$num"
                "\n"
                r"          fi"
                "\n"
                r"    fi"
                "\n"
                r"done"
                "\n"
                "\n"
                r"curr_num=$((max_num + 1))"
                "\n"
                "\n"
                r'echo "OMP_NUM_THREADS for this rerun is ${OMP_NUM_THREADS:-1}"'
                "\n"
                "\n"
                # fmt: on
            )
            f.write(
                f'PYTHONUNBUFFERED=1 TORCHRUN_ARGS="{cfg.torchrun_args}" '
                f'nohup {rerun_cmd} "$@" > "{rerun_log_file}" 2>&1 &'
            )
        os.system(f"chmod +x {os.path.join(abs_log_dir, 'rerun.sh')}")

    # Prepare for printing the arguments
    cmd = reduce(lambda x, y: x + " " + y, sys.argv)

    return "Current command line arguments: " + cmd


@local_rank_zero_only
def save_checkpoint(**kwargs):
    """Saves checkpoint to disk"""
    tag: str = kwargs["tag"]
    state: dict = kwargs["state"]
    is_best = kwargs["is_best"]
    filename = kwargs.get("ckpt_name", "checkpoint")
    best_filename = kwargs.get("best_ckpt_name", "model_best")
    resume_state: dict = kwargs["resume_state"]

    if not os.path.exists(cfg.log_dir):
        os.makedirs(cfg.log_dir, exist_ok=True)

    # The counting of the saved epochs
    if cfg.save_epochs is not None:
        save_epochs = cfg.save_epochs
        assert isinstance(save_epochs, list), "`save_epochs` must be a list!"

        cur_epoch = state["epoch"]
        if cur_epoch in save_epochs:
            filename = f"{filename}_{cur_epoch}"

    state = cfg.rt_model.module.pre_save_checkpoint(state)
    state["tag"] = tag

    if is_best:
        best_filename = f"{best_filename}_{tag.lower()}" if tag else best_filename
        torch.save(state, os.path.join(cfg.log_dir, f"{best_filename}.pth.tar"))

    if tag == "":
        state = state | resume_state
        torch.save(state, os.path.join(cfg.log_dir, f"{filename}.pth.tar"))


def load_checkpoint(**kwargs):
    if (pretrained := cfg.pretrained) is not None or cfg.auto_resume:
        model = cfg.rt_model

        # TODO: Maybe it is the solution for `EOFError` when loading the checkpoint in distributed training.
        dist.barrier()

        if cfg.auto_resume and os.path.exists((latest_ckpt := os.path.join(cfg.log_dir, "checkpoint.pth.tar"))):
            pretrained = latest_ckpt
        elif pretrained is None:
            return

        checkpoint = torch.load(pretrained, map_location=f"cuda:{cfg.device}")
        # TODO: For the case `[train,test_all_subnets]`, the flag should be `True` during `test_all_subnets`.
        if not cfg.msk_config.disable_post_load:
            checkpoint = model.module.post_load_checkpoint(checkpoint)

        if not cfg.msk_config.load_mask_only:
            try:
                incompatible_keys = model.load_state_dict(checkpoint["state_dict"], strict=False)
            except Exception:
                raise ValueError("Something went wrong during loading the pretrained model {}.".format(pretrained))

            missing_keys, unexpected_keys = (
                incompatible_keys.missing_keys,
                incompatible_keys.unexpected_keys,
            )

            warning_msgs = []
            if len(unexpected_keys) > 0:
                warning_msgs.insert(
                    0,
                    "Unexpected key(s) in state_dict: {}. ".format(
                        ", ".join('"{}"'.format(k) for k in unexpected_keys)
                    ),
                )
            if len(missing_keys) > 0:
                warning_msgs.insert(
                    0,
                    "Missing key(s) in state_dict: {}. ".format(", ".join('"{}"'.format(k) for k in missing_keys)),
                )
            if len(warning_msgs) > 0:
                warnings.warn(
                    "Incompatible keys found in loading state_dict for {}:\n\t{}\n"
                    "Please checkout both the model and the checkpoint before further utilization.".format(
                        model.__class__.__name__, "\n\t".join(warning_msgs)
                    ),
                    category=UserWarning,
                    stacklevel=2,
                )

        cfg.rt_logger.info("Loaded pretrained model from {} as an initial state.".format(pretrained))

        # Resume training
        if cfg.resume:
            assert "seed" in checkpoint, "The checkpoint is not a checkpoint for resuming training!"

            seed_list: list = checkpoint["seed"]
            assert cfg.local_world_size == len(
                seed_list
            ), "The checkpoint is not trained with the same local world size!"

            cur_seed_list = all_gather_one_object(cfg.seed, cfg.is_ddp, cfg.local_pg)
            same_seeded = set(seed_list) == set(cur_seed_list)

            if not same_seeded:
                warnings.warn(
                    "The checkpoint is not trained with the same seed as the current one. "
                    f"The current seed is {cur_seed_list}, while the checkpoint seed is {seed_list}. "
                    "Note that, the current seed will be overwritten by the checkpoint seed, which may be unexpected.",
                    category=UserWarning,
                    stacklevel=2,
                )

                # If not same seeded, just sequentially load the states
                cur_index = cfg.local_rank
                cur_seed = seed_list[cur_index]
            else:
                cur_index = seed_list.index(cfg.seed)
                cur_seed = cfg.seed

            # Reseed the random generators
            torch.manual_seed(cur_seed)
            np.random.seed(cur_seed)
            random.seed(cur_seed)
            cfg.rt_train_loader.generator.manual_seed(cur_seed)

            # Load various states
            # TakeNote: The loading of the optimizer and scheduler may overwrite something related to `epochs`,
            #  causing the variation of `epochs` being invalid. If this happens,
            #  avoid loading pretrained models and train from the 0-th epoch.
            cfg.rt_optimizer.load_state_dict(checkpoint["optimizer"])
            cfg.rt_lr_scheduler.load_state_dict(checkpoint["scheduler"])

            torch.set_rng_state(checkpoint["torch_rng_state"][cur_index].cpu())
            torch.cuda.set_rng_state(checkpoint["torch_cuda_rng_state"][cur_index].cpu(), cfg.device)
            cfg.rt_train_loader.generator.set_state(checkpoint["torch_data_rng_state"][cur_index].cpu())
            np.random.set_state(checkpoint["numpy_rng_state"][cur_index])
            random.setstate(checkpoint["python_rng_state"][cur_index])

            cur_tag = checkpoint.get("tag", "")
            cur_epoch = checkpoint["epoch"]
            cur_best_prec1 = checkpoint["best_prec1"]
            cur_best_prec5 = checkpoint["best_prec5"]

            cfg.rt_logger.info(
                "Resumed training from epoch {}. Current best top-1/top-5 accuracy is {}/{}.".format(
                    cur_epoch, cur_best_prec1, cur_best_prec5
                )
            )

            return cur_epoch, cur_best_prec1, cur_best_prec5, cur_tag


def accuracy(**kwargs):
    """Computes the precision@k for the specified values of k"""
    output = kwargs["output"]
    target = kwargs["target"]
    topk = kwargs["topk"]

    maxk = max(topk)
    batch_size = target.size(0)

    _, pred = output.topk(maxk, 1, True, True)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))

    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res


def parse_from_task(**kwargs):
    assert isinstance(cfg.task, str), "task must be a string!"

    def is_delimiter(input_c: str):
        return not (input_c.isalnum() or input_c == "_")

    result = {}

    # Initial cnt and record_item
    record_cnt = 0
    record_task = ""
    record_arg = ""

    # Using state machine to parse task by tsj
    # 0: record task name 1: don't record 2: record task args
    record_state = 1
    for c in cfg.task:
        if record_state == 0:
            if c == "(":
                record_state = 2
                record_cnt += 1
                result[record_task] = ""
            elif is_delimiter(c):
                record_state = 1
                result[record_task] = ""
            else:
                record_task += c

        elif record_state == 1:
            if c == "(":
                record_state = 2
                record_cnt += 1
            elif not is_delimiter(c):
                record_state = 0
                record_cnt = 0
                record_task = c
                record_arg = ""

        elif record_state == 2:
            if c == ")":
                record_cnt -= 1
                if record_cnt == 0:
                    result[record_task] = record_arg
                    record_state = 1
                else:
                    record_arg += c
            else:
                if c == "(":
                    record_cnt += 1
                record_arg += c

        else:
            raise NotImplementedError

    # Handle the case of a single string
    if record_task:
        result[record_task] = record_arg

    task_kwargs = {_t: eval(f"dict({_t_args})") for _t, _t_args in result.items()}

    return task_kwargs


def legacy_st(**kwargs):
    with Config.suppress_warn():
        cfg.rt_mode = "train"

    # Fetch various objects used for training
    total_train_time: list = kwargs["total_train_time"]
    epoch = kwargs["epoch"]
    model = cfg.rt_model
    train_loader = cfg.rt_train_loader
    optimizer = cfg.rt_optimizer
    criterion = cfg.rt_criterion
    lr_scheduler = cfg.rt_lr_scheduler
    logger = cfg.rt_logger

    # Set up meters
    batch_time = AverageMeter()
    data_time = AverageMeter()
    losses = AverageMeter()
    sup_losses = AverageMeter()
    tar_losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()
    memory_reserved = AverageMeter()

    # An extra log string that can be altered by various hooks and finally displayed by the logger.
    with Config.suppress_warn():
        cfg.rt_tmp_var.extra_log = ""

    # Switch to train mode
    model.train()

    if cfg.is_ddp:
        # Set epoch for DistributedSampler.
        getattr(train_loader.batch_sampler, "sampler").set_epoch(epoch)

    # Training epoch loop
    end = time.time()
    is_transformer = (
        "vit" in cfg.model
        or "swin" in cfg.model
        or "pit" in cfg.model
        or "t2t" in cfg.model
        or "cait" in cfg.model
        or "bnit" in cfg.model
    )
    for i, (images, target, _) in enumerate(train_loader):
        if cfg.rt_iter == cfg.debug_fast_test[0]:
            with Config.suppress_warn():
                cfg.rt_iter = 0
            break

        # Pre batch hooks
        for hook in cfg.pre_batch_hooks:
            hook(globals(), locals())

        train_time = time.time()
        data_time.update(time.time() - end)
        images = images.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        optimizer.zero_grad()

        # For cut-mix-up
        if cfg.cutmixup:
            r = np.random.rand(1)
            if r < 0.5:
                switching_prob = np.random.rand(1)
                # Cut-mix
                if switching_prob < 0.5:
                    slicing_idx, y_a, y_b, lam, sliced = cutmix_data(images, target, 1)
                    images[
                        :,
                        :,
                        slicing_idx[0] : slicing_idx[2],
                        slicing_idx[1] : slicing_idx[3],
                    ] = sliced
                # Mix-up
                else:
                    images, y_a, y_b, lam = mixup_data(images, target, 1)

        # Teacher forward
        resolution = (
            broadcast_one_object(cfg.resos[random.randint(0, len(cfg.resos) - 1)], 0, cfg.is_ddp)
            if not is_transformer
            else cfg.img_size
        )
        input_teacher = F.interpolate(images, (resolution, resolution), mode="bilinear", align_corners=True)

        # Pre teacher hooks
        for hook in cfg.pre_teacher_hooks:
            hook(globals(), locals())

        if not cfg.msk_config.disable_mainnet or epoch < cfg.st_warmup_epochs:
            max_output = model(input_teacher)

            # noinspection PyUnboundLocalVariable
            if not cfg.cutmixup or r >= 0.5:
                main_loss = cfg.st_main_coef * criterion(max_output, target)
            else:
                # noinspection PyUnboundLocalVariable
                main_loss = cfg.st_main_coef * mixup_criterion(criterion, max_output, y_a, y_b, lam)

            # TODO: Refactor for `ip_grad_div`
            if (
                epoch >= cfg.st_warmup_epochs
                and cfg.msk_config.iterative_pruning
                and cfg.msk_config.ip_grad_div
                and not model.module._flops_satisfied
            ):
                resolution = (
                    broadcast_one_object(cfg.resos[random.randint(0, len(cfg.resos) - 1)], 0, cfg.is_ddp)
                    if not is_transformer
                    else cfg.img_size
                )
                input_student = F.interpolate(
                    images,
                    (resolution, resolution),
                    mode="bilinear",
                    align_corners=True,
                )

                # Base subnet forward
                model.module.set_running_subnet(-1)
                out = model(input_student)

                # Handling `st_auto_t`
                if not cfg.st_auto_t:
                    # noinspection PyUnboundLocalVariable
                    sup_loss = cfg.st_sup_coef * torch.nn.KLDivLoss(reduction="batchmean")(
                        F.log_softmax(out, dim=1), F.softmax(max_output.detach(), dim=1)
                    )
                else:
                    normalized_shape = (out.size()[1],)
                    max_output_auto_t = F.layer_norm(max_output.detach(), normalized_shape, None, None, 1e-7)
                    out_auto_t = F.layer_norm(out, normalized_shape, None, None, 1e-7)
                    sup_loss = cfg.st_sup_coef * torch.nn.KLDivLoss(reduction="batchmean")(
                        F.log_softmax(out_auto_t, dim=1),
                        F.softmax(max_output_auto_t, dim=1),
                    )

                # Calculate the real KL differences.
                #
                # with torch.no_grad():
                #     all_sub_losses = []
                #     base_backup = model.module._base_subnet.copy()
                #     for target in range(len(model.module._base_subnet)):
                #         other_sup_losses = []
                #         model.module._base_subnet = base_backup.copy()
                #         while 1:
                #             if model.module._base_subnet[target] == 0:
                #                 break
                #
                #             model.module.set_running_subnet(target)
                #             model.module._base_subnet[target] -= 1
                #             out_2 = model(input_student)
                #
                #             # Handling `st_auto_t`
                #             if not cfg.st_auto_t:
                #                 # noinspection PyUnboundLocalVariable
                #                 sup_loss_2 = cfg.st_sup_coef * torch.nn.KLDivLoss(reduction="batchmean")(
                #                     F.log_softmax(out_2, dim=1), F.softmax(max_output.detach(), dim=1)
                #                 )
                #             else:
                #                 normalized_shape = (out_2.size()[1],)
                #                 max_output_auto_t =
                #                 F.layer_norm(max_output.detach(), normalized_shape, None, None, 1e-7)
                #                 out_auto_t = F.layer_norm(out_2, normalized_shape, None, None, 1e-7)
                #                 sup_loss_2 = cfg.st_sup_coef * torch.nn.KLDivLoss(reduction="batchmean")(
                #                     F.log_softmax(out_auto_t, dim=1), F.softmax(max_output_auto_t, dim=1)
                #                 )
                #
                #             other_sup_losses.append(sup_loss_2 - sup_loss)
                #
                #         all_sub_losses.append(other_sup_losses)

                # Backward before main network to ensure solitary gradient
                sup_loss.backward()
                model.module._subnet_sampler.accu_grad_metrics()

            main_loss.backward()

            losses.update(main_loss.data.item(), images.size(0))

            prec1, prec5 = accuracy(output=max_output.detach().data, target=target, topk=(1, 5))
            top1.update(prec1.item(), images.size(0))
            top5.update(prec5.item(), images.size(0))

        # Post teacher hooks
        for hook in cfg.post_teacher_hooks:
            hook(globals(), locals())

        if epoch >= cfg.st_warmup_epochs:
            if (
                cfg.msk_config.iterative_pruning
                and cfg.msk_config.ip_dw
                and cfg.msk_config.ip_dw_indie_ch
                and cfg.msk_config.ip_mcts
            ):
                model.module._subnet_sampler.set_outer_vars(max_output.detach(), input_teacher)

            # The pool forward for `ip_pool`
            if (
                cfg.msk_config.ip_pool
                and not model.module._flops_satisfied
                and (pool := model.module._subnet_sampler.pool)
            ):
                resolution = (
                    broadcast_one_object(cfg.resos[random.randint(0, len(cfg.resos) - 1)], 0, cfg.is_ddp)
                    if not is_transformer
                    else cfg.img_size
                )
                input_student = F.interpolate(
                    images,
                    (resolution, resolution),
                    mode="bilinear",
                    align_corners=True,
                )

                chosen_subnet_idx = broadcast_one_object(np.random.randint(0, len(pool)), 0, cfg.is_ddp)
                model.module.set_running_subnet(pool[chosen_subnet_idx])
                out = model(input_student)

                if not cfg.st_auto_t:
                    # noinspection PyUnboundLocalVariable
                    sup_loss = cfg.st_sup_coef * torch.nn.KLDivLoss(reduction="batchmean")(
                        F.log_softmax(out, dim=1), F.softmax(max_output.detach(), dim=1)
                    )
                else:
                    normalized_shape = (out.size()[1],)
                    max_output_auto_t = F.layer_norm(max_output.detach(), normalized_shape, None, None, 1e-7)
                    out_auto_t = F.layer_norm(out, normalized_shape, None, None, 1e-7)
                    sup_loss = cfg.st_sup_coef * torch.nn.KLDivLoss(reduction="batchmean")(
                        F.log_softmax(out_auto_t, dim=1),
                        F.softmax(max_output_auto_t, dim=1),
                    )

                pool_metrics: list[AverageMeter] = model.module._subnet_sampler.metric_manager["pool"]
                cur_pm = pool_metrics[chosen_subnet_idx]
                cur_pm.update(sup_loss.data.item())
                cfg.rt_tmp_var.extra_log += f"Pool_Loss[{chosen_subnet_idx}] {cur_pm.val:.4f} ({cur_pm.avg:.4f})\t"

                sup_loss.backward()

            # Subnet forward, using (maybe) different resolution w.r.t. the teacher
            # TODO: is it suitable for iterative pruning to use a different resolution for the student?
            resolution = (
                broadcast_one_object(cfg.resos[random.randint(0, len(cfg.resos) - 1)], 0, cfg.is_ddp)
                if not is_transformer
                else cfg.img_size
            )
            input_student = F.interpolate(images, (resolution, resolution), mode="bilinear", align_corners=True)

            # Sample subnets
            if cfg.msk_config.ip_pool and model.module._flops_satisfied and (pool := model.module._subnet_sampler.pool):
                chosen_subnet = broadcast_one_object(np.random.randint(0, len(pool)), 0, cfg.is_ddp)
                model.module.set_running_subnet(pool[chosen_subnet])
                cfg.rt_tmp_var.extra_log += f"Pool_Idx {chosen_subnet}\t"
            elif os.environ.get("ISTP_VIZ_NET_CMP"):
                global _istp_viz_net_cmp_pool

                if not _istp_viz_net_cmp_pool:

                    @torch.no_grad()
                    def _istp_viz_net_cmp_gen_pool():
                        _rt_pool = []

                        if _istp_viz_net_cmp_additional_pool_path is not None:
                            if _istp_viz_net_cmp_bin_number:
                                with open(_istp_viz_net_cmp_additional_pool_path, "rb") as _f:
                                    _f_content = list(pickle.load(_f).values())[int(_istp_viz_net_cmp_bin_number) - 1]
                                _pattern = r"iter: (\d+), subnet: \((\(.*\)), '<(.*)>'\)"
                            else:
                                with open(_istp_viz_net_cmp_additional_pool_path, "r") as _f:
                                    _f_content = _f.readlines()
                                _pattern = r"Subnet:\((\(.*\)), '<(.*)>'\).*FLOPs:.*"

                            _pattern_wd = r"\d+/\d+"
                            for _line in _f_content:
                                try:
                                    _match = re.match(_pattern, _line)
                                    _, _dp, _wd = _match.groups()
                                    _dp = eval(_dp, globals(), locals())
                                    _wd = tuple(int(_w.split("/")[0]) for _w in re.findall(_pattern_wd, _wd))
                                    _subnet = (_dp, _wd)
                                    if _subnet not in _rt_pool:
                                        _rt_pool.append(_subnet)
                                except:
                                    continue

                        _is_transformer = (
                            "vit" in cfg.model
                            or "swin" in cfg.model
                            or "pit" in cfg.model
                            or "t2t" in cfg.model
                            or "cait" in cfg.model
                            or "bnit" in cfg.model
                        )
                        _img_size = cfg.img_size if _is_transformer else 224
                        _rand_in = torch.randn(1, 3, _img_size, _img_size, device=input_student.device)

                        if _istp_viz_net_cmp_bin_number:
                            _min_target, _max_target = 1, 0
                            for _subnet in _rt_pool:
                                model.module.set_running_subnet((_subnet[0], torch.tensor(_subnet[1])))
                                cfg.rt_model(_rand_in)
                                _cur_flops_ratio = (
                                    model.module._all_soft_flops.item()
                                    / model.module._subnet_sampler.all_flops[(_img_size, _img_size)]
                                )
                                model.module._reset_accumulator()
                                if _cur_flops_ratio < _min_target:
                                    _min_target = _cur_flops_ratio
                                if _cur_flops_ratio > _max_target:
                                    _max_target = _cur_flops_ratio
                            if (_max_target - _min_target) < 0.02:
                                _max_target = min(1.0, _max_target + 0.01)
                                _min_target = max(0, _min_target - 0.01)
                        else:
                            _min_target, _max_target = _istp_viz_net_cmp_target_range

                        _init_rt_pool_size = len(_rt_pool)
                        while len(_rt_pool) < (_istp_viz_net_cmp_total_num + _init_rt_pool_size):
                            _min_depth = tuple(1 for _ in model.module.stage_list)
                            _min_width = tuple(1 for _ in model.module._dep_groups)
                            _max_depth = tuple(model.module.stage_list)
                            _max_width = tuple(int(gp.channel_nums[-1]) for gp in model.module._dep_groups)
                            _counter = 0
                            _subnet = None

                            while 1:
                                if _counter > _istp_viz_net_cmp_counter_limit:
                                    break

                                _counter += 1
                                _subnet = (
                                    tuple(np.random.randint(_md, _cd + 1) for _md, _cd in zip(_min_depth, _max_depth)),
                                    tuple(np.random.randint(_mw, _cw + 1) for _mw, _cw in zip(_min_width, _max_width)),
                                )

                                model.module.set_running_subnet((_subnet[0], torch.tensor(_subnet[1])))
                                cfg.rt_model(_rand_in)
                                _cur_flops_ratio = (
                                    model.module._all_soft_flops.item()
                                    / model.module._subnet_sampler.all_flops[(_img_size, _img_size)]
                                )
                                model.module._reset_accumulator()

                                if _min_target <= _cur_flops_ratio <= _max_target:
                                    break
                                elif _cur_flops_ratio > _max_target:
                                    _max_depth, _max_width = _subnet
                                else:
                                    _min_depth, _min_width = _subnet

                            if _counter <= _istp_viz_net_cmp_counter_limit and _subnet not in _rt_pool:
                                _rt_pool.append(_subnet)

                        _rt_pool = [(_dp, torch.tensor(_wd)) for _dp, _wd in _rt_pool]
                        return _rt_pool

                    if _istp_viz_net_cmp_pool_path is not None:
                        import pickle

                        if os.path.exists(_istp_viz_net_cmp_pool_path):
                            with open(_istp_viz_net_cmp_pool_path, "rb") as f:
                                _istp_viz_net_cmp_pool = pickle.load(f)
                        else:
                            _istp_viz_net_cmp_pool = _istp_viz_net_cmp_gen_pool()
                            with open(_istp_viz_net_cmp_pool_path, "wb") as f:
                                # noinspection PyTypeChecker
                                pickle.dump(_istp_viz_net_cmp_pool, f)
                    else:
                        _istp_viz_net_cmp_pool = _istp_viz_net_cmp_gen_pool()

                _istp_viz_net_chosen_idx = np.random.randint(0, len(_istp_viz_net_cmp_pool))
                chosen_subnet = _istp_viz_net_cmp_pool[_istp_viz_net_chosen_idx]
                chosen_subnet = broadcast_one_object(chosen_subnet, 0, cfg.is_ddp)
                model.module.set_running_subnet(chosen_subnet)

                cfg.rt_tmp_var.extra_log += f"Subnet_Idx {_istp_viz_net_chosen_idx}\t"
                cfg.rt_tmp_var.extra_log += f"Pool_Size {len(_istp_viz_net_cmp_pool)}\t"
            else:
                chosen_subnet = broadcast_one_object(model.module.sample_subnet(), 0, cfg.is_ddp)
                model.module.set_running_subnet(chosen_subnet)

            out = model(input_student)

            if cfg.msk_config.iterative_pruning:
                if cfg.msk_config.ip_dw:
                    if os.environ.get("ISTP_VIZ_NET_SEARCH"):
                        _istp_viz_net_search_width_to_print = (
                            "<"
                            + " ".join(
                                "{cur_num}/{max_num}".format(
                                    cur_num=(
                                        ch_nums := model.module._subnet_sampler._get_ch_nums(gp, i, chosen_subnet[0])
                                    )[base].item(),
                                    max_num=ch_nums[-1].item(),
                                )
                                for i, (base, gp) in enumerate(zip(model.module._base_subnet, model.module._dep_groups))
                            )
                            + ">"
                        )
                        chosen_subnet = (chosen_subnet[0], _istp_viz_net_search_width_to_print)
                    elif os.environ.get("ISTP_VIZ_NET_CMP"):
                        _istp_viz_net_cmp_width_to_print = (
                            "<"
                            + " ".join(
                                "{cur_num}/{max_num}".format(
                                    cur_num=base.item(),
                                    max_num=model.module._subnet_sampler._get_ch_nums(gp, i, chosen_subnet[0])[
                                        -1
                                    ].item(),
                                )
                                for i, (base, gp) in enumerate(zip(chosen_subnet[1], model.module._dep_groups))
                            )
                            + ">"
                        )
                        chosen_subnet = (chosen_subnet[0], _istp_viz_net_cmp_width_to_print)
                    else:
                        chosen_subnet = (chosen_subnet[0], str(model.module._cur_subnet))
                else:
                    chosen_subnet = model.module._cur_subnet

            if cfg.gt_auto_t:
                assert cfg.label_smoothing
                normalized_shape = (out.size()[1],)
                soft_gt = label_smooth(target, normalized_shape[0], cfg.label_smoothing)
                out_auto_t = F.layer_norm(out, normalized_shape, None, None, 1e-7)
                sup_loss = cfg.st_sup_coef * torch.nn.KLDivLoss(reduction="batchmean")(
                    F.log_softmax(out_auto_t, dim=1), soft_gt
                )
            elif not cfg.msk_config.disable_mainnet:
                # Handling `st_auto_t`
                if not cfg.st_auto_t:
                    # noinspection PyUnboundLocalVariable
                    sup_loss = cfg.st_sup_coef * torch.nn.KLDivLoss(reduction="batchmean")(
                        F.log_softmax(out, dim=1), F.softmax(max_output.detach(), dim=1)
                    )
                else:
                    normalized_shape = (out.size()[1],)
                    max_output_auto_t = F.layer_norm(max_output.detach(), normalized_shape, None, None, 1e-7)
                    out_auto_t = F.layer_norm(out, normalized_shape, None, None, 1e-7)
                    sup_loss = cfg.st_sup_coef * torch.nn.KLDivLoss(reduction="batchmean")(
                        F.log_softmax(out_auto_t, dim=1),
                        F.softmax(max_output_auto_t, dim=1),
                    )
            else:
                # noinspection PyUnboundLocalVariable
                if not cfg.cutmixup or r >= 0.5:
                    sup_loss = cfg.st_sup_coef * criterion(out, target)
                else:
                    # noinspection PyUnboundLocalVariable
                    sup_loss = cfg.st_sup_coef * mixup_criterion(criterion, out, y_a, y_b, lam)

                prec1, prec5 = accuracy(output=out.detach().data, target=target, topk=(1, 5))
                top1.update(prec1.item(), images.size(0))
                top5.update(prec5.item(), images.size(0))

            sup_losses.update(sup_loss.data.item(), images.size(0))

            # Record subnets
            prev_subnet_str = cfg.rt_tmp_var.prev_subnet_str if hasattr(cfg.rt_tmp_var, "prev_subnet_str") else ""
            cur_subnet_str = str(chosen_subnet)
            if prev_subnet_str != cur_subnet_str:
                with Config.suppress_warn():
                    cfg.rt_tmp_var.prev_subnet_str = cur_subnet_str
                with SmarterAppend(os.path.join(cfg.log_dir, "subnet.txt")) as myfile:
                    myfile.write("iter: {}, subnet: {!s}\n".format(epoch * len(train_loader) + i, chosen_subnet))

            if (
                cfg.msk_config.iterative_pruning
                and cfg.msk_config.ip_gt_search
                and (cfg.msk_config.ip_gt_all or not model.module._flops_satisfied)
            ):
                # TODO: add compatibility for `ip_reverse`.
                assert not cfg.msk_config.ip_reverse
                if not cfg.cutmixup or r >= 0.5:
                    sup_loss = cfg.st_main_coef * criterion(out, target)
                else:
                    sup_loss = cfg.st_main_coef * mixup_criterion(criterion, out, y_a, y_b, lam)

            # If subnet-target loss is required, accumulate and record it.
            # Otherwise, just record it (with the same coefficient as the main net).
            if cfg.st_tar_coef > 0:
                if not cfg.cutmixup or r >= 0.5:
                    tar_loss = cfg.st_tar_coef * criterion(out, target)
                else:
                    tar_loss = cfg.st_tar_coef * mixup_criterion(criterion, out, y_a, y_b, lam)
                sup_loss += tar_loss
            else:
                if not cfg.cutmixup or r >= 0.5:
                    tar_loss = cfg.st_main_coef * criterion(out.detach(), target)
                else:
                    tar_loss = cfg.st_main_coef * mixup_criterion(criterion, out.detach(), y_a, y_b, lam)

            tar_losses.update(tar_loss.data.item(), images.size(0))

            # Student pre-backward hooks
            for hook in cfg.student_pre_backward_hooks:
                hook(globals(), locals())

            if cfg.msk_config.decoupled_kl:
                sup_loss.backward(retain_graph=True)
            else:
                sup_loss.backward()

            # Post student hooks
            for hook in cfg.post_student_hooks:
                hook(globals(), locals())

            # Reset to the main network
            model.module.reset_running_subnet()

        # Compute gradient and do optimizer step
        if cfg.grad_clip is not None:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        else:
            norm = 0

        optimizer.step()

        if "mamba" not in cfg.model:
            lr_scheduler.step()
        else:
            # noinspection PyUnresolvedReferences
            lr_scheduler.step_update(epoch * len(train_loader) + i)

        # Measure elapsed time
        train_time = time.time() - train_time
        total_train_time[0] = total_train_time[0] + train_time
        batch_time.update(time.time() - end)
        end = time.time()

        # Record memory usage
        memory_reserved.update(torch.cuda.memory_reserved(cfg.device) / 1024 / 1024)

        # Print log info
        if i % cfg.print_freq == 0:
            logger.info(
                "Epoch: [{0}][{1}/{2}]\t"
                "MR (MB): {memory_reserved.val:.0f} ({memory_reserved.avg:.0f})\t"
                "LR:{3:.4f}\t"
                "Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                "Data {data_time.val:.3f} ({data_time.avg:.3f})\t"
                "Loss {loss.val:.4f} ({loss.avg:.4f})\t"
                "Sup_Loss {sup_loss.val:.4f} ({sup_loss.avg:.4f})\t"
                "Tar_Loss {tar_losses.val:.4f} ({tar_losses.avg:.4f})\t"
                "Grad_Norm {grad_norm:.4f}\t"
                "Prec@1 {top1.val:.3f} ({top1.avg:.3f})\t"
                "Prec@5 {top5.val:.3f} ({top5.avg:.3f})\t".format(
                    epoch,
                    i,
                    len(train_loader),
                    optimizer.param_groups[0]["lr"],
                    batch_time=batch_time,
                    data_time=data_time,
                    loss=losses,
                    sup_loss=sup_losses,
                    tar_losses=tar_losses,
                    top1=top1,
                    top5=top5,
                    memory_reserved=memory_reserved,
                    grad_norm=norm,
                )
                + cfg.rt_tmp_var.extra_log
            )

        with Config.suppress_warn():
            cfg.rt_tmp_var.extra_log = ""
            cfg.rt_iter += 1

        # Periodically check the GPU memory and occupy any available memory once detected
        # TODO: Debug to find whether a reallocate will be triggered after the first epoch
        if cfg.exclusive_gpu and cfg.rt_iter % cfg.print_freq == 0:
            occupy_gpu_memory(cfg.device)
            dist.barrier()


""" Put all snippets above this line. Classes first, then functions.
    Following codes should only contain functions that can be accessed by the `main` function based on `--task` """


@torch.no_grad()
def generate_weight_dist_data(**kwargs):
    result_dict = {}
    epoch_list = [499]
    is_baseline = False

    if is_baseline:
        path_ckp = "/remote-home/share/tsj/st_extension/.output/r50_c100_baseline/model_best.pth.tar"
        rt_path = "./.output/r50_c100_st_ip_viz_sparse_pattern_and_net_search/weight_dist_data_baseline.tar"
    else:
        path_ckp = "./.output/r50_c100_st_ip_viz_sparse_pattern_and_net_search/model_best_hard.pth.tar"
        rt_path = "./.output/r50_c100_st_ip_viz_sparse_pattern_and_net_search/weight_dist_data.tar"

    for epoch in epoch_list:
        ckpt = torch.load(path_ckp)
        state_dict = ckpt["state_dict"]
        model_list = [1, 4, 3, 3]

        def get_channel_L1(state_dict, conv, l1_order=None, ch_num=None):
            weight = state_dict[conv + ".weight"]
            mean_l1 = weight.abs().mean()

            if l1_order is None or ch_num is None:
                return mean_l1.item()
            else:
                mean_l1_chosen = weight[l1_order][:ch_num].abs().mean()
                mean_l1_unchosen = weight[l1_order][ch_num:].abs().mean()
                return (mean_l1_chosen.item(), mean_l1.item(), mean_l1_unchosen.item())

        def get_depth_L1(state_dict, layer_name):
            sum = 0
            cnt = 0
            for k in state_dict.keys():
                if layer_name in k and "conv1" in k and "weight" in k:
                    sum += state_dict[k].abs().sum()
                    cnt += state_dict[k].nelement()
            return sum / cnt

        result_channel = {}
        result_depth = {}
        for layer_id in range(1, 5):
            for block_id in range(model_list[layer_id - 1]):
                for conv_id in range(1, 4):
                    conv = "module.layer{}.{}.conv{}".format(layer_id, block_id, conv_id)
                    if not is_baseline:
                        gp_metas = ckpt["group_meta"]
                        pool_metas = ckpt["subnet_sampler"].dw_pool[tuple(model_list)]
                        l1_order = None
                        ch_num = None
                        for i, gp_meta in enumerate(gp_metas):
                            if conv[7:] in gp_meta["layers"]:
                                l1_order = gp_meta["l1_order"]
                                ch_num = pool_metas.channel_nums[i][pool_metas.arch[i]]
                                break
                            else:
                                continue
                        result_channel[conv] = get_channel_L1(state_dict, conv, l1_order, ch_num)
                    else:
                        result_channel[conv] = get_channel_L1(state_dict, conv)

        for layer_id in range(1, 5):
            for block_id in range(model_list[layer_id - 1]):
                layer_name = "module.layer{}.{}".format(layer_id, block_id)
                result_depth[layer_name] = get_depth_L1(state_dict, layer_name)
        result_dict[str(epoch)] = [result_depth, result_channel]

    # noinspection PyUnboundLocalVariable
    torch.save([result_depth, result_channel], rt_path)


@torch.no_grad()
def plot_width_dist(**kwargs):
    result = torch.load(
        "./.output/r50_c100_st_ip_viz_sparse_pattern_and_net_search/weight_dist_data.tar",
        map_location="cpu",
    )
    result_baseline = torch.load(
        "./.output/r50_c100_st_ip_viz_sparse_pattern_and_net_search/weight_dist_data_baseline.tar",
        map_location="cpu",
    )
    result_depth, result_channel = result[0], result[1]
    result_depth_baseline, result_channel_baseline = result_baseline[0], result_baseline[1]
    layers = []
    para_abs = [[], [], []]
    for k, v in result_channel.items():
        if "conv2" in k:
            layers.append(k.split(".")[1][5:] + "-" + str(int(k.split(".")[2]) + 1))
            for i in range(3):
                if i != 1:
                    para_abs[i].append(v[i])
                else:
                    para_abs[i].append(result_channel_baseline[k])

    green = (68 / 255, 170 / 255, 153 / 255)
    orange = (158 / 255, 136 / 255, 13 / 255)
    red = (145 / 255, 48 / 255, 56 / 255)

    group_names = layers
    bar_names = ["Chosen", "Baseline", "Unchosen"]
    color_list = [red, orange, green]
    bar_values_main = np.array(para_abs).T
    fig, ax = plt.subplots()
    bar_width = 0.25
    index = np.arange(len(group_names))

    for i in range(len(bar_names)):
        ax.bar(
            index + i * bar_width,
            bar_values_main[:, i],
            bar_width,
            label=bar_names[i],
            color=color_list[i],
            edgecolor="black",
        )

    ax.set_xlabel("Layer Index", fontsize=16)
    ax.set_ylabel("Parameter Magnitude", fontsize=16)
    ax.set_xticks(index + bar_width)
    ax.set_xticklabels(group_names)
    ax.legend(loc="upper right", fontsize=12)
    plt.savefig("width_dist.pdf", bbox_inches="tight")
    plt.show()


@torch.no_grad()
def plot_seach_bin_cmp(**kwargs):
    import matplotlib.pyplot as plt

    epoch = [100, 150, 175, 200, 230, 260, 290, 320]
    bin_idx = [1, 2, 3, 4, 5, 6, 7, 8]
    bin_results = get_search_bin_cmp_viz_data(bin_idx)

    red = (145 / 255, 48 / 255, 56 / 255)
    blue = (0 / 255, 90 / 255, 181 / 255)

    fig, ax1 = plt.subplots(figsize=(4 * 1.2, 3 * 1.2), layout="tight")

    ax1.plot(epoch, [_bin["avg_flops"] for _bin in bin_results], color=red, marker="o")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Average FLOPs Ratio (%)", fontsize=12)
    ax1.tick_params(axis="y")

    ax2 = ax1.twinx()
    ax2.plot(epoch, [_bin["better_frac"] for _bin in bin_results], color=blue, marker="s")
    ax2.set_ylabel("Architecture Superiority", fontsize=12)
    ax2.tick_params(axis="y")

    lines = [ax1.lines[0], ax2.lines[0]]
    labels = ["FLOPs Ratio", "Superiority"]
    plt.legend(lines, labels, loc="upper left", bbox_to_anchor=(0.3, 0.95))
    plt.savefig("search_bin_cmp.pdf")
    plt.show()


@torch.no_grad()
def plot_net_cmp_bar(**kwargs):
    subnet_file = "/remote-home/share/tsj/linweihao/st_extension/.output/r50_c100_st_ip_viz_net_cmp/test_all.txt"
    with open(subnet_file, "r") as f:
        f_content = f.readlines()

    red = (145 / 255, 48 / 255, 56 / 255)
    blue = (0 / 255, 90 / 255, 181 / 255)

    pattern = r"Subnet:\((\(.*\)), '<(.*)>'\).*FLOPs:.*G\((.*?)%\).*Acc:(.*)$"

    subnet_acc = []
    for line in f_content:
        _, _, _, acc = re.match(pattern, line).groups()
        subnet_acc.append(float(acc))
    ours_subnet_acc = subnet_acc[-16:]

    bin_edges = np.arange(min(subnet_acc), max(subnet_acc) + 1, 1)
    all_bins, _ = np.histogram(subnet_acc, bin_edges)
    ours_bins, _ = np.histogram(ours_subnet_acc, bin_edges)
    bar_x = (bin_edges[:-1] + bin_edges[1:]) / 2

    fig, ax = plt.subplots(layout="tight")
    ax.bar(bar_x, all_bins, width=1, label="All Subnets", color=blue)
    ax.bar(bar_x, ours_bins, width=1, label="STPP Subnets", color=red, hatch="///")

    ax.set_xlabel("Accuracy (%)", fontsize=16)
    ax.set_ylabel("Number of Subnets", fontsize=16)
    ax.grid(axis="y", linestyle="--")
    ax.legend(fontsize=14)

    fig.savefig("net_cmp_bar.pdf")
    plt.show()


@torch.no_grad()
def plot_stpp_cmp_st(**kwargs):
    subnet_file = "/remote-home/share/tsj/linweihao/st_extension/.output/_tmp_data/st_subnet_performance.out"
    with open(subnet_file, "r") as f:
        f_content = f.readlines()

    red = (145 / 255, 48 / 255, 56 / 255)
    blue = (0 / 255, 90 / 255, 181 / 255)

    stpp_data_x = (15, 35, 55)
    stpp_data_y = (79.90, 80.29, 80.90)

    pattern = r"Subnet:\((\(.*\)), '<(.*)>'\).*FLOPs:.*G\((.*?)%\).*Acc:(.*)$"

    st_flops = []
    st_acc = []
    for line in f_content:
        _, _, flops, acc = re.match(pattern, line).groups()
        st_flops.append(float(flops))
        st_acc.append(float(acc))
    st_idx = np.argsort(st_flops)
    st_acc = np.array(st_acc)[st_idx]
    st_flops = np.array(st_flops)[st_idx]

    def moving_average(data, window_size):
        window = np.ones(window_size) / window_size
        smoothed_data = np.convolve(data, window, mode='valid')
        return smoothed_data

    windows_size = 5
    st_acc = moving_average(st_acc, windows_size)
    st_flops = moving_average(st_flops, windows_size)

    fig, ax = plt.subplots(layout="tight")
    ax.plot(st_flops, st_acc, linestyle="--", linewidth=1, label="ST Subnets", color=blue)
    ax.fill_between(st_flops, st_acc, color=blue, alpha=0.2)
    ax.plot(
        stpp_data_x,
        stpp_data_y,
        marker="o",
        linestyle="--",
        markersize=8,
        linewidth=2.5,
        label="STPP Subnets",
        color=red,
    )

    ax.set_xlabel("FLOPs (%)", fontsize=18)
    ax.set_ylabel("Top-1 Accuracy (%)", fontsize=18)
    ax.set_xticks([15, 35, 55, 75])
    ax.set_xlim(13, 97)
    ax.set_ylim(min(st_acc) - 0.1, max(stpp_data_y) + 0.1)
    ax.grid(axis="y", linestyle="--")
    ax.grid(axis="x", linestyle="--")
    ax.legend(fontsize=16)

    fig.savefig("stpp_cmp_st.pdf")
    plt.show()


@torch.no_grad()
def plot_dis_gap_cmp(**kwargs):
    import pandas as pd
    from scipy.signal import savgol_filter

    green = (68 / 255, 170 / 255, 153 / 255)
    orange = (158 / 255, 136 / 255, 13 / 255)
    red = (145 / 255, 48 / 255, 56 / 255)
    blue = (0 / 255, 90 / 255, 181 / 255)

    no_sup_net_data = get_dis_loss_data("./.output/r50_c100_st_ip_viz_bm/train.log")
    sup_net_data = get_dis_loss_data("./.output/r50_c100_st_ip_viz_bm/train_sup.log")
    no_sup_net_data_pool = get_dis_loss_data("./.output/r50_c100_st_ip_viz_bm/train_pool.log")
    sup_net_data_pool = get_dis_loss_data("./.output/r50_c100_st_ip_viz_bm/train_pool_sup.log")

    def _filter_data(d_in):
        _df = pd.DataFrame(dict(x=d_in))
        _filtered = _df[["x"]].apply(savgol_filter, window_length=31, polyorder=2)
        return _filtered

    x = [d["iter"] // 782 for d in no_sup_net_data]
    no_sup_net_y = _filter_data([d["sup_avg"] for d in no_sup_net_data])
    sup_net_y = _filter_data([d["sup_avg"] for d in sup_net_data])
    no_sup_net_y_pool = _filter_data([d["sup_avg"] for d in no_sup_net_data_pool if d["iter"] >= 7820])
    sup_net_y_pool = _filter_data([d["sup_avg"] for d in sup_net_data_pool if d["iter"] >= 7820])

    fig, ax = plt.subplots(layout="tight")

    ax.plot(x, no_sup_net_y, label="STPP w/o Support", color=red)
    ax.plot(x, sup_net_y, label="STPP w/ Support", color=orange)
    ax.plot(x, no_sup_net_y_pool, label="STP w/o Support", color=blue)
    ax.plot(x, sup_net_y_pool, label="STP w/ Support", color=green)

    ax.set_xlabel("Epoch", fontsize=18)
    ax.set_ylabel("Distillation Loss", fontsize=18)
    ax.legend(fontsize=12)

    fig.savefig("dis_gap_cmp.pdf")
    plt.show()


@torch.no_grad()
def plot_istp_bm(**kwargs):
    import pickle

    import matplotlib.pyplot as plt

    f_path = "/remote-home/share/tsj/linweihao/st_extension/.output/r50_c100_st_ip_viz_bm/istp_viz_bm_metrics.pkl"
    with open(f_path, "rb") as f:
        f_content = pickle.load(f)

    red = (145 / 255, 48 / 255, 56 / 255)
    blue = (0 / 255, 90 / 255, 181 / 255)

    depths = ((1, 3, 6, 2), (1, 4, 3, 3), (2, 2, 5, 3), (3, 2, 4, 3))
    fig, axs = plt.subplots(1, 4, figsize=(19.2, 3.6), layout="tight")

    def _plot_single(ax, depth):
        real = f_content["real"][depth]
        sim = f_content["sim"][depth]
        x = [r[0] for r in sim if r[2] is not None]
        sim_y = [r[2] for r in sim if r[2] is not None]
        real_y = [r[2] for r in real if r[0] in x]
        np_real_y = np.array(real_y)
        np_sim_y = np.array(sim_y)
        gap = np.abs(np_real_y - np_sim_y)
        low_gap_real_y = [r for i, r in enumerate(real_y) if gap[i] <= 0.1]
        low_gap_sim_y = [r for i, r in enumerate(sim_y) if gap[i] <= 0.1]
        low_gap_x = [x[i] // 782 for i, r in enumerate(real_y) if gap[i] <= 0.1]

        line_1 = ax.plot(low_gap_x, low_gap_real_y, label="Real Metric", color=blue)[0]
        ax.plot(
            low_gap_x,
            low_gap_sim_y,
            label="Simulated Metric",
            color=red,
            ls=(0, (1.5, 1)),
            lw=line_1.get_lw() * 1.5,
            alpha=0.8,
        )

        ax.set_xlabel("Epoch", fontsize=22)
        ax.set_ylabel("Distillation Loss", fontsize=22)
        ax.set_title("Depth: {}".format(depth), fontsize=24, weight="bold")
        ax.legend(fontsize=13, loc="upper left")

    for _ax, _depth in zip(axs, depths):
        _plot_single(_ax, _depth)

    fig.savefig("istp_bm.pdf")
    plt.show()


@torch.no_grad()
def plot_sp_pattern(**kwargs):
    from matplotlib.patches import FancyArrowPatch, Rectangle

    is_baseline = kwargs.get("is_baseline", False)
    layer_id = kwargs.get("layer_id", [312, 402])
    ckpt_epoch = kwargs.get("ckpt_epoch", [-1, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 400])

    def _plot(layer_id, ckpt_epoch, is_baseline):
        if is_baseline:
            path_ckp = "/remote-home/share/tsj/st_extension/.output/r50_c100_baseline/model_best.pth.tar"
        elif ckpt_epoch == -1:
            path_ckp = "./.output/r50_c100_st_ip_viz_sparse_pattern_and_net_search/model_best_hard.pth.tar"
        else:
            path_ckp = f"./.output/r50_c100_st_ip_viz_sparse_pattern_and_net_search/checkpoint_{ckpt_epoch}.pth.tar"

        ckpt = torch.load(path_ckp)
        state_dict = ckpt["state_dict"]

        conv_name = "module.layer{layer_id}.{block_id}.conv{conv_id}".format(
            **dict(zip(("layer_id", "block_id", "conv_id"), str(layer_id)))
        )
        conv = state_dict[conv_name + ".weight"]
        gp_metas = ckpt["group_meta"]
        l1_order = None
        l1_order_1 = None
        for i, gp_meta in enumerate(gp_metas):
            if conv_name[7:].replace("conv2", "conv1") in gp_meta["layers"]:
                l1_order_1 = gp_meta["l1_order"]
            if conv_name[7:] in gp_meta["layers"]:
                l1_order = gp_meta["l1_order"]
            else:
                continue
        chosen_conv = conv.abs().mean(dim=2).mean(dim=2)[l1_order, :][:, l1_order_1].cpu().numpy()

        match layer_id:
            case 312 if not is_baseline:
                t = 0.04
                r_w, r_h = 64, 64
                t_w, t_h = 5, 100
                start = (45, 90)
                end = (55, 70)
            case 402 if not is_baseline:
                t = 0.03
                r_w, r_h = 320, 350
                t_w, t_h = 40, 430
                start = (200, 400)
                end = (220, 360)
            case _:
                t = 0
                r_w, r_h = None, None
                t_w, t_h = None, None
                start = None
                end = None

        if t:
            ep_reduce = 500 / ckpt_epoch if ckpt_epoch != -1 else 1
            t = t * ep_reduce
            chosen_conv[chosen_conv > t] = (chosen_conv[chosen_conv > t] + 99 * t) / 100

        fig, ax = plt.subplots()
        ax.imshow(chosen_conv, cmap="rainbow")

        ax.set_xlabel("Output channel index", fontsize=16)
        ax.set_ylabel("Input channel index", fontsize=16)

        if r_w is not None:
            rectangle = Rectangle((0, 1), r_w, r_h, facecolor="none", edgecolor="black", linewidth=2)
            rectangle.set_zorder(2)
            ax.add_patch(rectangle)
            ax.text(t_w, t_h, "Chosen weights", fontsize=16, color="black")

            arrow = FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=20, linewidth=2, color="black")
            ax.add_patch(arrow)

        fig.savefig(
            "sp_ep{epoch}_layer{layer_id}_{block_id}_conv{conv_id}.svg".format(
                epoch="_baseline" if is_baseline else (ckpt_epoch if ckpt_epoch != -1 else "_best"),
                **dict(zip(("layer_id", "block_id", "conv_id"), str(layer_id))),
            ),
            bbox_inches="tight",
        )
        plt.close()

    if is_baseline:
        for _layer_id in layer_id:
            _plot(_layer_id, -1, is_baseline)
    else:
        for _layer_id, _ckpt_epoch in itertools.product(layer_id, ckpt_epoch):
            _plot(_layer_id, _ckpt_epoch, is_baseline)


@torch.no_grad()
def plot_st_l1_l2_cmp(**kwargs):
    green = (68 / 255, 170 / 255, 153 / 255)
    orange = (158 / 255, 136 / 255, 13 / 255)
    red = (145 / 255, 48 / 255, 56 / 255)

    group_names = ["5%", "15%", "35%", "55%"]
    bar_names = ["L2", "L1", "ST"]
    color_list = [green, orange, red]
    bar_values_main = np.array(
        [
            [73.23, 74.99, 76.16, 76.52],
            [72.25, 74.5, 76.92, 77.05],
            [78.22, 78.35, 78.69, 79.33],
        ]
    ).T
    bar_values_subnet = np.array(
        [
            [69.23, 74.76, 76.14, 76.36],
            [71.09, 74.12, 76.78, 77.0],
            [76.19, 78.28, 78.57, 79.21],
        ]
    ).T

    fig, ax = plt.subplots()
    bar_width = 0.3
    index = np.arange(len(group_names))

    for i in range(len(bar_names)):
        ax.bar(
            index + i * bar_width,
            bar_values_main[:, i],
            bar_width,
            label="$" + bar_names[i] + "_{bp}$",
            color=color_list[i],
            edgecolor="black",
        )

    bars_list = []
    for i in range(len(bar_names)):
        bars = ax.bar(
            index + i * bar_width,
            bar_values_subnet[:, i],
            bar_width,
            label="$" + bar_names[i] + "_{ap}$",
            color=color_list[i],
            edgecolor="black",
        )
        bars_list.append(bars)

    for bars in bars_list:
        for bar in bars:
            bar.set_hatch("////")

    ax.axhline(78.14, linestyle="dashed", color="black", dashes=(8, 12))

    text = "Dense baseline Top-1 accuracy: 78.14"
    ax.text(1.8, 78.14 + 0.8, text, ha="center", va="center", color="black", fontsize=12)

    plt.ylim(68.5, 79.5)
    ax.set_xlabel("Target remaining ratio of FLOPs", fontsize=14)
    ax.set_ylabel("Top-1 Accuracy (%)", fontsize=14)
    ax.set_xticks(index + bar_width)
    ax.set_xticklabels(group_names)
    ax.legend(loc="upper left")
    plt.savefig("customization_method_new.pdf", bbox_inches="tight")
    plt.show(bbox_inches="tight")


@torch.no_grad()
def extract_pruned_model(**kwargs):
    # TODO: Currently, r50 only
    model = cfg.rt_model

    default_ckpt_candidates = kwargs.get(
        "default_ckpt_candidates",
        ("model_best_hard.pth.tar", "model_best.pth.tar", "checkpoint.pth.tar"),
    )
    if cfg.default_checkpoint is not None:
        default_ckpt_candidates = (cfg.default_checkpoint + ".pth.tar",) + default_ckpt_candidates

    # Try to load checkpoint, firstly, try to load from `checkpoint` argument,
    # then try to load from `cfg.checkpoint`,
    # finally, try to load from `model_best.pth.tar` under `cfg.log_dir`
    checkpoint = cfg.checkpoint
    checkpoint = (
        next(
            filter(
                os.path.exists,
                (os.path.join(cfg.log_dir, cand) for cand in default_ckpt_candidates),
            )
        )
        if checkpoint is None
        else checkpoint
    )
    try:
        load_checkpoint(pretrained=checkpoint, resume=False, auto_resume=False)
    except Exception:
        raise ValueError("Something went wrong with the checkpoint: {}".format(checkpoint))

    is_transformer = (
        "vit" in cfg.model
        or "swin" in cfg.model
        or "pit" in cfg.model
        or "t2t" in cfg.model
        or "cait" in cfg.model
        or "bnit" in cfg.model
    )
    img_size = cfg.img_size if is_transformer else 224
    device = next(model.parameters()).device
    rand_in = torch.randn(1, 3, img_size, img_size, device=device)
    profile_in = torch.randn(32, 3, img_size, img_size, device=device)
    cfg.rt_logger.info(f"Profile with size: {tuple(profile_in.size())}.")

    from stuffs.models.big_resnet_ddp import TensorWithMeta

    def _conv2d_prune_weight_hook(module: nn.Conv2d, args, output):
        x: TensorWithMeta | torch.Tensor = args[0]
        y: TensorWithMeta | torch.Tensor = output

        if isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor):
            return

        if not hasattr(module, "_ori_weight"):
            module._ori_weight = module.weight.clone()
            module._ori_bias = module.bias.clone() if module.bias is not None else None

        _, x_i = x.tensor, x.meta_data.out_indices
        _, y_i = y.tensor, y.meta_data.out_indices

        weight, bias = module._ori_weight, module._ori_bias
        if y_i is not None:
            weight = weight[y_i]
            bias = bias[y_i] if bias is not None else None
        if x_i is not None and module.groups == 1:
            weight = weight[:, x_i]

        module.weight.data = weight
        if module.bias is not None:
            module.bias.data = bias

    def _cls_linear_weight_hook(module: nn.Linear, args, output):
        x: TensorWithMeta = args[0]

        if isinstance(x, torch.Tensor):
            return

        if not hasattr(module, "_ori_weight"):
            module._ori_weight = module.weight.clone()

        _, x_i = x.tensor, x.meta_data.out_indices

        weight = module._ori_weight
        if x_i is not None:
            weight = weight[:, x_i]

        module.weight.data = weight

    def _sync_bn_weight_hook(module: nn.SyncBatchNorm, args, output):
        x: TensorWithMeta = args[0]

        if isinstance(x, torch.Tensor):
            return

        if not hasattr(module, "_ori_weight"):
            module._ori_weight = module.weight.clone()
            module._ori_bias = module.bias.clone()
            module._ori_running_mean = module.running_mean.clone() if module.running_mean is not None else None
            module._ori_running_var = module.running_var.clone() if module.running_var is not None else None

        _, x_i = x.tensor, x.meta_data.out_indices

        weight, bias = module._ori_weight, module._ori_bias
        running_mean = module._ori_running_mean
        running_var = module._ori_running_var

        if x_i is not None:
            weight, bias = weight[x_i], bias[x_i]
            if running_mean is not None:
                running_mean = running_mean[x_i]
            if running_var is not None:
                running_var = running_var[x_i]

        module.weight.data = weight
        module.bias.data = bias
        if module.running_mean is not None:
            module.running_mean.data = running_mean
        if module.running_var is not None:
            module.running_var.data = running_var

    model.module.reset_running_subnet()
    ori_teacher = model.module._forward_impl_teacher
    model.module._forward_impl_teacher = functools.partial(
        model.module._forward_impl_teacher_depth, depth=model.module.stage_list
    )
    CUDABenchmark().about("Main")(lambda _in: model(_in), profile_in)

    best_acc, best_subnet, best_state_dict = 0, None, None
    proxy_list = list(model.module.get_test_subnets())

    for target_subnet_idx in range(len(proxy_list)):
        target_subnet = proxy_list[target_subnet_idx]
        model.module.set_running_subnet(target_subnet)

        handles = []
        for module in model.modules():
            if isinstance(module, nn.Conv2d):
                handles.append(module.register_forward_hook(_conv2d_prune_weight_hook))
            elif isinstance(module, nn.Linear):
                handles.append(module.register_forward_hook(_cls_linear_weight_hook))
            elif isinstance(module, nn.SyncBatchNorm):
                handles.append(module.register_forward_hook(_sync_bn_weight_hook))
        model(rand_in)
        for handle in handles:
            handle.remove()
        model.module._reset_accumulator()
        model.module.reset_running_subnet()

        model.module._forward_impl_teacher = functools.partial(
            model.module._forward_impl_teacher_depth, depth=target_subnet[0]
        )
        CUDABenchmark().about(f"Pruned {target_subnet[0]}")(lambda _in: model(_in), profile_in)
        set_running_statistics(model.module, cfg.rt_train_loader) if cfg.reset_bn and not is_transformer else None
        prec1, prec5 = validate(epoch=0, rt_model=model.module)
        cfg.rt_logger.info("Extracted subnet {} with accuracy: {:.3f} ({:.3f}).".format(target_subnet, prec1, prec5))
        if prec1 > best_acc:
            best_acc = prec1
            best_subnet = target_subnet
            best_state_dict = model.state_dict()

        for module in model.modules():
            if isinstance(module, nn.Conv2d) and hasattr(module, "_ori_weight"):
                module.weight.data = module._ori_weight
                if module.bias is not None:
                    module.bias.data = module._ori_bias
            elif isinstance(module, nn.Linear) and hasattr(module, "_ori_weight"):
                module.weight.data = module._ori_weight
            elif isinstance(module, nn.SyncBatchNorm) and hasattr(module, "_ori_weight"):
                module.weight.data = module._ori_weight
                module.bias.data = module._ori_bias
                if module.running_mean is not None:
                    module.running_mean.data = module._ori_running_mean
                if module.running_var is not None:
                    module.running_var.data = module._ori_running_var

    model.module._forward_impl_teacher = ori_teacher
    cfg.rt_logger.info("Save the best subnet {} with {} Top-1 accuracy.".format(best_subnet, best_acc))
    torch.save((best_subnet[0], best_state_dict), os.path.join(cfg.log_dir, f"pruned_model.pth.tar"))


@torch.no_grad()
def test_bi_kl_l2(**kwargs):
    assert not cfg.is_ddp

    with Config.suppress_warn():
        cfg.rt_mode = "test"

    # Fetch some arguments
    model = cfg.rt_model
    logger = cfg.rt_logger
    val_loader = cfg.rt_val_loader
    target_subnets = kwargs.get("target_subnets", None)
    default_ckpt_candidates = kwargs.get(
        "default_ckpt_candidates",
        ("model_best_hard.pth.tar", "model_best.pth.tar", "checkpoint.pth.tar"),
    )
    if cfg.default_checkpoint is not None:
        default_ckpt_candidates = (cfg.default_checkpoint + ".pth.tar",) + default_ckpt_candidates

    # Try to load checkpoint, firstly, try to load from `checkpoint` argument,
    # then try to load from `cfg.checkpoint`,
    # finally, try to load from `model_best.pth.tar` under `cfg.log_dir`
    checkpoint = cfg.checkpoint
    checkpoint = (
        next(
            filter(
                os.path.exists,
                (os.path.join(cfg.log_dir, cand) for cand in default_ckpt_candidates),
            )
        )
        if checkpoint is None
        else checkpoint
    )
    try:
        load_checkpoint(pretrained=checkpoint, resume=False, auto_resume=False)
    except Exception:
        raise ValueError("Something went wrong with the checkpoint: {}".format(checkpoint))

    logger.info("Start testing all subnets...")

    # Obtain all subnet proxies
    if target_subnets is None:
        proxy_list = model.module.get_test_subnets()
    else:
        proxy_list = target_subnets

    proxy = next(proxy_list)
    is_transformer = (
        "vit" in cfg.model or "swin" in cfg.model or "pit" in cfg.model or "t2t" in cfg.model or "cait" in cfg.model
    )

    # The Soft Target
    soft_targets = []
    for i, (images, target) in enumerate(val_loader):
        target = target.cuda(non_blocking=True)
        soft_target = label_smooth(target, cfg.num_classes, cfg.label_smoothing)
        soft_targets.append(soft_target)
    # noinspection PyTypeChecker
    soft_targets = torch.cat(soft_targets, dim=0)

    def _correct_mask(o, t):
        _, pred = o.topk(1, 1, True, True)
        pred = pred.t()
        correct = pred.eq(t.view(1, -1).expand_as(pred))
        return correct[0] == 1

    # The Main Network
    model.module.reset_running_subnet()
    set_running_statistics(model.module, cfg.rt_train_loader) if cfg.reset_bn and not is_transformer else None
    main_outputs = []
    main_corrects = []
    for i, (images, target) in enumerate(val_loader):
        images = images.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        output = model.module(images)
        main_outputs.append(output)
        main_corrects.append(_correct_mask(output, target))
    main_outputs = torch.cat(main_outputs, dim=0)
    main_corrects = torch.cat(main_corrects, dim=0)

    # The Soft Network
    model.module.set_running_subnet(proxy)
    model.module._req_soft_forward = True
    set_running_statistics(model.module, cfg.rt_train_loader) if cfg.reset_bn and not is_transformer else None
    soft_outputs = []
    soft_corrects = []
    for i, (images, target) in enumerate(val_loader):
        images = images.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        output = model.module(images)
        soft_outputs.append(output)
        soft_corrects.append(_correct_mask(output, target))
    soft_outputs = torch.cat(soft_outputs, dim=0)
    soft_corrects = torch.cat(soft_corrects, dim=0)

    # The Hard Network
    model.module.set_running_subnet(proxy)
    model.module._req_soft_forward = False
    set_running_statistics(model.module, cfg.rt_train_loader) if cfg.reset_bn and not is_transformer else None
    hard_outputs = []
    hard_corrects = []
    for i, (images, target) in enumerate(val_loader):
        images = images.cuda(non_blocking=True)
        target = target.cuda(non_blocking=True)
        output = model.module(images)
        hard_outputs.append(output)
        hard_corrects.append(_correct_mask(output, target))
    hard_outputs = torch.cat(hard_outputs, dim=0)
    hard_corrects = torch.cat(hard_corrects, dim=0)

    name_to_corrects = {
        "main": main_corrects,
        "soft": soft_corrects,
        "hard": hard_corrects,
    }

    def _handle_auto_t(n, o):
        normalized_shape = (o.size()[1],)
        if n in ("main", "soft", "hard"):
            return F.layer_norm(o, normalized_shape, None, None, 1e-7)
        else:
            return o

    # Calculate the Bi-KL divergence for each pair of outputs
    criterion = torch.nn.KLDivLoss(reduction="batchmean")
    out_pairs = itertools.combinations(
        (
            ("gt", soft_targets),
            ("main", main_outputs),
            ("soft", soft_outputs),
            ("hard", hard_outputs),
        ),
        2,
    )
    bi_kl_results = {}
    for (name1, out1), (name2, out2) in out_pairs:
        # out1 = _handle_auto_t(name1, out1)
        # out2 = _handle_auto_t(name2, out2)
        if name1 == "gt":
            out1_left = torch.log(out1)
            out1_right = out1
        else:
            out1_left = F.log_softmax(out1, dim=1)
            out1_right = F.softmax(out1, dim=1)
        if name2 == "gt":
            out2_left = torch.log(out2)
            out2_right = out2
        else:
            out2_left = F.log_softmax(out2, dim=1)
            out2_right = F.softmax(out2, dim=1)
        result = criterion(out1_left, out2_right) + criterion(out2_left, out1_right)
        bi_kl_results[(name1, name2)] = result.item()
        if name1 == "gt" or name2 == "gt":
            corrects = name_to_corrects[name2 if name1 == "gt" else name1]
            # Calculate correct/error part of Bi-KL
            result = criterion(out1_left[corrects], out2_right[corrects]) + criterion(
                out2_left[corrects], out1_right[corrects]
            )
            bi_kl_results[(name1 + "_correct", name2 + "_correct")] = result.item()
            errors = ~corrects
            result = criterion(out1_left[errors], out2_right[errors]) + criterion(out2_left[errors], out1_right[errors])
            bi_kl_results[(name1 + "_error", name2 + "_error")] = result.item()

    """
    Print the results in the following style to `test_all.txt`
    Bi-KL
    (GT, Main): xxx
    (GT, Soft): xxx
    """
    with SmarterAppend(os.path.join(cfg.log_dir, "test_all.txt")) as myfile:
        myfile.write("Bi-KL\n")
        myfile.write("\n".join(f"({k1}, {k2}): {v:.2e}" for (k1, k2), v in bi_kl_results.items()))
        myfile.write("\n\n")

    # Calculate the L2 distance for each pair of outputs
    criterion = torch.nn.MSELoss(reduction="mean")
    out_pairs = itertools.combinations(
        (
            ("gt", soft_targets),
            ("main", main_outputs),
            ("soft", soft_outputs),
            ("hard", hard_outputs),
        ),
        2,
    )
    l2_results = {}
    for (name1, out1), (name2, out2) in out_pairs:
        # out1 = _handle_auto_t(name1, out1)
        # out2 = _handle_auto_t(name2, out2)
        if name1 == "gt":
            out1 = out1
        else:
            out1 = F.softmax(out1, dim=1)
        if name2 == "gt":
            out2 = out2
        else:
            out2 = F.softmax(out2, dim=1)
        result = criterion(out1, out2)
        l2_results[(name1, name2)] = result.item()
        if name1 == "gt" or name2 == "gt":
            corrects = name_to_corrects[name2 if name1 == "gt" else name1]
            # Calculate correct/error part of Bi-KL
            result = criterion(out1[corrects], out2[corrects])
            l2_results[(name1 + "_correct", name2 + "_correct")] = result.item()
            errors = ~corrects
            result = criterion(out1[errors], out2[errors])
            l2_results[(name1 + "_error", name2 + "_error")] = result.item()

    # Print to `test_all.txt` in a similar way as Bi-KL
    with SmarterAppend(os.path.join(cfg.log_dir, "test_all.txt")) as myfile:
        myfile.write("L2\n")
        myfile.write("\n".join(f"({k1}, {k2}): {v:.2e}" for (k1, k2), v in l2_results.items()))

    logger.info("Finish testing all subnets!")


# I think this method would not be called frequently.
# As a result, the state_dict can be loaded every time the method is called
def test_all_subnets(**kwargs):
    with Config.suppress_warn():
        cfg.rt_mode = "test"

    # Fetch some arguments
    model = cfg.rt_model
    logger = cfg.rt_logger
    target_subnets = kwargs.get("target_subnets", None)
    fp_size = kwargs.get("fp_size", (1, 3, 224, 224))
    default_ckpt_candidates = kwargs.get(
        "default_ckpt_candidates",
        ("model_best_hard.pth.tar", "model_best.pth.tar", "checkpoint.pth.tar"),
    )
    if cfg.default_checkpoint is not None:
        default_ckpt_candidates = (cfg.default_checkpoint + ".pth.tar",) + default_ckpt_candidates
    is_transformer = (
        "vit" in cfg.model
        or "swin" in cfg.model
        or "pit" in cfg.model
        or "t2t" in cfg.model
        or "cait" in cfg.model
        or "bnit" in cfg.model
    )
    if is_transformer:
        fp_size = (1, 3, cfg.img_size, cfg.img_size)

    # Try to load checkpoint, firstly, try to load from `checkpoint` argument,
    # then try to load from `cfg.checkpoint`,
    # finally, try to load from `model_best.pth.tar` under `cfg.log_dir`
    checkpoint = cfg.checkpoint
    checkpoint = (
        next(
            filter(
                os.path.exists,
                (os.path.join(cfg.log_dir, cand) for cand in default_ckpt_candidates),
            )
        )
        if checkpoint is None
        else checkpoint
    )
    try:
        load_checkpoint(pretrained=checkpoint, resume=False, auto_resume=False)
    except Exception:
        raise ValueError("Something went wrong with the checkpoint: {}".format(checkpoint))

    logger.info("Start testing all subnets...")

    # Obtain all subnet proxies
    if target_subnets is None:
        proxy_list = model.module.get_test_subnets()
    else:
        proxy_list = target_subnets

    if os.environ.get("ISTP_VIZ_NET_CMP"):
        proxy_list = _istp_viz_net_cmp_pool
        if not proxy_list:
            import pickle

            with open(_istp_viz_net_cmp_pool_path, "rb") as f:
                proxy_list = pickle.load(f)

    # Test all subnets while blocking logger.info by setting logger level to ERROR
    logger.setLevel(logging.ERROR)
    input_flops = torch.randn(fp_size).cuda()
    model.module.reset_running_subnet()
    max_flops, max_paras = thop.profile(model.module, inputs=(input_flops,), report_missing=True)
    result = {}
    for proxy in proxy_list:
        model.module.set_running_subnet(proxy)
        is_transformer = (
            "vit" in cfg.model or "swin" in cfg.model or "pit" in cfg.model or "t2t" in cfg.model or "cait" in cfg.model
        )
        set_running_statistics(model.module, cfg.rt_train_loader) if cfg.reset_bn and not is_transformer else None
        # FIXME: calculate the exact parameters after both depth and width pruning.
        # FIXME: `thop` does not calculate the parameters of the top-level module.
        with model.module._get_param_stat():
            flops, _ = thop.profile(model.module, inputs=(input_flops,), verbose=False)
            paras, _ = model.module._param_stat
        prec1, prec5 = validate(epoch=0, rt_model=model.module)
        if cfg.msk_config.iterative_pruning:
            if cfg.msk_config.ip_dw:
                if os.environ.get("ISTP_VIZ_NET_SEARCH"):
                    _istp_viz_net_search_width_to_print = (
                        "<"
                        + " ".join(
                            "{cur_num}/{max_num}".format(
                                cur_num=(ch_nums := model.module._subnet_sampler._get_ch_nums(gp, i, proxy[0]))[
                                    base
                                ].item(),
                                max_num=ch_nums[-1].item(),
                            )
                            for i, (base, gp) in enumerate(zip(model.module._base_subnet, model.module._dep_groups))
                        )
                        + ">"
                    )
                    proxy = (proxy[0], _istp_viz_net_search_width_to_print)
                elif os.environ.get("ISTP_VIZ_NET_CMP"):
                    _istp_viz_net_cmp_width_to_print = (
                        "<"
                        + " ".join(
                            "{cur_num}/{max_num}".format(
                                cur_num=base.item(),
                                max_num=model.module._subnet_sampler._get_ch_nums(gp, i, proxy[0])[-1].item(),
                            )
                            for i, (base, gp) in enumerate(zip(proxy[1], model.module._dep_groups))
                        )
                        + ">"
                    )
                    proxy = (proxy[0], _istp_viz_net_cmp_width_to_print)
                else:
                    proxy = (proxy[0], str(model.module._cur_subnet))
            else:
                proxy = model.module._cur_subnet
        with SmarterAppend(os.path.join(cfg.log_dir, "test_all.txt")) as myfile:
            myfile.write(
                "Subnet:{}\tFLOPs:{:.3f}G({:.2f}%)\tParams:{:.3f}M({:.2f}%)\tAcc:{}\n".format(
                    proxy,
                    flops / 1e9,
                    flops / max_flops * 100,
                    paras / 1e6,
                    paras / max_paras * 100,
                    prec1,
                )
            )
        result[str(proxy)] = {"acc1": prec1}
    model.module.reset_running_subnet()
    logger.setLevel(logging.INFO)

    # Save the result for further analysis
    if cfg.local_rank == 0:
        torch.save(result, os.path.join(cfg.log_dir, "test_all.tar"))

    logger.info("Finish testing all subnets!")


# As training involves a lot of validation,
# the loading of checkpoint is controlled by an argument named as `use_external_checkpoint`.
# `use_external_checkpoint` is set to `False` by default
def validate(**kwargs):
    with Config.suppress_warn():
        cfg.rt_mode = "val"

    # Fetch various objects used for validation
    epoch = kwargs.get("epoch", -1)
    tag = kwargs.get("tag", "Main")
    use_external_checkpoint = kwargs.get("use_external_checkpoint", False)
    default_ckpt_candidates = kwargs.get(
        "default_ckpt_candidates",
        ("model_best_hard.pth.tar", "model_best.pth.tar", "checkpoint.pth.tar"),
    )
    if cfg.default_checkpoint is not None:
        default_ckpt_candidates = (cfg.default_checkpoint + ".pth.tar",) + default_ckpt_candidates
    model = cfg.rt_model
    val_loader = cfg.rt_val_loader
    criterion = cfg.rt_criterion
    logger = cfg.rt_logger

    # Only load checkpoint if a checkpoint path is provided via kwargs
    if use_external_checkpoint:
        # Load from `checkpoint` argument,
        # then try to load from `cfg.checkpoint`,
        # finally, try to load from `model_best.pth.tar` under `cfg.log_dir`
        checkpoint = cfg.checkpoint
        checkpoint = (
            next(
                filter(
                    os.path.exists,
                    (os.path.join(cfg.log_dir, cand) for cand in default_ckpt_candidates),
                )
            )
            if checkpoint is None
            else checkpoint
        )
        try:
            load_checkpoint(pretrained=checkpoint, resume=False, auto_resume=False)
        except Exception:
            raise ValueError("Something went wrong with the checkpoint: {}".format(checkpoint))

    # Set up meters
    batch_time = AverageMeter()
    losses = AverageMeter()
    top1 = AverageMeter()
    top5 = AverageMeter()

    # Switch to eval mode
    model.eval()

    # Validation epoch loop
    end = time.time()
    for i, (images, target) in enumerate(val_loader):
        target = target.cuda(non_blocking=True)
        images = images.cuda(non_blocking=True)

        # Compute output
        with torch.no_grad():
            output = model(images)

        # Measure accuracy and record loss
        loss = criterion(output, target)
        losses.update(loss.data.item(), images.size(0))

        prec1, prec5 = accuracy(output=output.data, target=target, topk=(1, 5))
        top1.update(prec1.item(), images.size(0))
        top5.update(prec5.item(), images.size(0))

        # Measure elapsed time
        batch_time.update(time.time() - end)
        end = time.time()

        # Print log info
        if i % cfg.print_freq == 0:
            logger.info(
                "Test (on val set) {tag}: [{0}/{1}][{2}/{3}]\t"
                "Time {batch_time.val:.3f} ({batch_time.avg:.3f})\t"
                "Loss {loss.val:.4f} ({loss.avg:.4f})\t"
                "Top 1-acc {top1.val:.4f} ({top1.avg:.4f})\t"
                "Top 5-acc {top5.val:.4f} ({top5.avg:.4f})".format(
                    epoch,
                    cfg.epochs,
                    i,
                    len(val_loader),
                    batch_time=batch_time,
                    loss=losses,
                    top1=top1,
                    top5=top5,
                    tag=tag,
                )
            )

    # Reduce to average across all processes
    losses.gather_metrics()
    top1.gather_metrics()
    top5.gather_metrics()

    # Print final results
    logger.info(
        "* Epoch: [{0}/{1}]\tTop 1-acc {top1.avg:.3f}\tTop 5-acc {top5.avg:.3f}\tTest Loss {loss.avg:.3f}".format(
            epoch, cfg.epochs, top1=top1, top5=top5, loss=losses
        )
    )

    return top1.avg, top5.avg


def train(**kwargs):
    logger = cfg.rt_logger
    model = cfg.rt_model
    train_epoch = globals()[cfg.train_way]

    cur_states = load_checkpoint(**kwargs)
    if cur_states is not None:
        assert len(cur_states) == 4, "Something went wrong when loading the checkpoint!"
        start_epoch, best_prec1, best_prec5, tag = cur_states
    else:
        start_epoch, best_prec1, best_prec5, tag = 0, 0, 0, ""

    CheckpointSaver.load(best_prec1, best_prec5, tag)

    # Training loop
    total_train_time = [0]  # A list to avoid value missing
    for epoch in range(start_epoch, cfg.epochs):
        if epoch == cfg.debug_fast_test[1]:
            break

        with Config.suppress_warn():
            cfg.rt_epoch = epoch

        # Train for one epoch, reset bn if necessary, then validate
        train_epoch(epoch=epoch, total_train_time=total_train_time)
        is_transformer = (
            "vit" in cfg.model or "swin" in cfg.model or "pit" in cfg.model or "t2t" in cfg.model or "cait" in cfg.model
        )
        set_running_statistics(model, cfg.rt_train_loader) if cfg.reset_bn and not is_transformer else None
        prec1, prec5 = validate(epoch=epoch)

        # Test subnets during training if necessary
        if cfg.test_subnets and epoch >= cfg.st_warmup_epochs:
            with isolate_random(cfg):
                for subnet, tag, to_save in model.module.get_test_subnets(with_meta=True):
                    if to_save:
                        model.module.set_running_subnet(subnet)
                        set_running_statistics(
                            model, cfg.rt_train_loader
                        ) if cfg.reset_bn and not is_transformer else None
                        subnet_prec1, subnet_prec5 = validate(epoch=epoch, tag=tag)
                        CheckpointSaver.save(subnet_prec1, subnet_prec5, epoch, tag=tag)
                model.module.reset_running_subnet()

        CheckpointSaver.save(prec1, prec5, epoch)

        with SmarterAppend(os.path.join(cfg.log_dir, "time.txt")) as myfile:
            myfile.write("Epoch:{} total time:{}\n".format(epoch, total_train_time[0]))

    logger.info("Best accuracy: Top1:{} Top5:{}".format(*CheckpointSaver.get()))
    if cfg.test_subnets and cfg.rt_epoch >= cfg.st_warmup_epochs:
        for _, tag, to_save in model.module.get_test_subnets(with_meta=True):
            if to_save:
                logger.info("Best accuracy for {} subnet: Top1:{} Top5:{}".format(tag, *CheckpointSaver.get(tag=tag)))


def debug(**kwargs):
    print("OK")


""" For most of the cases, we do not need to modify the following code, 
    which refers to the initialization of the program """


@record
def main(**kwargs):
    if not torch.distributed.is_torchelastic_launched():
        raise RuntimeError(
            "This script is supposed to be launched by torchelastic! Please use `torchrun` to launch it."
        )

    # Suppress warning on ranks other than 0
    warnings.warn = local_rank_zero_only(warnings.warn)

    # Remove randomness and update the seed of our configuration
    data_seed_gen = remove_randomness()

    # Set logging and save the configuration for reproducibility
    cur_cmd = set_dir_and_save_config()
    cfg.rt_logger, cfg.rt_tb_logger = setup_logger()
    cfg.rt_logger.info(cur_cmd)

    # Get dataloaders (with distributed sampler or not)
    train_dataset, val_dataset = REGISTRY.get(cfg.dataset)()
    extra_tl_args = (
        {
            "sampler": DistributedSampler(
                train_dataset,
                shuffle=True,
                # TakeNote: Really important to make sure that the training set is split correctly among all processes.
                seed=cfg.original_cfg.seed,
            )
        }
        if cfg.is_ddp
        else {"shuffle": True}
    )
    # TODO: Uneven batch size for validation
    extra_vl_args = (
        {
            "sampler": DistributedSampler(
                val_dataset,
                shuffle=False,
            )
        }
        if cfg.is_ddp
        else {"shuffle": False}
    )
    cfg.rt_train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        num_workers=cfg.workers,
        pin_memory=cfg.pin_memory,
        generator=data_seed_gen,
        **extra_tl_args,
    )
    # TODO: DDP VIT uncompatability
    is_trasnformer = (
        "vit" in cfg.model
        or "swin" in cfg.model
        or "pit" in cfg.model
        or "t2t" in cfg.model
        or "cait" in cfg.model
        or "bnit" in cfg.model
    )
    if is_trasnformer:
        assert not cfg.is_ddp
        cfg.rt_train_loader = DataLoader(
            train_dataset,
            num_workers=cfg.workers,
            pin_memory=cfg.pin_memory,
            generator=data_seed_gen,
            batch_sampler=RASampler(len(train_dataset), cfg.batch_size, 1, 3, shuffle=True, drop_last=True),
        )
    cfg.rt_val_loader = DataLoader(
        val_dataset,
        batch_size=cfg.batch_size if cfg.val_batch_size is None else cfg.val_batch_size,
        num_workers=cfg.workers,
        pin_memory=cfg.pin_memory,
        **extra_vl_args,
    )

    # Get model and turn to (distributed) data parallel.
    raw_model = REGISTRY.get(cfg.model)().cuda()
    if cfg.is_ddp:
        cfg.rt_model = DistributedDataParallel(
            raw_model,
            device_ids=[
                cfg.device,
            ],
            output_device=cfg.device,
            find_unused_parameters=True,
            broadcast_buffers=False,
        )
    else:
        cfg.rt_model = torch.nn.DataParallel(
            raw_model,
            device_ids=[
                cfg.device,
            ],
            output_device=cfg.device,
        )

    # Get the number of model parameters and buffer parameters
    cfg.rt_logger.info(
        "Number of model parameters: {}".format(sum([p.data.nelement() for p in cfg.rt_model.parameters()]))
    )
    cfg.rt_logger.info(
        "Number of model buffer parameters: {}".format(sum([p.data.nelement() for p in cfg.rt_model.buffers()]))
    )

    # Define loss function (criterion) and optimizer
    if cfg.label_smoothing != 0:
        cfg.rt_criterion = functools.partial(cross_entropy_with_label_smoothing, label_smoothing=cfg.label_smoothing)
    else:
        cfg.rt_criterion = nn.CrossEntropyLoss().cuda()

    # Set the gap metric
    match cfg.msk_config.gap_metric:
        case "dis":
            pass
        case "l1":
            torch.nn.KLDivLoss = L1GapMetric
        case "l2":
            torch.nn.KLDivLoss = L2GapMetric
        case _:
            raise NotImplementedError

    # Get optimizer and scheduler
    if hasattr(cfg.rt_model.module, "optim_setup_hook"):
        cfg.rt_optimizer, cfg.rt_lr_scheduler = cfg.rt_model.module.optim_setup_hook(*get_optimizer_and_scheduler())
    else:
        cfg.rt_optimizer, cfg.rt_lr_scheduler = get_optimizer_and_scheduler()

    # Start training or other stuffs if necessary
    _kwargs = parse_from_task()
    for task, task_kwargs in _kwargs.items():
        exec(f"{task}(**task_kwargs)")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        import traceback

        traceback.print_exc()
    finally:
        from run_exp import main

        if os.environ.get("RUN_POST", ""):
            main()
