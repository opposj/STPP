import importlib
import inspect
import random
import warnings
from argparse import Namespace
from contextlib import contextmanager
from functools import wraps
from typing import (
    Any,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Protocol,
    Tuple,
    TypeVar,
    final,
)

import numpy as np
import torch
import torch.distributed as dist
from tabulate import tabulate
from torch import Tensor
from torch.autograd.grad_mode import _DecoratorContextManager
from torch.utils.data import DataLoader

T = TypeVar("T")


# For compatibility with PyTorch 1.x
if "_LRScheduler" in torch.optim.lr_scheduler.__dict__:
    # noinspection PyUnresolvedReferences
    torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler._LRScheduler


class Registry(Iterable[Tuple[str, Any]]):
    """
    Copied from "https://github.com/facebookresearch/fvcore/blob/main/fvcore/common/registry.py"

    The registry that provides name -> object mapping, to support third-party
    users' custom modules.

    To create a registry (e.g. a backbone registry):

    .. code-block:: python

        BACKBONE_REGISTRY = Registry('BACKBONE')

    To register an object:

    .. code-block:: python

        @BACKBONE_REGISTRY.register()
        class MyBackbone():
            ...

    Or:

    .. code-block:: python

        BACKBONE_REGISTRY.register(MyBackbone)
    """

    def __init__(self, name: str) -> None:
        """
        Args:
            name (str): the name of this registry
        """
        self._name: str = name
        self._obj_map: Dict[str, Any] = {}

    def _do_register(self, name: str, obj: Any) -> None:
        assert name not in self._obj_map, "An object named '{}' was already registered in '{}' registry!".format(
            name, self._name
        )
        self._obj_map[name] = obj

    def register(self, obj: Any = None) -> Any:
        """
        Register the given object under the name `obj.__name__`.
        Can be used as either a decorator or not. See docstring of this class for usage.
        """
        if obj is None:
            # used as a decorator
            def deco(func_or_class: Any) -> Any:
                _name = func_or_class.__name__
                self._do_register(_name, func_or_class)
                return func_or_class

            return deco

        # Used as a function call
        name = obj.__name__
        self._do_register(name, obj)

    def get(self, name: str) -> Any:
        ret = self._obj_map.get(name)
        if ret is None:
            raise KeyError("No object named '{}' found in '{}' registry!".format(name, self._name))
        return ret

    def __contains__(self, name: str) -> bool:
        return name in self._obj_map

    def __repr__(self) -> str:
        table_headers = ["Names", "Objects"]
        table = tabulate(self._obj_map.items(), headers=table_headers, tablefmt="fancy_grid")
        return "Registry of {}:\n".format(self._name) + table

    def __iter__(self):
        return iter(self._obj_map.items())

    __str__ = __repr__


class SmartConfig:
    """
    Implementation of a flexible and safe config.

    For getter: If the attribute can be found in the caller's kwargs, return it.
    Otherwise, return the attribute of the object.

    For setter:

    1. If the attribute's name starts with "rt_",
    it is assumed to be a runtime attribute, and is allowed to be set. However, a warning will be raised showing the
    exact location where the attribute is set (not the first time when setting to a `PlaceHolder`).

    2. If the attribute's name does not start with "rt_",
    it is assumed to be a static config attribute, and is not allowed to be set.
    """

    __ori_getter = object.__getattribute__
    __ori_setter = object.__setattr__
    __suppress_warn = False

    @staticmethod
    @final
    def warn_caller_loc(func: Callable[..., Any]):
        """
        This is a decorator that shows the caller's location of the corresponding function in the code.
        """

        @wraps(func)
        def wrapper(*args, **kwargs):
            result = func(*args, **kwargs)

            # For the first assignment to a `PlaceHolder`, we do not warn the caller.
            if SmartConfig.__suppress_warn or (isinstance(result, bool) and result):
                return result

            # Warn after the function is executed, so that the warning message is after any exception message.
            warnings.warn(
                f"Function <{func.__qualname__}> triggered a warning. "
                f"This possibly comes from modifying the `Config` runtime variables, "
                f"or changing the default behavior of the `Config`. Please make sure it is what you want.",
                category=UserWarning,
                stacklevel=3,
            )
            return result

        return wrapper

    def _new_getattribute(self, item):
        # Note that, we assume all the kwargs are passed to the `Config` object as a dict named `kwargs`.
        # Weird things may happen if the caller's kwargs are named as something else.
        # Otherwise, if any exception occurs, we just return the attribute of the object.
        caller_frame = inspect.currentframe().f_back
        caller_kwargs = caller_frame.f_locals.get("kwargs", {})

        return (
            caller_kwargs[item]
            if (isinstance(caller_kwargs, Dict) and item in caller_kwargs)
            else super(SmartConfig, self).__getattribute__(item)
        )

    @warn_caller_loc
    def _new_setattr(self, key, value):
        _has_attr = True
        try:
            _ori_value = super(SmartConfig, self).__getattribute__(key)
            _is_first_assign = isinstance(_ori_value, PlaceHolder)
        except AttributeError:
            _has_attr = False
            _is_first_assign = False

        if not _has_attr or not key.startswith("rt_"):
            raise ValueError(
                f"A new value is assigned to a non-runtime variable `{key}` of the `Config`, "
                f"which is prohibited! If necessary, "
                f"assign customized runtime variables to `rt_tmp_var` of the `Config`."
            )

        super(SmartConfig, self).__setattr__(key, value)

        return _is_first_assign

    @classmethod
    @final
    def bound_kwargs(cls):
        cls.__ori_getter = cls.__getattribute__
        cls.__getattribute__ = cls._new_getattribute

    @classmethod
    @final
    @warn_caller_loc
    def unbound_kwargs(cls):
        cls.__getattribute__ = cls.__ori_getter

    @classmethod
    @final
    def freeze_configs(cls):
        cls.__ori_setter = cls.__setattr__
        cls.__setattr__ = cls._new_setattr

    @classmethod
    @final
    @warn_caller_loc
    def unfreeze_configs(cls):
        cls.__setattr__ = cls.__ori_setter

    @staticmethod
    @final
    @contextmanager
    def suppress_warn():
        SmartConfig.__suppress_warn = True
        yield
        SmartConfig.__suppress_warn = False


class TempVariable(Namespace):
    @SmartConfig.warn_caller_loc
    def __setattr__(self, key, value):
        return super(TempVariable, self).__setattr__(key, value)


class PlaceHolder:
    def __init__(self): ...


def _import_all_modules(name, global_context, all_list: list, return_module=False):
    # Get a handle on the module
    mdl = importlib.import_module(name)

    # Is there an __all__? If so, respect it
    if "__all__" in mdl.__dict__:
        names = mdl.__dict__["__all__"]
    else:
        # Otherwise we import all names that don't begin with _
        names = [x for x in mdl.__dict__ if not x.startswith("_")]

    # Now, drag them in
    fetched = {x: getattr(mdl, x) for x in names}
    global_context.update(fetched)
    all_list.extend(names)

    if return_module:
        return fetched


class _ConfigProtocol(Protocol):
    device: int
    rt_train_loader: DataLoader


class isolate_random(_DecoratorContextManager):
    __cfg: Optional[_ConfigProtocol]
    __device: Optional[int]
    __train_loader: Optional[DataLoader]
    __prev_torch_rng_state: Tensor
    __prev_torch_cuda_rng_state: Tensor
    __prev_torch_data_rng_state: Tensor
    __prev_numpy_rng_state: Any
    __prev_python_rng_state: Tuple[Any, ...]

    def __init__(
        self,
        cfg: Optional[_ConfigProtocol] = None,
        device: Optional[int] = None,
        train_loader: Optional[DataLoader] = None,
    ):
        self.__cfg = cfg
        self.__device = device
        self.__train_loader = train_loader

    def __enter__(self) -> None:
        self.__prev_torch_rng_state = torch.get_rng_state()
        self.__prev_torch_cuda_rng_state = torch.cuda.get_rng_state(self.__device_)
        self.__prev_torch_data_rng_state = self.__train_loader_.generator.get_state()
        self.__prev_numpy_rng_state = np.random.get_state()
        self.__prev_python_rng_state = random.getstate()

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        torch.set_rng_state(self.__prev_torch_rng_state)
        torch.cuda.set_rng_state(self.__prev_torch_cuda_rng_state, self.__device_)
        self.__train_loader_.generator.set_state(self.__prev_torch_data_rng_state)
        np.random.set_state(self.__prev_numpy_rng_state)
        random.setstate(self.__prev_python_rng_state)

    @property
    def __device_(self):
        return self.__device if self.__cfg is None else self.__cfg.device

    @property
    def __train_loader_(self):
        return self.__train_loader if self.__cfg is None else self.__cfg.rt_train_loader

    def clone(self):
        return self.__class__(self.__cfg, self.__device, self.__train_loader)


def broadcast_one_object(obj: T, src=0, is_ddp=True, pg: dist.ProcessGroup = None, is_group_rank=False) -> T:
    """
    Broadcast one object from the source rank to all other ranks in the given process group.
    `src` should be the global rank if `is_group_rank` is False, or the group rank if `is_group_rank` is True.
    """
    if not is_ddp:
        return obj

    if pg is None:
        pg = dist.group.WORLD

    if is_group_rank:
        src = dist.get_global_rank(pg, src)

    obj = [obj]
    dist.broadcast_object_list(obj, src=src, group=pg)

    return obj[0]


def broadcast_tensor(obj: Tensor, src=0, is_ddp=True, pg: dist.ProcessGroup = None, is_group_rank=False) -> Tensor:
    """
    Broadcast a `Tensor` from the source rank to all other ranks in the given process group.
    `src` should be the global rank if `is_group_rank` is False, or the group rank if `is_group_rank` is True.
    """
    if not is_ddp:
        return obj

    if pg is None:
        pg = dist.group.WORLD

    if is_group_rank:
        src = dist.get_global_rank(pg, src)

    dist.broadcast(obj, src=src, group=pg)

    return obj


def all_reduce_avg(obj: Tensor, is_ddp=True, pg: dist.ProcessGroup = None, clone: bool = False) -> Tensor:
    """
    All-reduce a `Tensor` from all ranks in the given process group, and average the results.
    """
    if not is_ddp:
        return obj

    if pg is None:
        pg = dist.group.WORLD

    if clone:
        obj = obj.clone()

    dist.all_reduce(obj, op=dist.ReduceOp.SUM, group=pg)
    obj /= pg.size()

    return obj


def gather_one_object(
    obj: T,
    is_dst: bool,
    dst=0,
    is_ddp=True,
    pg: dist.ProcessGroup = None,
    is_group_rank=False,
) -> List[T]:
    """
    Gather one object from all ranks in the given process group.
    `dst` should be the global rank if `is_group_rank` is False, or the group rank if `is_group_rank` is True.
    """
    if not is_ddp:
        return [obj]

    if pg is None:
        pg = dist.group.WORLD

    if is_group_rank:
        dst = dist.get_global_rank(pg, dst)

    obj_list = [None for _ in range(pg.size())] if is_dst else None
    dist.gather_object(obj, obj_list, dst=dst, group=pg)

    return obj_list


def all_gather_one_object(obj: T, is_ddp=True, pg: dist.ProcessGroup = None) -> List[T]:
    """
    All-gather one object from all ranks in the given process group.
    `dst` should be the global rank if `is_group_rank` is False, or the group rank if `is_group_rank` is True.
    """
    if not is_ddp:
        return [obj]

    if pg is None:
        pg = dist.group.WORLD

    obj_list = [None for _ in range(pg.size())]
    dist.all_gather_object(obj_list, obj, group=pg)

    return obj_list
