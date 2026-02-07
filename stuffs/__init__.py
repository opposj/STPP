from .__utils__ import (
    PlaceHolder,
    Registry,
    SmartConfig,
    TempVariable,
    _import_all_modules,
    all_gather_one_object,
    all_reduce_avg,
    broadcast_one_object,
    broadcast_tensor,
    gather_one_object,
    isolate_random,
)

__all__ = [
    "REGISTRY",
    "SmartConfig",
    "TempVariable",
    "PlaceHolder",
    "isolate_random",
    "broadcast_one_object",
    "broadcast_tensor",
    "all_reduce_avg",
    "gather_one_object",
    "all_gather_one_object",
]


REGISTRY = Registry("STUFF")

mdl = _import_all_modules("stuffs.models", globals(), [], return_module=True)
mdl.update(_import_all_modules("stuffs.datasets", globals(), [], return_module=True))

[REGISTRY.register(_v) for _v in mdl.values()]
