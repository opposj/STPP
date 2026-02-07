import glob
import warnings
from os.path import basename, dirname, join

from ..__utils__ import _import_all_modules

__all__ = []


# Find all .py modules under the current directory recursively
modules = glob.glob(join(dirname(__file__), "*.py"))
[
    _import_all_modules(f"stuffs.datasets.{basename(f)[:-3]}", globals(), __all__)
    for f in modules
    if (not f.endswith("__init__.py") and not f.endswith("__utils__.py"))
]

# Find all python directory modules
modules = glob.glob(join(dirname(__file__), "*", "__init__.py"))
if len(modules) > 0:
    warnings.warn(
        f"Found python directory modules under {dirname(__file__)}. "
        "Please make sure you know how to handle their __init__.py correctly."
    )
[_import_all_modules(f"stuffs.datasets.{basename(dirname(f))}", globals(), __all__) for f in modules]
