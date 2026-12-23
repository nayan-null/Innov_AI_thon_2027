"""Importing this package registers every family in `puzzles.core.FAMILIES`.

Each module in this folder registers itself when imported, and they are
imported in name order, so adding a family means adding a file and nothing
else. Name order keeps the registry the same whatever the filesystem does.
"""

import importlib
import pkgutil

__all__ = []

for _found in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
    if not _found.name.startswith("_"):
        importlib.import_module(f"{__name__}.{_found.name}")
        __all__.append(_found.name)
