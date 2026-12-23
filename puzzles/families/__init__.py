"""Importing this package registers every family in `puzzles.core.FAMILIES`.

Each module registers itself when imported, so a new family is added by writing
the module and naming it here.
"""

from puzzles.families import ranking, seating

__all__ = ["ranking", "seating"]
