"""Print generated puzzles to read by hand.

    python -m puzzles.show --family ranking --level 5 --n 10

Each item is printed with its prompt, its trace and the answer the independent
solver finds, so that English and `check` can be compared by eye.
"""

import argparse
import random

from puzzles.core import FAMILIES, n_tokens
from puzzles.families import ranking, seating  # noqa: F401  -- fills the registry


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--family", required=True, choices=sorted(FAMILIES))
    parser.add_argument("--level", type=int, required=True)
    parser.add_argument("--n", type=int, default=10, help="how many to print")
    parser.add_argument("--seed", type=int, default=0, help="the first seed")
    parser.add_argument("--style", default=None, help="default: every style in turn")
    args = parser.parse_args(argv)

    family = FAMILIES[args.family]
    for number in range(args.n):
        seed = args.seed + number
        style = args.style or family.styles[number % len(family.styles)]
        puzzle = family.generate(random.Random(seed), args.level, style)
        solved = family.solve(puzzle.facts)
        mark = "ok" if solved == {puzzle.answer} else f"MISMATCH {sorted(solved)}"
        print(f"=== {args.family} level {args.level} seed {seed} style {style} ===")
        print(puzzle.prompt)
        print("--- trace---")
        print(puzzle.trace)
        print(f"--- answer {puzzle.answer!r} solver {mark}, {n_tokens(puzzle.trace)} tokens")
        print()


if __name__ == "__main__":
    main()
