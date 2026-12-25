"""Assemble the training set and the local evaluation proxies from the generators.

    python -m puzzles.build --config configs/mixed.json --out data/mixed.jsonl.gz
    python -m puzzles.build --proxies --config configs/mixed.json \\
        --exclude data/mixed.jsonl.gz --out data/proxies

A config names the families to train on, the levels to draw from and how many
rows in total; the rows are split evenly between the families. Level 6 is never
trained on: it is the harder proxy. Proxy items come from seed ranges disjoint
from the training ones, and every build is checked for prompts shared between a
training row and a proxy item.

The `seen` proxy is our own generators at levels 1-3; the kit's `dev.jsonl`
measures the organisers' wording separately.
"""

import argparse
import gzip
import json
import random
import re
from pathlib import Path

from puzzles.core import FAMILIES, NAMES, n_tokens
import puzzles.families  # noqa: F401  -- importing registers every family

# Disjoint seed ranges, so a proxy item is never the training row of the same
# seed. Collisions across ranges are still deduplicated.
TRAIN_SEEDS = 0
SEEN_SEEDS = 1_000_000
HARDER_SEEDS = 2_000_000
UNSEEN_SEEDS = 3_000_000

HARDER_LEVEL = 6
SEEN_LEVELS = (1, 2, 3)
PROXY_PER_FAMILY = 50
SEEN_PER_FAMILY = 50
# The trainer refuses a longer row; traces are capped well below this.
MAX_ROW_TOKENS = 2048
ROW_FIELDS = ("family", "level", "prompt", "trace", "answer")

# Trace-length budget, checked on the built files before any GPU run.
TRACE_MEDIAN = 350
TRACE_P90 = 600
TRACE_MAX = 800

_NAME = re.compile("|".join(sorted(NAMES, key=len, reverse=True)))
# Sentence punctuation only: operators such as > and = carry meaning here.
_PUNCTUATION = re.compile(r"[.,;:!?'\"()\[\]]")


def fingerprint(prompt: str) -> str:
    """What makes two prompts the same puzzle.

    Names are replaced by placeholders numbered by first appearance, so the same
    puzzle with different people counts once. Numbers are kept: masking them
    would make every row of a numeric family look like a duplicate.
    """
    seen: dict[str, str] = {}

    def placeholder(match):
        return seen.setdefault(match[0], f"<{len(seen)}>")

    text = _NAME.sub(placeholder, prompt)
    return " ".join(_PUNCTUATION.sub(" ", text.lower()).split())


def row_of(puzzle) -> dict:
    return {
        "family": puzzle.family,
        "level": puzzle.level,
        "prompt": puzzle.prompt,
        "trace": puzzle.trace,
        "answer": puzzle.answer,
    }


def draw(family: str, count: int, levels, styles, first_seed: int,
         taken: set[str] | None = None) -> list[dict]:
    """`count` rows from one family, cycling through the levels and styles.

    Duplicates are skipped and replaced, so the count is met exactly. Raises if
    the family cannot produce that many distinct puzzles.
    """
    generator = FAMILIES[family]
    levels = [level for level in levels if level in generator.levels]
    styles = [style for style in (styles or generator.styles) if style in generator.styles]
    if not levels or not styles:
        raise ValueError(f"{family} has none of those levels or styles")
    taken = set() if taken is None else taken
    rows, seed, attempts = [], first_seed, 0
    while len(rows) < count:
        if attempts > 20 * count + 200:
            raise ValueError(f"{family}: only {len(rows)} distinct puzzles of {count}")
        level = levels[len(rows) % len(levels)]
        style = styles[(len(rows) + seed) % len(styles)]
        puzzle = generator.generate(random.Random(seed), level, style)
        seed += 1
        attempts += 1
        mark = fingerprint(puzzle.prompt)
        if mark in taken or n_tokens(puzzle.trace) > MAX_ROW_TOKENS:
            continue
        taken.add(mark)
        rows.append(row_of(puzzle))
    return rows


def _group(spec: dict, taken: set[str], seed_base: int) -> list[dict]:
    """One block of generated rows, split evenly between the block's families."""
    families = sorted(spec["families"])
    if HARDER_LEVEL in spec["levels"]:
        raise ValueError(f"level {HARDER_LEVEL} is the harder proxy and is never trained on")
    for name in families:
        if name not in FAMILIES:
            raise KeyError(f"no family {name!r}; registered: {sorted(FAMILIES)}")
    share, extra = divmod(spec["rows"], len(families))
    rows = []
    for number, name in enumerate(families):
        # The remainder goes to the first families, so the counts differ by at
        # most one row between families.
        count = share + (1 if number < extra else 0)
        rows += draw(
            name, count, spec["levels"], spec.get("styles"),
            seed_base + number * 1_000, taken,
        )
    return rows


def build(config: dict) -> list[dict]:
    """The training rows of one config.

    Three sources, any of which may be left out: the organisers' kit, which is
    the real wording at the difficulties it covers; `groups` of generated rows,
    each with its own families and levels, which is the only source above those
    difficulties and outside those families; and the older single-group form,
    kept so existing configs still build.
    """
    taken: set[str] = set()
    rows: list[dict] = []
    seed_base = config.get("seed_base", TRAIN_SEEDS)

    if "kit" in config:
        from puzzles.kit import load_kit

        spec = config["kit"]
        kit_rows, report = load_kit(
            Path(spec["path"]),
            difficulties=spec.get("difficulties"),
            per_family=spec.get("per_family"),
            seed=spec.get("seed", 0),
        )
        print(f"kit: {report['kept']} rows of {report['read']}, "
              f"{report['dropped_bad_ending']} not ending in their answer, "
              f"{report['dropped_too_long']} too long")
        for row in kit_rows:
            mark = fingerprint(row["prompt"])
            if mark not in taken:
                taken.add(mark)
                rows.append(row)

    for number, spec in enumerate(config.get("groups", [])):
        rows += _group(spec, taken, seed_base + 100_000 * (number + 1))

    if "families" in config:
        rows += _group(config, taken, seed_base)
    return rows


def proxies(trained: list[str], held_out: list[str],
            exclude: set[str] | None = None) -> dict[str, list[dict]]:
    """The local stand-ins for the three terms of the competition's objective.

    `seen` imitates the given data, `harder` is level 6 of the families trained
    on, and `unseen` is whole families never trained on. Each draws from its own
    seed range, but that is not enough on its own: two seeds can still draw the
    same puzzle with different people. Pass `exclude`, the fingerprints of the
    training rows, so a proxy item is never something the model was taught.
    """
    out = {}
    taken: set[str] = set(exclude or ())
    out["seen"] = [
        row for number, name in enumerate(sorted(trained))
        for row in draw(name, SEEN_PER_FAMILY, SEEN_LEVELS, None,
                        SEEN_SEEDS + number * 1_000, taken)
    ]
    out["harder"] = [
        row for number, name in enumerate(sorted(trained))
        for row in draw(name, PROXY_PER_FAMILY, (HARDER_LEVEL,), None,
                        HARDER_SEEDS + number * 1_000, taken)
    ]
    out["unseen"] = [
        row for number, name in enumerate(sorted(held_out))
        for row in draw(name, PROXY_PER_FAMILY, (1, 2, 3, 4, 5), None,
                        UNSEEN_SEEDS + number * 1_000, taken)
    ]
    return out


def fingerprints(rows: list[dict]) -> set[str]:
    return {fingerprint(row["prompt"]) for row in rows}


def read_rows(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def trained_families(config: dict) -> list[str]:
    """Which of our own families a config trains on.

    Taken from the config rather than the registry: a held-out family is
    registered too, and defaulting to everything would have put it in the seen
    and harder proxies as well as the unseen one.
    """
    names: list[str] = []
    for spec in config.get("groups", []):
        names += spec["families"]
    names += config.get("families", [])
    held_out = set(config.get("held_out", []))
    return sorted({name for name in names if name not in held_out})


def leaks(rows: list[dict], proxy: list[dict]) -> list[str]:
    """Prompts that appear both in training and in a proxy."""
    return sorted(fingerprints(proxy) & fingerprints(rows))


def trace_budget(rows: list[dict]) -> dict:
    lengths = sorted(n_tokens(row["trace"]) for row in rows)
    return {
        "median": lengths[len(lengths) // 2],
        "p90": lengths[int(len(lengths) * 0.9)],
        "max": lengths[-1],
        "rows": len(lengths),
    }


def within_budget(summary: dict) -> bool:
    return (summary["median"] <= TRACE_MEDIAN and summary["p90"] <= TRACE_P90
            and summary["max"] <= TRACE_MAX)


def write_rows(path: Path, rows: list[dict]) -> Path:
    """Gzip whose bytes depend on the rows alone, so a rebuild can be hashed.

    No timestamp, and no stored filename: handed a path, GzipFile would write
    the name into the header, and the same rows under two names would not match.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    with open(path, "wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as f:
            f.write(body.encode("utf-8"))
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path)
    parser.add_argument("--proxies", action="store_true")
    parser.add_argument("--exclude", type=Path,
                        help="a built training file whose puzzles the proxies must avoid")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.proxies:
        config = json.loads(args.config.read_text()) if args.config else {}
        avoid = fingerprints(read_rows(args.exclude)) if args.exclude else set()
        if args.proxies and not args.exclude:
            print("WARNING: no --exclude, so a proxy item may be a training puzzle")
        made = proxies(trained_families(config), config.get("held_out", []), avoid)
        for name, rows in made.items():
            if rows:
                written = write_rows(args.out / f"{name}.jsonl.gz", rows)
                print(f"{written}: {len(rows)} rows, {trace_budget(rows)}")
        return

    config = json.loads(args.config.read_text())
    rows = build(config)
    summary = trace_budget(rows)
    written = write_rows(args.out, rows)
    print(f"{written}: {len(rows)} rows from {len(set(r['family'] for r in rows))} families")
    print(f"trace tokens: {summary}")
    if not within_budget(summary):
        print(f"WARNING: outside the budget (median {TRACE_MEDIAN}, "
              f"p90 {TRACE_P90}, max {TRACE_MAX})")


if __name__ == "__main__":
    main()
