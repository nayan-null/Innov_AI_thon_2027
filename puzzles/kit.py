"""Read the organisers' starter-kit data as training rows.

The kit's `train.jsonl` is 50,000 worked solutions over the eight given
families at difficulty 1-3. That is the real distribution and the real wording,
which no generator of ours can imitate exactly, so it is the best material there
is for the `seen` part of the score. It stops at difficulty 3, so everything
harder still has to come from our own generators.

    from puzzles.kit import load_kit
    rows = load_kit(Path("data/kit/train.jsonl"), per_family=3000)
"""

import json
import random
from collections import Counter
from pathlib import Path

from puzzles.core import MAX_TRACE_TOKENS, n_tokens

# How the kit names the fields we need. Passed in so a change of format is a
# change of argument, not of code.
FIELDS = {
    "id": "id",
    "family": "family",
    "level": "difficulty",
    "prompt": "question",
    "trace": "solution",
    "answer": "answer",
}
ROW_FIELDS = ("family", "level", "prompt", "trace", "answer")


def read_kit(path: Path) -> list[dict]:
    with open(path, encoding="utf-8-sig") as f:
        return [json.loads(line) for line in f if line.strip()]


def as_row(raw: dict, fields: dict[str, str]) -> dict:
    """One kit record in our training-row format.

    Raises KeyError naming the field that is missing and listing what the
    record does have, rather than training on a blank.
    """
    row = {}
    for ours, theirs in fields.items():
        if ours == "id":
            continue
        if theirs not in raw:
            raise KeyError(
                f"the kit row has no {theirs!r} field (for {ours!r}); "
                f"it has {sorted(raw)}"
            )
        row[ours] = raw[theirs]
    return row


def load_kit(
    path: Path,
    fields: dict[str, str] | None = None,
    difficulties=None,
    per_family: int | None = None,
    seed: int = 0,
) -> tuple[list[dict], dict]:
    """Kit rows as training rows, with a report of what was kept and dropped.

    `per_family` takes a seeded sample from each family, so a smaller mix keeps
    the kit's own balance. Rows whose solution does not end in its answer, or
    whose trace is longer than a trace of ours may be, are dropped and counted:
    the trainer refuses the first kind, and the second would teach a length we
    never asked our own generators to produce.
    """
    fields = fields or FIELDS
    report = {"read": 0, "dropped_bad_ending": 0, "dropped_too_long": 0, "kept": 0}
    by_family: dict[str, list[dict]] = {}
    for raw in read_kit(path):
        report["read"] += 1
        row = as_row(raw, fields)
        if difficulties is not None and row["level"] not in difficulties:
            continue
        row["trace"] = row["trace"].rstrip()
        if not row["trace"].endswith(f"ANSWER: {row['answer']}"):
            report["dropped_bad_ending"] += 1
            continue
        if n_tokens(row["trace"]) > MAX_TRACE_TOKENS:
            report["dropped_too_long"] += 1
            continue
        by_family.setdefault(row["family"], []).append(row)

    rows = []
    for family in sorted(by_family):
        found = by_family[family]
        if per_family is not None and len(found) > per_family:
            found = random.Random(seed + len(family)).sample(found, per_family)
            found.sort(key=lambda row: (row["level"], row["prompt"]))
        rows += found
    report["kept"] = len(rows)
    report["per_family"] = dict(Counter(row["family"] for row in rows))
    report["per_level"] = dict(sorted(Counter(row["level"] for row in rows).items()))
    return rows, report
