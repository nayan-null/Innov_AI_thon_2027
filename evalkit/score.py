"""Family-averaged accuracy and the competition objective."""

from collections import defaultdict
from statistics import fmean

from evalkit.answers import extract_answer, normalise


def is_correct(output: str, gold: str) -> bool:
    answer = extract_answer(output)
    return answer is not None and normalise(answer) == normalise(gold)


def family_accuracy(rows: list[tuple[str, bool]]) -> float:
    """Mean of per-family accuracies, from (family, correct) rows."""
    by_family = defaultdict(list)
    for family, correct in rows:
        by_family[family].append(correct)
    return fmean(fmean(results) for results in by_family.values())


def objective(seen: float, harder: float, unseen: float) -> float:
    return seen**0.3 * harder**0.3 * unseen**0.4
