"""When a puzzle has enough samples, and which sample wins."""

from collections import Counter

from evalkit.answers import extract_answer, normalise

_AGREEMENT = 3


def _answer(text: str) -> str:
    """The sample's normalised answer; "" if it is unanswered."""
    answer = extract_answer(text)
    return "" if answer is None else normalise(answer)


def settled(outputs: list[str]) -> bool:
    """True if at least three samples share one answer."""
    counts = Counter(a for a in map(_answer, outputs) if a)
    return any(n >= _AGREEMENT for n in counts.values())


def pick(outputs: list[str]) -> int:
    """Index of the first sample with the plurality answer; 0 if none answered.

    Ties go to the answer seen first.
    """
    answers = [_answer(text) for text in outputs]
    counts = Counter(a for a in answers if a)
    if not counts:
        return 0
    return answers.index(max(counts, key=counts.get))
