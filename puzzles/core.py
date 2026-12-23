"""What every puzzle family produces, and the registry that collects them."""

import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

MAX_TRACE_TOKENS = 800
TOKENIZER = "Qwen/Qwen3-1.7B"

# Shared name pool, so a family never has to invent its own.
NAMES = (
    "Aarav", "Aditi", "Advait", "Akash", "Amara", "Ananya", "Aniket", "Anjali",
    "Arjun", "Aryan", "Asha", "Bhavna", "Chaitra", "Chetan", "Darsh", "Deepa",
    "Devika", "Dhruv", "Divya", "Esha", "Farhan", "Gaurav", "Gayatri", "Harsh",
    "Hemant", "Indira", "Ishaan", "Ishita", "Jatin", "Kabir", "Kalpana", "Kavya",
    "Keshav", "Kiran", "Lakshmi", "Lalit", "Madhu", "Mahesh", "Manav", "Meera",
    "Mohit", "Naina", "Nikhil", "Nisha", "Omkar", "Pallavi", "Parth", "Pooja",
    "Pranav", "Priya", "Rahul", "Rajeev", "Rekha", "Rhea", "Ritika", "Rohan",
    "Sahil", "Sanjay", "Sarika", "Shreya", "Siddharth", "Simran", "Sneha", "Suresh",
    "Tanvi", "Tarun", "Uday", "Usha", "Varun", "Vedant", "Vikram", "Yash",
)


class NeedsSplit(Exception):
    """Filtering and flat case-splitting were not enough; regenerate the puzzle.

    Defined here rather than in `csp`, which raises it, because answering it is
    the generator's job. `puzzles.csp` re-exports it.
    """


@dataclass(frozen=True)
class Puzzle:
    """One generated item: the question, its answer, and a worked solution."""

    family: str
    level: int
    prompt: str
    answer: str
    trace: str
    style: str
    facts: dict


class Family(Protocol):
    name: str
    levels: range
    styles: tuple[str, ...]

    def generate(self, rng: random.Random, level: int, style: str) -> Puzzle: ...

    def solve(self, facts: dict) -> set[str]:
        """Every answer consistent with `facts`, found without `generate`."""
        ...


class Generator:
    """The shared half of `generate`, for families that use the CSP machinery.

    A subclass draws `facts`, writes the prompt and the trace, and solves from
    `facts` alone; this keeps every promise the contract test checks: one
    answer, every style short enough, and the same puzzle for the same seed.
    """

    name: str
    levels: range
    styles: tuple[str, ...]
    attempts: int = 80

    def generate(self, rng: random.Random, level: int, style: str) -> Puzzle:
        if level not in self.levels:
            raise ValueError(f"{self.name}: level {level} is outside {self.levels}")
        if style not in self.styles:
            raise ValueError(f"{self.name}: unknown style {style!r}")
        for _ in range(self.attempts):
            facts = self._draw(rng, level)
            if facts is None:
                continue
            answers = self.solve(facts)
            if len(answers) != 1:
                continue
            try:
                traces = {each: self._trace(facts, each) for each in self.styles}
            except NeedsSplit:
                continue
            if any(n_tokens(trace) > MAX_TRACE_TOKENS for trace in traces.values()):
                continue
            (answer,) = answers
            self._agrees(traces, answer, level)
            return Puzzle(
                family=self.name,
                level=level,
                prompt=self._prompt(facts),
                answer=answer,
                trace=traces[style],
                style=style,
                facts=facts,
            )
        raise RuntimeError(
            f"{self.name}: no level-{level} puzzle in {self.attempts} attempts"
        )

    def _agrees(self, traces: dict, answer: str, level: int) -> None:
        """Check each trace ends in the answer the independent solver found.

        The answer comes from `solve` and the trace's last line comes from the
        tracer; nothing else compares the two. A family whose write-up disagreed
        with its own solver would otherwise ship tens of thousands of rows whose
        reasoning ends somewhere other than the label, which is the one defect
        that would teach the model to contradict itself.
        """
        from evalkit.score import is_correct

        for style, trace in traces.items():
            if trace.count("ANSWER:") != 1 or not is_correct(trace, answer):
                raise ValueError(
                    f"{self.name}: the {style} trace at level {level} does not end in "
                    f"the answer {answer!r} that solve() found"
                )

    def _draw(self, rng: random.Random, level: int) -> dict | None:
        """Facts for one candidate puzzle, or None if the draw was degenerate."""
        raise NotImplementedError

    def _prompt(self, facts: dict) -> str:
        raise NotImplementedError

    def _trace(self, facts: dict, style: str) -> str:
        raise NotImplementedError

    def solve(self, facts: dict) -> set[str]:
        raise NotImplementedError


FAMILIES: dict[str, Family] = {}


def register(cls):
    """Put one instance of a family class into FAMILIES, keyed by its name."""
    family = cls()
    if family.name in FAMILIES:
        raise ValueError(f"family {family.name!r} is already registered")
    FAMILIES[family.name] = family
    return cls


def same_except_trace_and_style(a: Puzzle, b: Puzzle) -> bool:
    """True if two puzzles differ only in how the solution is written up."""
    fields = (a.family, a.level, a.prompt, a.answer, a.facts)
    return fields == (b.family, b.level, b.prompt, b.answer, b.facts)


@lru_cache(maxsize=1)
def _tokenizer():
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(TOKENIZER, local_files_only=True)
    except OSError:
        return AutoTokenizer.from_pretrained(TOKENIZER)


def n_tokens(text: str) -> int:
    """Length of `text` in tokens of the model we fine-tune."""
    return len(_tokenizer().encode(text, add_special_tokens=False))


def ordinal(n: int) -> str:
    if 10 <= n % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def interleaved(rng: random.Random, groups: list[list]) -> list:
    """One pool out of several, taking turns.

    A flat shuffle would let the largest group crowd out the rest: there are
    many more "k-th to the left" clues than "sits at an end" ones, and a prompt
    built of one clue type teaches the model only that type.
    """
    for group in groups:
        rng.shuffle(group)
    order = list(range(len(groups)))
    rng.shuffle(order)
    pool = []
    for turn in range(max((len(group) for group in groups), default=0)):
        pool += [groups[index][turn] for index in order if turn < len(groups[index])]
    return pool


def or_list(items) -> str:
    return _joined(items, "or")


def and_list(items) -> str:
    return _joined(items, "and")


def _joined(items, word: str) -> str:
    items = [str(item) for item in items]
    if not items:
        return "nothing"
    if len(items) == 1:
        return items[0]
    return f"{', '.join(items[:-1])} {word} {items[-1]}"
