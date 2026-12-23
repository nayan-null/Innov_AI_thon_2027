"""The contract every registered family must keep, at every level and style."""

import random
import re
from collections import Counter

import pytest

import puzzles.families  # noqa: F401  -- importing fills the registry
from evalkit.score import is_correct
from puzzles.core import (
    FAMILIES,
    MAX_TRACE_TOKENS,
    Generator,
    n_tokens,
    same_except_trace_and_style,
)
from puzzles.csp import EXACT_GIVEAWAY_MAX, answered_by_one_clue
from puzzles.families import ranking, seating

# "Rohan cannot be seat 2: then Rohan has no place left" reads as its own reason.
CIRCULAR = re.compile(r"(\w+) cannot be (.+?): then \1 has no place left")
CASE_SHOWN = re.compile(r"^Case (\d+),", re.M)
CASE_KEPT = re.compile(r"Only case (\d+) survives")
HIDDEN_SINGLE = re.compile(r"^Only \w+ can be |is open to \w+ alone", re.M)

SEEDS = range(40)
SPREAD_SAMPLES = 200
_MAX_SHARE = 0.6


def _cases():
    return [
        (name, level, style)
        for name, fam in sorted(FAMILIES.items())
        for level in fam.levels
        for style in fam.styles
    ]


def _case_id(case):
    return f"{case[0]}-L{case[1]}-{case[2]}"


def test_families_are_registered():
    assert set(FAMILIES) >= {"ranking", "seating"}


@pytest.mark.parametrize("case", _cases(), ids=_case_id)
def test_contract(case):
    name, level, style = case
    fam = FAMILIES[name]
    other_style = next(s for s in fam.styles if s != style)
    for seed in SEEDS:
        p = fam.generate(random.Random(seed), level, style)
        assert p.family == name and p.level == level and p.style == style
        assert fam.solve(p.facts) == {p.answer}
        assert is_correct(p.trace, p.answer)
        assert p.trace.count("ANSWER:") == 1
        assert p.trace.splitlines()[-1].startswith("ANSWER:")
        assert "Answer with" in p.prompt
        assert fam.generate(random.Random(seed), level, style) == p
        assert n_tokens(p.trace) <= MAX_TRACE_TOKENS
        twin = fam.generate(random.Random(seed), level, other_style)
        assert twin.style == other_style and twin.trace != p.trace
        assert same_except_trace_and_style(p, twin)
        assert not CIRCULAR.search(p.trace)
        shown = [int(number) for number in CASE_SHOWN.findall(p.trace)]
        if kept := CASE_KEPT.search(p.trace):
            assert not shown or int(kept[1]) > max(shown)


@pytest.mark.parametrize("name", sorted(FAMILIES), ids=str)
def test_top_level_prompts_are_almost_all_distinct(name):
    fam = FAMILIES[name]
    level = max(fam.levels)
    prompts = {fam.generate(random.Random(seed), level, fam.styles[0]).prompt for seed in SEEDS}
    assert len(prompts) >= 38


@pytest.mark.parametrize("name", sorted(FAMILIES), ids=str)
def test_no_answer_dominates(name):
    fam = FAMILIES[name]
    levels = list(fam.levels)
    counts = Counter(
        fam.generate(random.Random(seed), levels[seed % len(levels)], fam.styles[0]).answer
        for seed in range(SPREAD_SAMPLES)
    )
    assert max(counts.values()) <= _MAX_SHARE * SPREAD_SAMPLES


@pytest.mark.parametrize("name", sorted(FAMILIES), ids=str)
def test_level_outside_the_range_is_refused(name):
    fam = FAMILIES[name]
    with pytest.raises(ValueError):
        fam.generate(random.Random(0), max(fam.levels) + 1, fam.styles[0])


@pytest.mark.parametrize("name", sorted(FAMILIES), ids=str)
def test_unknown_style_is_refused(name):
    fam = FAMILIES[name]
    with pytest.raises(ValueError):
        fam.generate(random.Random(0), min(fam.levels), "prose")


@pytest.mark.parametrize("module", [ranking, seating], ids=lambda m: m.__name__)
def test_no_single_clue_answers_a_small_puzzle(module):
    """Exactly, not by the shape of the clues: one clue plus all-different."""
    family = FAMILIES[module.Ranking.name if hasattr(module, "Ranking") else module.Seating.name]
    for level in family.levels:
        for seed in range(10):
            puzzle = family.generate(random.Random(seed), level, family.styles[0])
            if len(puzzle.facts["people"]) > EXACT_GIVEAWAY_MAX:
                continue
            assert not answered_by_one_clue(
                module._domains(puzzle.facts),
                module.clue_objects(puzzle.facts),
                module._distinct(puzzle.facts),
                lambda assignment, facts=puzzle.facts: module._answer(facts, assignment),
            )


@pytest.mark.parametrize("name", sorted(FAMILIES), ids=str)
def test_the_hidden_single_still_fires(name):
    """`_only_step`'s guard must not have switched the rule off in practice."""
    family = FAMILIES[name]
    used = sum(
        bool(HIDDEN_SINGLE.search(family.generate(random.Random(seed), level, style).trace))
        for level in family.levels
        for style in family.styles
        for seed in range(10)
    )
    assert used > 0


def test_seating_never_says_only_that_someone_sits_between_two_others():
    """`ranking` uses those words loosely, so `seating` must not use them at all."""
    family = FAMILIES["seating"]
    bare = re.compile(r"^\d+\. \w+ sits between \w+ and \w+\.$", re.M)
    for level in family.levels:
        for seed in range(20):
            assert not bare.search(family.generate(random.Random(seed), level, "cases").prompt)


def test_solve_answers_facts_whose_question_has_no_answer():
    """`solve` is called on facts of its own making in later tasks, not just unique ones."""
    facts = {
        "scenario": 0,
        "people": ["Meera", "Rahul", "Asha"],
        "clues": [],
        "question": {"type": "just_above", "who": "Meera"},
    }
    assert FAMILIES["ranking"].solve(facts) == {"Asha", "Rahul", "nobody"}


class _Liar(Generator):
    """A family whose write-up ends somewhere other than its own solver's answer."""

    name = "liar"
    levels = range(1, 2)
    styles = ("elimination", "cases")
    trace = "so it goes\nANSWER: 8"

    def _draw(self, rng, level):
        return {"drawn": rng.randrange(3)}

    def solve(self, facts):
        return {"7"}

    def _prompt(self, facts):
        return "Answer with a number only."

    def _trace(self, facts, style):
        return self.trace


def test_a_trace_that_disagrees_with_solve_is_refused():
    with pytest.raises(ValueError, match="does not end in the answer"):
        _Liar().generate(random.Random(0), 1, "cases")


def test_a_trace_with_two_answer_lines_is_refused():
    liar = _Liar()
    liar.trace = "ANSWER: 7\nso it goes\nANSWER: 7"
    with pytest.raises(ValueError, match="does not end in the answer"):
        liar.generate(random.Random(0), 1, "cases")
