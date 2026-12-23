"""The contract every registered family must keep, at every level and style."""

import random
from collections import Counter

import pytest

import puzzles.families  # noqa: F401  -- importing fills the registry
from evalkit.score import is_correct
from puzzles.core import (
    FAMILIES,
    MAX_TRACE_TOKENS,
    n_tokens,
    same_except_trace_and_style,
)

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
