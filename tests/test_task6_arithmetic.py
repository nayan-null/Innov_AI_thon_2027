"""Hand-computed goldens for the `arithmetic` family.

Every `facts` here is written out by hand and every expected answer was worked
out on paper, so these tests fail if the chain is ever evaluated differently
from the way the English reads. The contract common to all families lives in
`tests/test_families.py`; this file only pins down the arithmetic.
"""

import random
from fractions import Fraction

import pytest

from evalkit.answers import normalise
from puzzles.core import FAMILIES
from puzzles.families.arithmetic import WORDINGS, _num

ARITHMETIC = FAMILIES["arithmetic"]


def _facts(start, steps, **extra):
    base = {
        "start": start,
        "place": "depot",
        "city": "Pune",
        "day": "Monday",
        "steps": steps,
    }
    base.update(extra)
    return base


PARCELS = ["parcels", "parcel"]
CRATES = ["crates", "crate"]
SACKS = ["sacks", "sack"]


# 840 parcels, 25% off leaves 630, shared 2 : 5 gives 630 x 2/7 = 180.
CUT_THEN_SHARE = _facts(
    {"value": 840, "unit": "count", "item": PARCELS, "say": 0},
    [
        {"type": "pct_less", "p": 25, "say": 0},
        {"type": "ratio_part", "a": 2, "b": 5, "x": "Meera", "y": "Rahul", "say": 0},
    ],
)

# 480 crates at 6 : 5 is 80 groups of 6, so 80 x 5 = 400 sacks.
CRATES_TO_SACKS = _facts(
    {"value": 480, "unit": "count", "item": CRATES, "say": 0},
    [{"type": "ratio_other", "a": 6, "b": 5, "item": SACKS, "say": 0}],
)

# 180 crates at 45 rupees each is 8100 rupees; 20% more is 9720.
SELL_THEN_TAX = _facts(
    {"value": 180, "unit": "count", "item": CRATES, "say": 1},
    [
        {"type": "unit_price", "k": 45, "say": 0},
        {"type": "pct_more", "p": 20, "say": 0},
    ],
)

# 1/6 + 1/12 = 1/4 of the job an hour, so the two together take 4 hours.
TWO_WORKERS = _facts(
    {"value": 6, "unit": "hours", "item": PARCELS, "say": 0},
    [{"type": "work_pair", "k": 12, "x": "Nikhil", "y": "Priya", "say": 0}],
)

# 100 km at 8 km/h takes 12.5 hours: the one case that is not a whole number.
HALF_HOUR = _facts(
    {"value": 100, "unit": "km", "item": PARCELS, "say": 0},
    [{"type": "km_to_hours", "s": 8, "say": 0}],
)

# 150 km in 4 hours is 37.5 km/h.
AVERAGE_SPEED = _facts(
    {"value": 150, "unit": "km", "item": PARCELS, "say": 0},
    [{"type": "km_to_kmph", "t": 4, "say": 0}],
)

# 720 -> 540 -> 120 -> 200 sacks -> 230 -> 4600 rupees -> 4140 -> 2070.
SEVEN_STEPS = _facts(
    {"value": 720, "unit": "count", "item": PARCELS, "say": 0},
    [
        {"type": "pct_less", "p": 25, "say": 0},
        {"type": "ratio_part", "a": 2, "b": 7, "x": "Asha", "y": "Varun", "say": 0},
        {"type": "ratio_other", "a": 3, "b": 5, "item": SACKS, "say": 0},
        {"type": "pct_more", "p": 15, "say": 0},
        {"type": "unit_price", "k": 20, "say": 0},
        {"type": "pct_less", "p": 10, "say": 0},
        {"type": "pct_of", "p": 50, "say": 0},
    ],
)

# 100 km at 3 km/h is 33.333... hours, which no answer can state exactly.
NEVER_EXACT = _facts(
    {"value": 100, "unit": "km", "item": PARCELS, "say": 0},
    [{"type": "km_to_hours", "s": 3, "say": 0}],
)


@pytest.mark.parametrize(
    "facts,expected",
    [
        (CUT_THEN_SHARE, "180"),
        (CRATES_TO_SACKS, "400"),
        (SELL_THEN_TAX, "9720"),
        (TWO_WORKERS, "4"),
        (HALF_HOUR, "12.5"),
        (AVERAGE_SPEED, "37.5"),
        (SEVEN_STEPS, "2070"),
    ],
)
def test_solve_matches_the_hand_computation(facts, expected):
    assert ARITHMETIC.solve(facts) == {expected}


def test_a_chain_with_no_exact_two_place_answer_has_no_answer():
    """`solve` is handed facts of its own making later, not only tidy ones."""
    assert ARITHMETIC.solve(NEVER_EXACT) == set()


def test_prompt_of_the_hand_written_chain():
    assert ARITHMETIC._prompt(CUT_THEN_SHARE) == (
        "A depot in Pune took in 840 parcels on Monday morning. "
        "The number of parcels is then reduced by exactly 25%. "
        "Those parcels are then shared between Meera and Rahul in the ratio "
        "2 : 5, and only Meera's share is followed after that.\n"
        "After all of that, how many parcels are there? "
        "Answer with the number of parcels only, as a plain number."
    )


def test_steps_trace_of_the_hand_written_chain():
    assert ARITHMETIC._trace(CUT_THEN_SHARE, "steps") == (
        "Start: 840 parcels.\n"
        "Step 1: 25% of 840 is 840 x 25/100 = 210, so 840 - 210 = 630 parcels.\n"
        "Step 2: 2 + 5 = 7 parts, 630 / 7 = 90 per part, and Meera takes 2 "
        "parts: 90 x 2 = 180 parcels.\n"
        "So there are 180 parcels at the end.\n"
        "ANSWER: 180"
    )


def test_running_trace_of_the_hand_written_chain():
    assert ARITHMETIC._trace(CUT_THEN_SHARE, "running") == (
        "Begin with 840 parcels.\n"
        "Taking off 25% means 75% of it: 840 x 75/100 = 630 parcels.\n"
        "Meera's share is 2/7 of 630: 630 x 2/7 = 180 parcels.\n"
        "That leaves 180 parcels.\n"
        "ANSWER: 180"
    )


def test_work_rate_trace_adds_the_rates():
    assert ARITHMETIC._trace(TWO_WORKERS, "steps") == (
        "Start: 6 hours.\n"
        "Step 1: in one hour Nikhil does 1/6 of the job and Priya does 1/12, "
        "so together they do 1/6 + 1/12 = 1/4; the job takes 1 / (1/4) = 4 "
        "hours.\n"
        "So the time is 4 hours.\n"
        "ANSWER: 4"
    )
    assert ARITHMETIC._trace(TWO_WORKERS, "running") == (
        "Begin with 6 hours.\n"
        "Their rates add: 1/6 + 1/12 = 1/4 of the job an hour, so together "
        "they need 4 hours.\n"
        "That gives 4 hours.\n"
        "ANSWER: 4"
    )


def test_the_seven_step_trace_shows_every_intermediate():
    trace = ARITHMETIC._trace(SEVEN_STEPS, "running")
    assert trace.splitlines() == [
        "Begin with 720 parcels.",
        "Taking off 25% means 75% of it: 720 x 75/100 = 540 parcels.",
        "Asha's share is 2/9 of 540: 540 x 2/9 = 120 parcels.",
        "Scaling 120 parcels by 5/3 gives 120 x 5/3 = 200 sacks.",
        "Adding 15% means 115% of it: 200 x 115/100 = 230 sacks.",
        "At 20 rupees each, 230 sacks bring in 230 x 20 = 4600 rupees.",
        "Taking off 10% means 90% of it: 4600 x 90/100 = 4140 rupees.",
        "Keeping 50% of 4140 gives 4140 x 50/100 = 2070 rupees.",
        "That gives 2070 rupees.",
        "ANSWER: 2070",
    ]


@pytest.mark.parametrize(
    "facts,unit",
    [
        (CUT_THEN_SHARE, "the number of parcels only"),
        (CRATES_TO_SACKS, "the number of sacks only"),
        (SELL_THEN_TAX, "the amount in rupees only"),
        (TWO_WORKERS, "the time in hours only"),
        (HALF_HOUR, "the time in hours only"),
        (AVERAGE_SPEED, "the speed in km/h only"),
    ],
)
def test_the_question_names_the_unit_of_the_answer(facts, unit):
    assert f"Answer with {unit}" in ARITHMETIC._prompt(facts)


@pytest.mark.parametrize(
    "value,written",
    [
        (Fraction(9), "9"),
        (Fraction(5, 2), "2.5"),
        (Fraction(1, 4), "0.25"),
        (Fraction(135, 4), "33.75"),
        (Fraction(27, 5), "5.4"),
    ],
)
def test_numbers_are_written_the_way_the_scorer_normalises_them(value, written):
    assert _num(value) == written
    assert normalise(written) == written


def test_a_third_decimal_place_is_refused_rather_than_rounded():
    with pytest.raises(ValueError):
        _num(Fraction(1, 8))


def test_every_step_type_offers_three_phrasings():
    info = {
        "unit": "count", "item": ("parcels", "parcel"),
        "unit_after": "count", "item_after": ("sacks", "sack"),
        "before": Fraction(60), "after": Fraction(30),
    }
    step = {
        "p": 25, "a": 2, "b": 3, "k": 12, "s": 40, "t": 4,
        "x": "Meera", "y": "Rahul", "item": SACKS,
    }
    for kind, wording in sorted(WORDINGS.items()):
        sayings = wording(dict(step, type=kind), info, {"place": "depot"})
        assert len(set(sayings)) == 3, kind


@pytest.mark.parametrize("level", list(ARITHMETIC.levels))
def test_the_chain_grows_from_two_steps_to_seven(level):
    for seed in range(5):
        puzzle = ARITHMETIC.generate(random.Random(seed), level, "steps")
        assert len(puzzle.facts["steps"]) == level + 1
    assert len(ARITHMETIC.levels) == 6


def test_generated_answers_survive_the_official_normalisation():
    for level in ARITHMETIC.levels:
        for seed in range(10):
            puzzle = ARITHMETIC.generate(random.Random(seed), level, "running")
            assert normalise(puzzle.answer) == puzzle.answer
