"""Hand-computed golden items for `direction` and `clock_calendar`.

Every `facts` here is written out in full and every expected answer was worked
out by hand, so these tests fail if the families' conventions ever drift away
from the English their prompts promise.
"""

import random
from datetime import date

import pytest

from evalkit.answers import normalise
from puzzles.core import FAMILIES
from puzzles.families import clock_calendar as cc
from puzzles.families import direction as dr


def _walk(moves, question):
    """facts for a walk whose legs are all stated as absolute directions."""
    return {
        "walker": "Meera",
        "moves": [
            {"dir": way, "km": km, "rel": False, "say": 0} for way, km in moves
        ],
        "question": {"type": question, "say": 0},
    }


# --- direction ------------------------------------------------------------


def test_three_north_then_four_east_is_five_km_away():
    """The plan's first golden walk: a 3-4-5 triangle."""
    facts = _walk([("north", 3), ("east", 4)], "distance")
    assert FAMILIES["direction"].solve(facts) == {"5.00"}


def test_three_north_then_four_east_finishes_north_east():
    facts = _walk([("north", 3), ("east", 4)], "direction")
    assert FAMILIES["direction"].solve(facts) == {"north-east"}
    assert normalise("NE") == "north-east"


def test_five_north_then_five_north_east_is_9_24_km_away():
    """5 + 5/root2 north and 5/root2 east: root(85.3553...) = 9.2388..."""
    facts = _walk([("north", 5), ("north-east", 5)], "distance")
    assert FAMILIES["direction"].solve(facts) == {"9.24"}
    assert normalise("9.24 km") == "9.24"


def test_a_diagonal_pair_that_cancels_exactly():
    """North-east then south-east, both 6 km, is 6 root 2 = 8.49 km due east."""
    facts = _walk([("north-east", 6), ("south-east", 6)], "distance")
    assert FAMILIES["direction"].solve(facts) == {"8.49"}
    assert FAMILIES["direction"].solve(_walk(
        [("north-east", 6), ("south-east", 6)], "direction"
    )) == {"east"}


def test_a_walk_that_doubles_back():
    """10 west, 6 east, 8 south leaves 4 west and 8 south: root 80 = 8.94."""
    moves = [("west", 10), ("east", 6), ("south", 8)]
    assert FAMILIES["direction"].solve(_walk(moves, "distance")) == {"8.94"}
    assert FAMILIES["direction"].solve(_walk(moves, "direction")) == {"south-west"}


def test_two_right_turns_from_north_face_south():
    facts = {
        "walker": "Kabir",
        "moves": [
            {"dir": "north", "km": 2, "rel": False, "say": 0},
            {"dir": "east", "km": 3, "rel": True, "say": 0},
            {"dir": "south", "km": 4, "rel": True, "say": 0},
        ],
        "question": {"type": "facing", "say": 0},
    }
    assert FAMILIES["direction"].solve(facts) == {"south"}
    prompt = FAMILIES["direction"]._prompt(facts)
    assert "turns to the right" in prompt
    assert "Answer with" in prompt


def test_the_prompt_states_the_two_conventions_a_reader_could_differ_on():
    compass = FAMILIES["direction"]._prompt(_walk([("north", 3), ("east", 4)], "direction"))
    assert "exactly due north" in compass and "hyphenated" in compass
    far = FAMILIES["direction"]._prompt(_walk([("north", 3), ("east", 4)], "distance"))
    assert "kilometres" in far and "2 decimal places" in far


def test_a_walk_home_again_has_no_direction():
    facts = _walk([("north", 4), ("south", 4)], "direction")
    assert FAMILIES["direction"].solve(facts) == set()


# --- clock_calendar -------------------------------------------------------


def test_fifteen_august_1947_was_a_friday():
    """The plan's golden date, by odd days: 0 + 1 + 1 + 2 + 1 = 5 = Friday."""
    facts = {"kind": "day", "date": [1947, 8, 15], "say": 0}
    assert FAMILIES["clock_calendar"].solve(facts) == {"Friday"}
    assert cc._odd_parts(1947, 8, 15)["total"] == 5


def test_the_angle_at_half_past_three_is_75_degrees():
    """Minute hand at 180, hour hand at 105, and 180 - 105 = 75."""
    facts = {"kind": "angle", "hour": 3, "minute": 30, "say": 0}
    assert FAMILIES["clock_calendar"].solve(facts) == {"75"}
    assert normalise("75 degrees") == "75"


@pytest.mark.parametrize(
    "hour,minute,degrees",
    [
        (9, 0, "90"),
        (12, 0, "0"),
        (2, 20, "50"),
        (4, 40, "100"),
        (6, 5, "152.5"),
    ],
)
def test_more_hand_computed_angles(hour, minute, degrees):
    facts = {"kind": "angle", "hour": hour, "minute": minute, "say": 1}
    assert FAMILIES["clock_calendar"].solve(facts) == {degrees}


def test_a_clock_gaining_five_minutes_a_day_over_three_days():
    facts = {
        "kind": "clock",
        "who": "Asha",
        "rate": 5,
        "per": "day",
        "sign": 1,
        "set": [2024, 3, 4, 7, 0],
        "periods": 3,
        "ask": "shown",
        "say": 0,
    }
    assert FAMILIES["clock_calendar"].solve(facts) == {"07:15"}
    assert "07:00 on 4 March 2024" in FAMILIES["clock_calendar"]._prompt(facts)


def test_a_clock_losing_ten_minutes_an_hour_read_backwards():
    """Six true hours put only 6 x 50 = 300 minutes on the dial."""
    facts = {
        "kind": "clock",
        "who": "Rahul",
        "rate": 10,
        "per": "hour",
        "sign": -1,
        "set": [2024, 3, 4, 9, 0],
        "periods": 6,
        "ask": "true",
        "say": 1,
    }
    assert FAMILIES["clock_calendar"].solve(facts) == {"15:00"}
    assert "reads 14:00" in FAMILIES["clock_calendar"]._prompt(facts)


def test_the_same_date_a_leap_year_later_moves_on_two_days():
    """15 August 1947 to 15 August 1948 spans 29 February 1948: 366 days."""
    facts = {
        "kind": "day",
        "ref": [1947, 8, 15],
        "ref_day": "Friday",
        "shift": {"unit": "years", "n": 1},
        "say": 0,
    }
    assert cc._span_days(facts) == 366
    assert cc._leap_days(facts) == 1
    assert FAMILIES["clock_calendar"].solve(facts) == {"Sunday"}


def test_a_whole_number_of_weeks_later_is_the_same_day():
    facts = {
        "kind": "day",
        "ref": [2024, 1, 1],
        "ref_day": "Monday",
        "shift": {"unit": "days", "n": 70},
        "say": 2,
    }
    assert FAMILIES["clock_calendar"].solve(facts) == {"Monday"}


def test_odd_day_counting_agrees_with_the_calendar():
    """The method the trace teaches, against `datetime`, over 600 dates."""
    rng = random.Random(6)
    for _ in range(600):
        when = date(1600, 1, 1).toordinal() + rng.randrange(300000)
        when = date.fromordinal(when)
        counted = cc.DAYS[cc._odd_parts(when.year, when.month, when.day)["total"]]
        assert counted == when.strftime("%A")


# --- the two families together -------------------------------------------


@pytest.mark.parametrize("name", ["direction", "clock_calendar"])
def test_both_families_are_registered_with_six_levels(name):
    family = FAMILIES[name]
    assert list(family.levels) == list(range(1, 7))
    assert len(family.styles) >= 2
    puzzle = family.generate(random.Random(0), 6, family.styles[0])
    assert family.solve(puzzle.facts) == {puzzle.answer}


def test_direction_levels_one_to_three_are_axis_aligned():
    family = FAMILIES["direction"]
    for level in (1, 2, 3):
        for seed in range(30):
            facts = family.generate(random.Random(seed), level, "legs").facts
            assert all(move["dir"] in dr.AXIS for move in facts["moves"])


def test_direction_uses_diagonals_from_level_four():
    family = FAMILIES["direction"]
    seen = [
        move["dir"]
        for seed in range(40)
        for move in family.generate(random.Random(seed), 4, "legs").facts["moves"]
    ]
    assert any(way not in dr.AXIS for way in seen)
