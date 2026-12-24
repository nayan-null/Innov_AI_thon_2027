"""Hand-computed items for `inequality` and `io_machine`.

Every `facts` here is written out in full and every answer was worked out on
paper, so these check the two solvers against reasoning and arithmetic done by
hand rather than against the generators that produced them. The last
`inequality` test is a draw whose options two of them follow, which `solve`
must report as two answers so that `generate` throws it away.
"""

import random

import pytest

import puzzles.families  # noqa: F401  -- importing registers every family
from puzzles.core import FAMILIES

INEQUALITY = FAMILIES["inequality"]
MACHINE = FAMILIES["io_machine"]


def _relations(written):
    return [{"a": a, "op": op, "b": b, "say": 0} for a, op, b in written]


def _inequality(items, statements, options):
    return {
        "items": items,
        "statements": _relations(statements),
        "options": _relations(options),
    }


def _machine(material, rule, start, steps, question):
    return {
        "material": material,
        "start": start,
        "rule": {"kind": "rotate", "which": "largest", "test": "even", "say": 0, **rule},
        "steps": steps,
        "question": {"say": 0, **question},
    }


# --- inequality ------------------------------------------------------------


def test_a_chain_settles_the_ends_but_not_the_middle():
    """P > Q = R >= S gives P > S, but leaves Q > S open: Q = R may equal S.

    Options: A says S > P, B says P = S, C says P > S, D says Q > S. Only C
    holds for every set of values, so the answer is C.
    """
    facts = _inequality(
        ["P", "Q", "R", "S"],
        [("P", ">", "Q"), ("Q", "=", "R"), ("R", ">=", "S")],
        [("S", ">", "P"), ("P", "=", "S"), ("P", ">", "S"), ("Q", ">", "S")],
    )
    assert INEQUALITY.solve(facts) == {"C"}


def test_a_turned_round_link_leaves_the_ends_unsettled():
    """P > Q and R > Q say nothing at all about P against R.

    P = 3, Q = 1, R = 2 and P = 2, Q = 1, R = 3 both fit, so none of the four
    conclusions about that pair follows and `generate` must throw the draw away.
    """
    facts = _inequality(
        ["P", "Q", "R"],
        [("P", ">", "Q"), ("R", ">", "Q")],
        [("P", ">", "R"), ("R", ">", "P"), ("P", "=", "R"), ("P", ">=", "R")],
    )
    assert INEQUALITY.solve(facts) == set()


def test_two_options_can_follow_at_once():
    """P > Q = R gives P > R, which makes "P >= R" true as well.

    Two correct letters is not a puzzle, so `solve` reports both and `generate`
    draws again.
    """
    facts = _inequality(
        ["P", "Q", "R"],
        [("P", ">", "Q"), ("Q", "=", "R")],
        [("P", ">", "R"), ("P", ">=", "R"), ("R", ">", "P"), ("P", "=", "R")],
    )
    assert INEQUALITY.solve(facts) == {"A", "B"}


@pytest.mark.parametrize("level", list(INEQUALITY.levels))
def test_every_option_is_written_out_in_the_prompt(level):
    for seed in range(5):
        puzzle = INEQUALITY.generate(random.Random(seed), level, "chain")
        letters = [line[0] for line in puzzle.prompt.splitlines() if line[1:2] == "."]
        assert letters[-len(puzzle.facts["options"]):] == list("ABCDE")[: len(puzzle.facts["options"])]
        assert puzzle.answer in letters


# --- io_machine ------------------------------------------------------------


def test_the_leftmost_matching_word_goes_to_the_end():
    """Moving the leftmost vowel-initial word to the right end, twice.

    candle, apple, river, orange, bridge, temple
    -> candle, river, orange, bridge, temple, apple
    -> candle, river, bridge, temple, apple, orange, so position 2 holds river.
    """
    facts = _machine(
        "words",
        {"kind": "condition_end", "test": "vowel_start"},
        ["candle", "apple", "river", "orange", "bridge", "temple"],
        2,
        {"type": "item_at", "at": 2},
    )
    assert MACHINE.solve(facts) == {"river"}


def test_each_step_settles_one_more_position():
    """48, 72, 61, 75 with the largest moved to the front, then to position 2.

    -> 75, 48, 72, 61 -> 75, 72, 48, 61, so 48 ends up third.
    """
    facts = _machine(
        "numbers",
        {"kind": "select", "which": "largest"},
        [48, 72, 61, 75],
        2,
        {"type": "position_of", "item": 48},
    )
    assert MACHINE.solve(facts) == {"3"}


def test_reversing_one_more_item_each_step():
    """10, 20, 30, 40, 50 reversed two, then three, then four items.

    -> 20, 10, 30, 40, 50 -> 30, 10, 20, 40, 50 -> 40, 20, 10, 30, 50, and
    position 3 holds 10.
    """
    facts = _machine(
        "numbers",
        {"kind": "reverse_prefix"},
        [10, 20, 30, 40, 50],
        3,
        {"type": "item_at", "at": 3},
    )
    assert MACHINE.solve(facts) == {"10"}


def test_the_k_th_items_from_each_end_change_places():
    """Swapping positions 1 and 5, then 2 and 4, moves basket from 2 to 4."""
    facts = _machine(
        "words",
        {"kind": "swap_inward"},
        ["anchor", "basket", "candle", "dragon", "eagle"],
        2,
        {"type": "position_of", "item": "basket"},
    )
    assert MACHINE.solve(facts) == {"4"}


def test_a_rule_that_finds_nothing_to_move_leaves_the_row_alone():
    """No number in the row is a multiple of 3, which the prompt accounts for."""
    facts = _machine(
        "numbers",
        {"kind": "condition_end", "test": "third"},
        [10, 22, 41, 55],
        2,
        {"type": "item_at", "at": 1},
    )
    assert MACHINE.solve(facts) == {"10"}


@pytest.mark.parametrize("level", list(MACHINE.levels))
def test_the_rule_and_the_row_are_both_in_the_prompt(level):
    for seed in range(5):
        puzzle = MACHINE.generate(random.Random(seed), level, "table")
        assert "always by the same rule" in puzzle.prompt
        for item in puzzle.facts["start"]:
            assert str(item) in puzzle.prompt
