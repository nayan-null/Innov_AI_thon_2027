"""Hand-computed items for `invented_rules` and `odd_one_out`.

Every `facts` here is written out in full and every answer was worked out on
paper, so these tests check the two solvers against reasoning done by hand
rather than against the generators that produced them. Each family also gets
the check that guards its own failure mode: that an invented word carries a
fresh meaning from one puzzle to the next, and that a list two of whose items
can each be argued odd is reported as having two answers, so that `generate`
throws it away.
"""

import random

import puzzles.families  # noqa: F401  -- importing registers every family
from puzzles.core import FAMILIES
from puzzles.families.odd_one_out import breakers

INVENTED = FAMILIES["invented_rules"]
ODD = FAMILIES["odd_one_out"]

SEEDS = 100


def _odd(kind, items):
    return {"kind": kind, "items": items, "lead": 0, "close": 0}


# --- invented_rules --------------------------------------------------------


def test_the_invented_rule_is_applied_as_the_prompt_defines_it():
    """Four friends in seats 1 to 4, Rahul in seat 1.

    A *zorp* sits one seat to the left of its reference and a *mib* two seats
    to the right, so Aarav = Asha - 1 and Meera = Aarav + 2. Of the three
    seats left, only Aarav 2, Asha 3, Meera 4 fits: Aarav 3 would put Meera in
    a fifth seat. Seat 4 is therefore Meera's.
    """
    facts = {
        "scenario": 1,
        "people": ["Aarav", "Meera", "Rahul", "Asha"],
        "rules": [
            {"word": "zorp", "side": "lower", "k": 1},
            {"word": "mib", "side": "higher", "k": 2},
        ],
        "clues": [
            {"type": "rule", "word": "zorp", "a": "Aarav", "b": "Asha", "say": 0},
            {"type": "rule", "word": "mib", "a": "Meera", "b": "Aarav", "say": 0},
            {"type": "place", "a": "Rahul", "k": 1, "say": 0},
        ],
        "question": {"type": "who_at", "k": 4},
    }

    assert INVENTED.solve(facts) == {"Meera"}
    prompt = INVENTED._prompt(facts)
    assert "X's seat number is 1 less than Y's" in prompt
    assert "X's seat number is 2 more than Y's" in prompt


def test_invented_word_meaning_varies():
    """No invented word may be worth memorising: its meaning is drawn each time."""
    meanings: dict[str, set] = {}
    for seed in range(SEEDS):
        puzzle = INVENTED.generate(random.Random(seed), 4, INVENTED.styles[0])
        for rule in puzzle.facts["rules"]:
            assert f"{rule['word']}: X is the {rule['word']} of Y" in puzzle.prompt
            meanings.setdefault(rule["word"], set()).add((rule["side"], rule["k"]))
    assert max(len(seen) for seen in meanings.values()) >= 3


# --- odd_one_out -----------------------------------------------------------


def test_the_number_that_breaks_the_shared_property_is_the_answer():
    """12, 24, 52 and 68 are multiples of 4 (and even); 35 is neither.

    35 is also the only odd one of the five, which is the same reading seen
    from the other side and names the same number.
    """
    assert ODD.solve(_odd("numbers", [12, 24, 52, 68, 35])) == {"35"}
    assert breakers("numbers", [12, 24, 52, 68, 35]) == [
        ("multiple_4", False, 35),
        ("even", False, 35),
        ("odd", True, 35),
    ]


def test_the_word_that_breaks_a_spelling_property_is_the_answer():
    """bagel, beagle and chemical are spelled with letters from A to M only.

    *candle* has an N, which is the fourteenth letter, and nothing else about
    the four singles out any other word.
    """
    items = ["bagel", "beagle", "chemical", "candle"]
    assert ODD.solve(_odd("words", items)) == {"candle"}
    assert breakers("words", items) == [("first_half", False, "candle")]


def test_a_list_with_more_than_one_arguable_item_is_reported_as_several_answers():
    """3, 5, 7, 9, 11 are all odd, and three of them can be argued for: 9 is the
    only one that is not prime, 11 is the only one with two digits, and 3 is the
    only triangular number. Each reading is fair, so this is not a puzzle at
    all and `generate` must never publish it."""
    assert ODD.solve(_odd("numbers", [3, 5, 7, 9, 11])) == {"3", "9", "11"}


def test_a_word_list_asks_for_the_spelling_and_not_the_meaning():
    for level in ODD.levels:
        for seed in range(20):
            puzzle = ODD.generate(random.Random(seed), level, ODD.styles[0])
            if puzzle.facts["kind"] == "words":
                assert "spelling" in puzzle.prompt
