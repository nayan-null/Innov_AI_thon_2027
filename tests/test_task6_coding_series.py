"""Hand-computed items for `coding` and `series`.

Every `facts` here is written out in full and every answer was worked out on
paper, so these tests check the two solvers against arithmetic done by hand
rather than against the generators that produced them. The two families carry
the same risk -- a shown pattern that more than one rule explains -- so the
last test of each pair is an item that is genuinely ambiguous, which `solve`
must report as two answers so that `generate` throws it away.
"""

import random

import pytest

import puzzles.families  # noqa: F401  -- importing registers every family
from puzzles.core import FAMILIES
from puzzles.families.coding import encode, transform
from puzzles.families.series import fits

CODING = FAMILIES["coding"]
SERIES = FAMILIES["series"]


def _coding(examples, target):
    return {"examples": examples, "target": target, "lead": 0, "form": 0, "ask": 0, "close": 0}


def _series(terms):
    return {"terms": terms, "lead": 0, "mark": 0, "close": 0}


# --- coding ----------------------------------------------------------------


def test_shift_of_one_letter():
    """PAPER -> QBQFS moves every letter one place, so LEMON -> MFNPO."""
    assert CODING.solve(_coding([["PAPER", "QBQFS"]], "LEMON")) == {"MFNPO"}


def test_shift_wraps_from_z_to_a():
    """ZEBRA -> CHEUD is a shift of three, Z going round to C; QUILT -> TXLOW."""
    assert CODING.solve(_coding([["ZEBRA", "CHEUD"]], "QUILT")) == {"TXLOW"}


def test_position_dependent_shift():
    """The k-th letter moves k places: LAMP -> MCPT, GARDEN -> HCUHJT.

    R+1=S, I+2=K, V+3=Y, E+4=I, R+5=W.
    """
    facts = _coding([["LAMP", "MCPT"], ["GARDEN", "HCUHJT"]], "RIVER")
    assert CODING.solve(facts) == {"SKYIW"}


def test_two_step_code_reverses_then_shifts():
    """LAMP backwards is PMAL, and PMAL+3 is SPDO; RIVER backwards +3 is UHYLU."""
    facts = _coding([["LAMP", "SPDO"], ["GARDEN", "QHGUDJ"]], "RIVER")
    assert CODING.solve(facts) == {"UHYLU"}


def test_one_example_can_leave_two_codes():
    """LAMP -> PEQT is a shift of four, and four is also LAMP's length.

    For a five-letter target the two readings part company: a fixed four gives
    VMZIV, a shift of the word's length gives WNAJW. An item like this is
    ambiguous, so `generate` must never publish one.
    """
    facts = _coding([["LAMP", "PEQT"]], "RIVER")
    assert CODING.solve(facts) == {"VMZIV", "WNAJW"}


def test_mirror_and_pair_swap_rearrange_as_described():
    assert transform("LAMP", "mirror") == "OZNK"  # L<->O, A<->Z, M<->N, P<->K
    assert transform("LAMP", "pair_swap") == "ALPM"
    assert transform("BALLOON", "pair_swap") == "ABLLOON"  # the odd last letter stays
    assert encode("LAMP", {"transform": "reverse", "model": "fixed", "params": {"shift": 3}}) == "SPDO"


@pytest.mark.parametrize("level", list(CODING.levels))
def test_coding_prompt_says_the_alphabet_wraps(level):
    for seed in range(5):
        prompt = CODING.generate(random.Random(seed), level, "rule").prompt
        assert "wraps round" in prompt
        assert "Answer with" in prompt


# --- series ----------------------------------------------------------------


def test_constant_gap():
    assert SERIES.solve(_series([4, 9, 14, 19, 24])) == {"29"}


def test_constant_ratio():
    assert SERIES.solve(_series([2, 6, 18, 54])) == {"162"}


def test_constant_second_difference():
    """Gaps 1, 3, 5, 7 grow by 2, so the next gap is 9: 17 + 9 = 26."""
    assert SERIES.solve(_series([1, 2, 5, 10, 17])) == {"26"}


def test_two_interleaved_series():
    """3, 8, 13 in the odd places and 20, 17, 14 in the even ones.

    The seventh term is an odd place, so it continues 13 by +5.
    """
    assert SERIES.solve(_series([3, 20, 8, 17, 13, 14])) == {"18"}


def test_cubes_with_an_offset():
    """3^3-1, 4^3-1, ... 7^3-1, so the next is 8^3-1 = 511."""
    assert SERIES.solve(_series([26, 63, 124, 215, 342])) == {"511"}


def test_a_series_no_listed_rule_fits_has_no_answer():
    """2, 2, 4, 8 is matched by no rule in the list, so there is no next term."""
    assert SERIES.solve(_series([2, 2, 4, 8])) == set()


def test_several_rules_may_fit_as_long_as_they_agree():
    """A doubling series is also a doubling of the gaps, and interleaves itself."""
    terms = [2, 4, 8, 16, 32, 64]
    forms = [fit["form"] for fit in fits(terms)]
    assert len(forms) >= 3 and len(dict.fromkeys(forms)) >= 3
    assert SERIES.solve(_series(terms)) == {"128"}


def test_fitting_is_ordered_not_set_based():
    """The same terms must give the same rule order on every run."""
    terms = [4, 9, 14, 19, 24]
    assert [fit["form"] for fit in fits(terms)] == [fit["form"] for fit in fits(terms)]
    assert fits(terms)[0]["form"] == "arithmetic"
