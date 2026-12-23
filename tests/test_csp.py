import itertools
import random

import pytest

from puzzles.csp import Clue, NeedsSplit, all_solutions, deduce, explain

PEOPLE = ("P", "Q", "R", "S")


def _ranks(names, size):
    return {name: list(range(1, size + 1)) for name in names}


def _above(a, b):
    return Clue(f"clue ({a} is above {b})", (a, b), lambda x, y: x < y)


def _at(person, k):
    return Clue(f"clue ({person} is in position {k})", (person,), lambda x, k=k: x == k)


def test_three_person_order_has_one_solution():
    clues = [_above("A", "B"), _above("B", "C")]
    found = all_solutions(_ranks("ABC", 3), clues, [("A", "B", "C")])
    assert found == [{"A": 1, "B": 2, "C": 3}]


def test_two_attributes_of_three_values_have_36_solutions():
    people = ("A", "B", "C")
    domains = {f"{attr}_{p}": [1, 2, 3] for attr in ("seat", "cup") for p in people}
    distinct = [tuple(f"{attr}_{p}" for p in people) for attr in ("seat", "cup")]
    assert len(all_solutions(domains, [], distinct)) == 36


def test_contradictory_clues_have_no_solution():
    clues = [_above("A", "B"), _above("B", "A")]
    assert all_solutions(_ranks("AB", 2), clues, [("A", "B")]) == []


def test_limit_stops_the_search_early():
    domains = _ranks(PEOPLE, 4)
    assert len(all_solutions(domains, [], [PEOPLE], limit=2)) == 2


def _unique_puzzle(rng):
    """A random order puzzle over four people, with just enough true clues."""
    seats = list(range(1, len(PEOPLE) + 1))
    rng.shuffle(seats)
    truth = dict(zip(PEOPLE, seats))
    pool = [_above(a, b) for a, b in itertools.permutations(PEOPLE, 2) if truth[a] < truth[b]]
    pool += [_at(p, truth[p]) for p in PEOPLE]
    rng.shuffle(pool)
    domains, distinct = _ranks(PEOPLE, len(PEOPLE)), [PEOPLE]
    clues = []
    for clue in pool:
        clues.append(clue)
        if len(all_solutions(domains, clues, distinct, limit=2)) == 1:
            return domains, clues, distinct, truth
    raise AssertionError("no unique clue set")


def test_explain_ends_where_the_search_does_and_reads_differently_per_style():
    rng = random.Random(7)
    resolved = 0
    for _ in range(200):
        domains, clues, distinct, truth = _unique_puzzle(rng)
        try:
            ruled_out, assignment = deduce(domains, clues, distinct, "elimination")
        except NeedsSplit:
            continue
        remaining, same = deduce(domains, clues, distinct, "cases")
        assert assignment == truth
        assert same == truth
        assert ruled_out != remaining
        resolved += 1
    assert resolved >= 150


def test_explain_returns_the_sentences_of_deduce():
    domains, clues, distinct, _ = _unique_puzzle(random.Random(3))
    for style in ("elimination", "cases"):
        assert explain(domains, clues, distinct, style) == deduce(domains, clues, distinct, style)[0]


def test_a_trace_never_opens_with_a_split():
    domains = {"A": [1, 2], "B": [1, 2]}
    with pytest.raises(NeedsSplit):
        deduce(domains, [], [("A", "B")], "cases")


def test_a_value_only_one_may_hold_is_theirs_only_when_all_are_used():
    """The hidden single is unsound where values outnumber the variables."""
    domains = {"A": [1, 2, 3], "B": [4, 5], "C": [4, 5]}
    clues = [Clue("clue 1 (B is before C)", ("B", "C"), lambda b, c: b < c)]
    distinct = [("A", "B", "C")]
    assert len(all_solutions(domains, clues, distinct)) == 3
    # A can be any of the three, so the tracer must not settle it.
    with pytest.raises(ValueError, match="not unique"):
        deduce(domains, clues, distinct, "elimination")


def test_a_bijection_still_reaches_the_one_solution():
    """The guard above must not stop the tracer where values and variables match."""
    domains = {"A": [1, 2, 3], "B": [1, 2], "C": [1, 2]}
    clues = [Clue("clue 1 (B is before C)", ("B", "C"), lambda b, c: b < c)]
    distinct = [("A", "B", "C")]
    assert deduce(domains, clues, distinct, "elimination")[1] == {"A": 3, "B": 1, "C": 2}
    assert all_solutions(domains, clues, distinct) == [{"A": 3, "B": 1, "C": 2}]


def test_unknown_style_is_refused():
    with pytest.raises(ValueError):
        deduce(_ranks("AB", 2), [], [("A", "B")], "prose")


def test_a_clue_over_an_unknown_variable_is_refused():
    with pytest.raises(KeyError):
        all_solutions(_ranks("AB", 2), [_above("A", "Z")], [("A", "B")])
