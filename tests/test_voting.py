from voting import pick, settled

A, B, NONE, EMPTY = "x\nANSWER: Tue", "y\nANSWER: Monday", "ran out", "x\nANSWER:  "


def test_settled_uses_normalised():
    assert settled([A, "z\nANSWER: tuesday", B, A])


def test_two_votes_not_settled():
    assert not settled([A, A, B, B])


def test_blanks_never_settle():
    assert not settled([NONE] * 4) and not settled([EMPTY] * 4)


def test_pick_ignores_blanks():
    assert pick([NONE, NONE, NONE, A]) == 3 and pick([EMPTY, EMPTY, A]) == 2


def test_pick_tie_goes_to_first():
    assert pick([B, A, A, B]) == 0


def test_pick_all_blank():
    assert pick([NONE, NONE]) == 0


def test_markdown_only_answer_is_blank():
    assert pick(["ANSWER: **", "ANSWER: **", A]) == 2
