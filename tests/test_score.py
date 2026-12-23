import pytest

from evalkit.score import family_accuracy, is_correct, objective


def test_correct_answer_is_normalised():
    assert is_correct("so\nANSWER: **Tue**.", "Tuesday")
    assert not is_correct("ANSWER: Monday", "Tuesday")


def test_missing_answer_is_wrong():
    assert not is_correct("no final line", "")


def test_family_average_is_macro():
    assert family_accuracy([("a", True)] * 9 + [("b", False)]) == 0.5


def test_objective():
    assert objective(0.9, 0.6, 0.25) == pytest.approx(0.477, abs=1e-3)
    assert objective(0.9, 0.6, 0.0) == 0.0
