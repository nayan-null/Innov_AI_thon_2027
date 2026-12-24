"""Reading the organisers' starter-kit data as training rows."""

import json

import pytest

from puzzles.kit import FIELDS, ROW_FIELDS, as_row, load_kit

RAW = {
    "id": "arith-1", "family": "arith", "difficulty": 2, "answer_type": "integer",
    "question": "Q?", "answer": "68", "solution": "working\nANSWER: 68",
}


def _write(tmp_path, rows):
    path = tmp_path / "train.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_a_kit_row_becomes_a_training_row():
    assert as_row(RAW, FIELDS) == {
        "family": "arith", "level": 2, "prompt": "Q?", "trace": "working\nANSWER: 68",
        "answer": "68",
    }
    assert set(as_row(RAW, FIELDS)) == set(ROW_FIELDS)


@pytest.mark.parametrize("missing", ["question", "answer", "solution", "family", "difficulty"])
def test_a_missing_field_is_named_along_with_what_is_there(missing):
    raw = {k: v for k, v in RAW.items() if k != missing}
    with pytest.raises(KeyError, match=missing):
        as_row(raw, FIELDS)


def test_a_renamed_field_can_be_mapped(tmp_path):
    raw = {"id": "x", "family": "arith", "level": 1, "puzzle": "Q?", "answer": "1",
           "worked": "w\nANSWER: 1"}
    fields = {**FIELDS, "level": "level", "prompt": "puzzle", "trace": "worked"}
    assert as_row(raw, fields)["prompt"] == "Q?"


def test_rows_whose_solution_does_not_end_in_the_answer_are_dropped(tmp_path):
    good = dict(RAW)
    bad = {**RAW, "id": "arith-2", "solution": "ANSWER: 68\nand then some more"}
    rows, report = load_kit(_write(tmp_path, [good, bad]))
    assert report == {**report, "read": 2, "dropped_bad_ending": 1, "kept": 1}
    assert rows[0]["answer"] == "68"


def test_trailing_whitespace_does_not_count_as_a_bad_ending(tmp_path):
    rows, report = load_kit(_write(tmp_path, [{**RAW, "solution": "w\nANSWER: 68\n\n"}]))
    assert report["kept"] == 1 and rows[0]["trace"].endswith("ANSWER: 68")


def test_difficulties_can_be_restricted(tmp_path):
    rows = [{**RAW, "id": f"a-{d}", "difficulty": d} for d in (1, 2, 3, 4)]
    kept, report = load_kit(_write(tmp_path, rows), difficulties=(1, 2))
    assert report["kept"] == 2 and {r["level"] for r in kept} == {1, 2}


def test_a_sample_per_family_keeps_the_balance(tmp_path):
    rows = [{**RAW, "id": f"{fam}-{i}", "family": fam, "question": f"Q{i}?"}
            for fam in ("arith", "blood") for i in range(10)]
    kept, report = load_kit(_write(tmp_path, rows), per_family=4)
    assert report["per_family"] == {"arith": 4, "blood": 4}


def test_the_sample_is_the_same_every_time(tmp_path):
    rows = [{**RAW, "id": f"a-{i}", "question": f"Q{i}?"} for i in range(20)]
    path = _write(tmp_path, rows)
    first = [r["prompt"] for r in load_kit(path, per_family=5)[0]]
    second = [r["prompt"] for r in load_kit(path, per_family=5)[0]]
    assert first == second
