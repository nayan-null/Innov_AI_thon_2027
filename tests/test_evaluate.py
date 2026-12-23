"""The scoring half of the evaluation job, which runs without a GPU."""

import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "kaggle_jobs" / "evaluate"))
import evaluate  # noqa: E402

ROWS = [
    {"family": "a", "level": 1, "prompt": "p", "trace": "t", "answer": "7"},
    {"family": "a", "level": 1, "prompt": "q", "trace": "t", "answer": "8"},
    {"family": "b", "level": 1, "prompt": "r", "trace": "t", "answer": "9"},
]


def test_score_is_macro_over_families():
    """Family a gets one of two right, family b one of one: the mean is 0.75."""
    outputs = [["ANSWER: 7"], ["ANSWER: nope"], ["ANSWER: 9"]]
    found = evaluate.score(ROWS, outputs)
    assert found["family_accuracy"] == pytest.approx(0.75)
    assert found["overall"] == pytest.approx(2 / 3)
    assert found["per_family"] == {"a": 0.5, "b": 1.0}


def test_score_normalises_like_the_official_scorer():
    outputs = [["reasoning\nANSWER: **7**."], ["ANSWER: 8 "], ["ANSWER: nine"]]
    found = evaluate.score(ROWS, outputs)
    assert found["per_family"]["a"] == 1.0
    assert found["per_family"]["b"] == 0.0


def test_score_votes_across_samples():
    """Three samples agreeing on the wrong answer still lose to nothing else."""
    outputs = [
        ["ANSWER: 1", "ANSWER: 7", "ANSWER: 7"],
        ["ANSWER: 8", "ANSWER: 8", "ANSWER: 3"],
        ["no answer at all", "ANSWER: 9", "ANSWER: 9"],
    ]
    found = evaluate.score(ROWS, outputs)
    assert found["per_family"] == {"a": 1.0, "b": 1.0}


def test_score_counts_an_empty_sample_list_as_wrong():
    found = evaluate.score(ROWS, [[], [], []])
    assert found["family_accuracy"] == 0.0


def test_read_rows_takes_either_form(tmp_path):
    plain = tmp_path / "seen.jsonl"
    plain.write_text(json.dumps(ROWS[0]) + "\n", encoding="utf-8")
    zipped = tmp_path / "seen.jsonl.gz"
    with gzip.open(zipped, "wt", encoding="utf-8") as f:
        f.write(json.dumps(ROWS[0]) + "\n")
    assert evaluate.read_rows(plain) == [ROWS[0]] == evaluate.read_rows(zipped)


def test_find_proxies_finds_the_built_files(tmp_path):
    (tmp_path / "data" / "proxies").mkdir(parents=True)
    for name in ("seen", "harder"):
        with gzip.open(tmp_path / "data" / "proxies" / f"{name}.jsonl.gz", "wt") as f:
            f.write(json.dumps(ROWS[0]) + "\n")
    found = evaluate.find_proxies(tmp_path)
    assert sorted(found) == ["harder", "seen"]
