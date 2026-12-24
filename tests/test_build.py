"""The dataset builder: the mix, no leakage, no level 6, and byte-identical builds."""

import gzip
import json
import subprocess
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path

import pytest

from puzzles.build import (
    HARDER_LEVEL,
    MAX_ROW_TOKENS,
    ROW_FIELDS,
    build,
    draw,
    fingerprint,
    fingerprints,
    leaks,
    proxies,
    trace_budget,
    within_budget,
    write_rows,
)
from puzzles.core import FAMILIES
import puzzles.families  # noqa: F401  -- importing registers every family

SMALL = {"name": "small", "rows": 24, "levels": [1, 2, 3], "seed_base": 0}


def _config(**extra):
    return {**SMALL, "families": sorted(FAMILIES)[:2], **extra}


def test_rows_are_split_evenly_between_families():
    rows = build(_config(rows=24))
    counts = Counter(row["family"] for row in rows)
    assert len(rows) == 24
    assert max(counts.values()) - min(counts.values()) <= 1


def test_an_odd_total_differs_by_at_most_one_row():
    rows = build(_config(rows=25))
    counts = Counter(row["family"] for row in rows)
    assert len(rows) == 25
    assert max(counts.values()) - min(counts.values()) <= 1


def test_rows_carry_what_the_trainer_reads():
    for row in build(_config()):
        assert set(row) == set(ROW_FIELDS)
        assert row["trace"].endswith(f"ANSWER: {row['answer']}")


def test_level_six_is_never_trained_on():
    with pytest.raises(ValueError, match=f"level {HARDER_LEVEL}"):
        build(_config(levels=[1, HARDER_LEVEL]))


def test_an_unregistered_family_is_named():
    with pytest.raises(KeyError, match="no family 'nonesuch'"):
        build(_config(families=["nonesuch"]))


def test_drawn_rows_are_distinct_puzzles():
    rows = draw(sorted(FAMILIES)[0], 30, [1, 2, 3], None, 0)
    assert len({fingerprint(row["prompt"]) for row in rows}) == 30


def test_a_style_can_be_pinned():
    name = sorted(FAMILIES)[0]
    style = FAMILIES[name].styles[0]
    rows = draw(name, 6, [2], [style], 0)
    assert len(rows) == 6


def test_fingerprint_ignores_who_the_people_are():
    a = fingerprint("Meera is taller than Rahul. Who is 1st?")
    b = fingerprint("Asha is taller than Kabir. Who is 1st?")
    assert a == b


def test_fingerprint_counts_swapped_roles_as_the_same_puzzle():
    """Numbering by first appearance is what the plan asks for: the same puzzle
    with the two people exchanged teaches nothing the first one did not."""
    assert fingerprint("Meera is taller than Rahul.") == fingerprint("Rahul is taller than Meera.")
    assert fingerprint("Meera is taller than Rahul.") != fingerprint("Meera is shorter than Rahul.")


def test_fingerprint_keeps_numbers_and_operators():
    assert fingerprint("A > B") != fingerprint("A < B")
    assert fingerprint("add 12") != fingerprint("add 13")


def test_proxies_do_not_share_a_puzzle_with_training():
    """Disjoint seed ranges are not enough: two seeds can draw the same puzzle."""
    trained = sorted(FAMILIES)[:2]
    rows = build(_config(families=trained, rows=20))
    made = proxies(trained, [], fingerprints(rows))
    for name, proxy in made.items():
        assert not leaks(rows, proxy), f"{name} shares a puzzle with training"



def test_the_harder_proxy_is_all_level_six():
    made = proxies(sorted(FAMILIES)[:1], [])
    assert {row["level"] for row in made["harder"]} == {HARDER_LEVEL}
    assert {row["level"] for row in made["seen"]} <= {1, 2, 3}


def test_held_out_families_are_the_unseen_proxy():
    names = sorted(FAMILIES)
    made = proxies(names[:1], names[1:2])
    assert {row["family"] for row in made["unseen"]} == {names[1]}
    assert names[1] not in {row["family"] for row in made["seen"]}


def test_every_row_fits_the_trainer():
    summary = trace_budget(build(_config()))
    assert summary["max"] <= MAX_ROW_TOKENS


def test_the_trace_budget_is_reported_and_judged():
    assert within_budget({"median": 350, "p90": 600, "max": 800})
    assert not within_budget({"median": 351, "p90": 600, "max": 800})
    assert not within_budget({"median": 350, "p90": 601, "max": 800})
    assert not within_budget({"median": 350, "p90": 600, "max": 801})


def test_written_rows_read_back(tmp_path):
    rows = build(_config())
    path = write_rows(tmp_path / "out.jsonl.gz", rows)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        assert [json.loads(line) for line in f] == rows


_BUILD = """
import json, sys
from pathlib import Path
from puzzles.build import build, write_rows
config = json.loads(sys.argv[1])
write_rows(Path(sys.argv[2]), build(config))
"""


@pytest.mark.parametrize("seeds", [("1", "2")])
def test_two_builds_have_the_same_bytes(tmp_path, seeds):
    """Whatever PYTHONHASHSEED is, so a rebuild is checkable against its hash."""
    digests = []
    for number, seed in enumerate(seeds):
        out = tmp_path / f"build{number}" / "rows.jsonl.gz"
        subprocess.run(
            [sys.executable, "-c", _BUILD, json.dumps(_config()), str(out)],
            check=True, cwd=Path(__file__).resolve().parent.parent,
            env={"PYTHONHASHSEED": seed, "PATH": "/usr/bin:/bin", "HOME": str(Path.home())},
        )
        digests.append(sha256(out.read_bytes()).hexdigest())
    assert digests[0] == digests[1]


KIT_ROW = {
    "id": "arith-1", "family": "arith", "difficulty": 2, "answer_type": "integer",
    "question": "Q?", "answer": "68", "solution": "working\nANSWER: 68",
}


def _kit_file(tmp_path, count=8):
    path = tmp_path / "kit.jsonl"
    path.write_text("".join(
        json.dumps({**KIT_ROW, "id": f"a-{i}", "question": f"Q{i}?"}) + "\n"
        for i in range(count)
    ), encoding="utf-8")
    return path


def test_a_mixed_build_takes_from_the_kit_and_the_generators(tmp_path):
    config = {
        "name": "mixed",
        "kit": {"path": str(_kit_file(tmp_path)), "difficulties": [1, 2, 3]},
        "groups": [{"families": sorted(FAMILIES)[:2], "levels": [4, 5], "rows": 6}],
    }
    rows = build(config)
    assert len(rows) == 14
    assert sum(r["family"] == "arith" for r in rows) == 8
    # The generated block is the only source above the kit's difficulties.
    assert {r["level"] for r in rows if r["family"] != "arith"} == {4, 5}


def test_groups_may_use_different_levels(tmp_path):
    names = sorted(FAMILIES)
    config = {"groups": [
        {"families": names[:1], "levels": [1], "rows": 3},
        {"families": names[1:2], "levels": [5], "rows": 3},
    ]}
    rows = build(config)
    assert {r["level"] for r in rows if r["family"] == names[0]} == {1}
    assert {r["level"] for r in rows if r["family"] == names[1]} == {5}


def test_a_group_still_refuses_level_six(tmp_path):
    with pytest.raises(ValueError, match="level 6"):
        build({"groups": [{"families": sorted(FAMILIES)[:1], "levels": [6], "rows": 2}]})


def test_trained_families_comes_from_the_config_not_the_registry():
    """A held-out family is registered too; it must not land in seen or harder."""
    from puzzles.build import trained_families

    config = {
        "groups": [{"families": ["seating", "ranking"], "levels": [1], "rows": 2},
                   {"families": ["coding"], "levels": [1], "rows": 2}],
        "held_out": ["truth_tellers", "syllogism"],
    }
    assert trained_families(config) == ["coding", "ranking", "seating"]


def test_trained_families_drops_a_held_out_name_listed_by_mistake():
    from puzzles.build import trained_families

    config = {"families": ["seating", "truth_tellers"], "held_out": ["truth_tellers"]}
    assert trained_families(config) == ["seating"]
