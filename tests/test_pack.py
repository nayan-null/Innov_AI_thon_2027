import json
import subprocess
import tarfile
from pathlib import Path

import pytest

from kaggle_jobs.pack import main, pack

JOBS = Path(__file__).resolve().parent.parent / "kaggle_jobs"


def test_pack_excludes_secrets(tmp_path):
    names = tarfile.open(pack(tmp_path)).getnames()
    assert not any(n.startswith((".venv", ".git/", "weights", "research_notes")) or n.endswith(".mcp.json") for n in names)
    assert not [n for n in names if n.startswith("docs/")]
    assert {
        "solve.py", "voting.py", "prompting.py", "requirements.txt", "requirements-dev.txt",
        "train/sft.py", "train/merge.py", "train/runlog.py", "evalkit/answers.py",
        "kaggle_jobs/pack.py", "kaggle_jobs/train/train.py",
        "data/mixed.jsonl.gz",
    } <= set(names)


def test_pack_takes_only_tracked_files_and_never_the_forbidden_ones(tmp_path):
    repo = tmp_path / "repo"
    tracked = ["keep.py", ".mcp.json", "sub/.mcp.json", "weights/model.safetensors",
               "research_notes/notes.txt", ".venv/pyvenv.cfg", "docs/plan.md"]
    for name in [*tracked, "untracked.py"]:
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("x")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "-f", *tracked], check=True)

    assert tarfile.open(pack(tmp_path / "out", root=repo)).getnames() == ["keep.py"]


def test_command_line_prepares_the_dataset_folder(tmp_path):
    main([str(tmp_path)])

    assert sorted(p.name for p in tmp_path.iterdir()) == ["dataset-metadata.json", "source.tar.gz"]


@pytest.mark.parametrize("job", ["train", "evaluate", "scalesweep", "devrun"])
def test_uploads_are_private_and_connected(job):
    kernel = json.loads((JOBS / job / "kernel-metadata.json").read_text())
    trainer = json.loads((JOBS / "train/kernel-metadata.json").read_text())
    dataset = json.loads((JOBS / "dataset-metadata.json").read_text())

    assert kernel["is_private"] is True
    assert kernel["enable_gpu"] is True and kernel["enable_internet"] is True
    assert kernel["machine_shape"] == "NvidiaTeslaT4"
    assert kernel["dataset_sources"] == [dataset["id"]]
    assert (JOBS / job / kernel["code_file"]).is_file()
    # Every scoring job reads the weights of the one training job.
    assert kernel["kernel_sources"] == ([] if job == "train" else [trainer["id"]])
