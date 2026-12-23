import hashlib
import json
import random
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from transformers import AutoTokenizer

import solve
from kaggle_jobs.pack import pack
from kaggle_jobs.speed import speed
from train.sft import tokenize_row

MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("n_tokens", [600, 2048])
def test_synthetic_rows_have_exactly_the_asked_length(n_tokens):
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    rows = [speed.synthetic_row(tokenizer, n_tokens, random.Random(i)) for i in range(3)]

    assert [len(tokenize_row(tokenizer, row)["input_ids"]) for row in rows] == [n_tokens] * 3
    assert len({row["prompt"] for row in rows}) == 3
    assert set(rows[0]) == {"family", "level", "prompt", "trace", "answer"}


def job(tmp_path, budget=600):
    return speed.Job(tmp_path, budget)


def stages(tmp_path):
    return json.loads((tmp_path / "results.json").read_text())["stages"]


def python(code):
    return [sys.executable, "-c", code]


def test_a_failed_stage_is_recorded_and_the_next_one_runs(tmp_path):
    run = job(tmp_path)

    assert not run.stage("bad", python("raise SystemExit('boom')"), timeout=60)
    assert run.stage("good", python("pass"), timeout=60)
    assert stages(tmp_path)["bad"]["status"] == "failed"
    assert "boom" in stages(tmp_path)["bad"]["error"]
    assert stages(tmp_path)["good"]["status"] == "ok"


def test_a_stage_over_its_timeout_is_stopped_and_keeps_what_it_wrote(tmp_path):
    run = job(tmp_path)
    out = tmp_path / "partial.json"
    code = f"import time; open({str(out)!r}, 'w').write('{{\"startup_seconds\": 3}}'); time.sleep(60)"

    assert not run.stage("slow", python(code), timeout=2, result=out)
    record = stages(tmp_path)["slow"]
    assert record["status"] == "timeout" and record["startup_seconds"] == 3
    assert record["seconds"] < 30


def test_no_stage_starts_once_the_time_budget_is_used(tmp_path):
    run = job(tmp_path, budget=0)

    assert not run.stage("late", python("raise SystemExit(1)"), timeout=60)
    assert stages(tmp_path)["late"]["status"] == "skipped"


@pytest.mark.parametrize("layout", ["tarball", "unpacked", "unpacked into a folder named after it"])
def test_source_is_found_however_kaggle_mounts_it(monkeypatch, tmp_path, layout):
    dataset = tmp_path / "input/puzzle-sft-source"
    if layout == "tarball":
        dataset.mkdir(parents=True)
        pack(dataset)
    else:
        folder = dataset if layout == "unpacked" else dataset / "source.tar.gz"
        (folder / "train").mkdir(parents=True)
        (folder / "train/sft.py").write_text("")
    monkeypatch.setattr(speed, "INPUT", tmp_path / "input")

    source, digest = speed.find_source(tmp_path / "tmp")

    assert (source / "train/sft.py").is_file()
    # Which code ran: the tarball's hash, or one over the files if Kaggle unpacked it.
    if layout == "tarball":
        expected = hashlib.sha256((dataset / "source.tar.gz").read_bytes()).hexdigest()
        assert digest == {"source_tarball_sha256": expected}
    else:
        assert digest == {"source_files_sha256": speed.tree_sha256(source)}
        (source / "train/sft.py").write_text("changed")
        assert speed.tree_sha256(source) != digest["source_files_sha256"]


@pytest.mark.parametrize("working, tried", [
    ("env_py3.14", ["env_py3.14"]),
    ("env_py3.13", ["env_py3.14", "env_py3.13"]),
    ("env_py3.13_no_vllm", ["env_py3.14", "env_py3.13", "env_py3.13_no_vllm"]),
])
def test_environment_falls_back_until_one_installs(monkeypatch, tmp_path, working, tried):
    stages_run = {}

    def fake_stage(name, *commands, **kwargs):
        stages_run[name] = commands
        return name in ("install_uv", "freeze", working)

    space = speed.Workspace(job(tmp_path), ROOT, tmp_path, dry_run=False)
    monkeypatch.setattr(space.job, "stage", fake_stage)

    assert speed.build_environment(space)
    assert [name for name in stages_run if name.startswith("env_")] == tried
    assert space.python == str(tmp_path / working / "bin/python")
    assert space.job.results["environment"] == working
    venv, install, _ = stages_run[working]
    assert venv[-2] == ("3.14" if working == "env_py3.14" else "3.13")
    assert "trl==1.20.0" in install
    pins = Path(install[install.index("-r") + 1]).read_text()
    assert ("vllm==0.32.0" in pins) == (not working.endswith("no_vllm"))
    assert "torch==2.13.0" in pins


def test_results_record_which_source_ran(monkeypatch, tmp_path):
    monkeypatch.setattr(speed, "INPUT", tmp_path / "input")
    (tmp_path / "input").mkdir()
    pack(tmp_path / "input")
    monkeypatch.setattr(speed, "run_job", lambda space: None)

    speed.main(["--work", str(tmp_path / "work"), "--tmp", str(tmp_path / "tmp")])

    results = json.loads((tmp_path / "work/results.json").read_text())
    expected = hashlib.sha256((tmp_path / "input/source.tar.gz").read_bytes()).hexdigest()
    assert results["source_tarball_sha256"] == expected


def test_facts_keeps_the_driver_report_when_the_devices_cannot_be_read(monkeypatch, tmp_path):
    def too_old(index):
        raise RuntimeError("The NVIDIA driver on your system is too old")

    monkeypatch.setattr(speed, "nvidia_smi", lambda: "Driver Version: 470")
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    monkeypatch.setattr(torch.cuda, "get_device_properties", too_old)

    with pytest.raises(RuntimeError, match="too old"):
        speed.facts({}, tmp_path / "facts.json")

    facts = json.loads((tmp_path / "facts.json").read_text())
    assert facts["nvidia_smi"] == "Driver Version: 470"
    assert facts["torch"] == torch.__version__ and "torch_cuda" in facts


def test_driver_is_recorded_before_the_environment_is_built(monkeypatch, tmp_path):
    space = speed.Workspace(job(tmp_path), ROOT, tmp_path, dry_run=False)
    monkeypatch.setattr(speed, "nvidia_smi", lambda: "Driver Version: 570")
    monkeypatch.setattr(speed, "build_environment", lambda space: False)

    speed.run_job(space)

    results = json.loads((tmp_path / "results.json").read_text())
    assert results["nvidia_smi"] == "Driver Version: 570"


# Stands for a training run that is too slow: it reports 12 steps in 60 s, then hangs.
SLOW_PYTHON = """#!{python}
import json, pathlib, sys, time
if len(sys.argv) == 1:
    sys.exit()
out = pathlib.Path(sys.argv[sys.argv.index("--out") + 1])
out.mkdir(parents=True)
(out / "progress.json").write_text(json.dumps({{"steps": 12, "train_seconds": 60.0}}))
time.sleep(60)
"""


def test_slow_training_still_gives_a_partial_speed(monkeypatch, tmp_path):
    monkeypatch.setattr(speed, "gpu_memory", lambda: None)
    fake = tmp_path / "python"
    fake.write_text(SLOW_PYTHON.format(python=sys.executable))
    fake.chmod(0o755)
    # macOS checks a new script on its first run, which can outlast the timeout below.
    subprocess.run([fake], check=True)
    space = speed.Workspace(job(tmp_path), ROOT, tmp_path, dry_run=False, python=str(fake))

    assert speed.train(space, "sft", "rows", 60, 600, {"name": "m", "revision": "abc"}, 3) is None

    record = stages(tmp_path)["sft"]
    assert record["status"] == "timeout"
    assert (record["partial_steps"], record["partial_train_seconds"]) == (12, 60.0)
    assert record["partial_tokens_per_s"] == 12 * 32 * 600 / 60
    assert "tokens_per_s" not in record


@pytest.mark.parametrize("requested, budget, reserve, given, shortened", [
    (100, 600, 0, 100, False),
    (1000, 600, 0, 600, True),
    (1000, 600, 400, 200, True),
])
def test_each_stage_records_its_timeout(tmp_path, requested, budget, reserve, given, shortened):
    run = job(tmp_path, budget=budget)

    assert run.stage("s", python("pass"), timeout=requested, reserve=reserve)

    record = stages(tmp_path)["s"]
    assert record["timeout_seconds"] == pytest.approx(given, abs=2)
    assert record["shortened_by_budget"] is shortened


def test_a_stage_cannot_use_the_time_reserved_for_later_ones(tmp_path):
    run = job(tmp_path, budget=600)

    assert not run.stage("s", python("pass"), timeout=100, reserve=590)
    assert stages(tmp_path)["s"]["status"] == "skipped"
    assert "reserved" in stages(tmp_path)["s"]["error"]


@pytest.mark.parametrize("readings, start", [
    ([{"0": 9000}, {"0": 9000}, {"0": 3}], {"0": 3}),
    ([{"0": 9000}], {"0": 9000}),  # never released: go on, and say so
])
def test_gpu_stages_wait_for_the_memory_to_be_released(monkeypatch, tmp_path, readings, start):
    remaining = list(readings)
    monkeypatch.setattr(
        speed, "gpu_memory", lambda: remaining.pop(0) if len(remaining) > 1 else remaining[0]
    )
    monkeypatch.setattr(speed, "RELEASE_SECONDS", 0.5)
    monkeypatch.setattr(speed, "POLL_SECONDS", 0.01)

    job(tmp_path).stage("s", python("pass"), timeout=60, gpu=True)

    assert stages(tmp_path)["s"]["start_memory_mib"] == start


def run_with_fake_stages(monkeypatch, tmp_path, out_of_memory=()):
    """run_job with every stage faked; returns the records and each stage's arguments."""
    space = speed.Workspace(job(tmp_path, budget=6600), ROOT, tmp_path, dry_run=False)
    calls = {}

    def build(space):
        space.vllm, space.python_version = True, "3.13.9"
        return True

    def stage(name, *commands, **kwargs):
        calls[name] = kwargs
        record = space.job.results["stages"][name] = {"status": "ok"}
        if name in out_of_memory:
            (tmp_path / "logs" / f"{name}.log").write_text("CUDA out of memory")
            record["status"] = "failed"
            return False
        if name == "facts":
            record["gpus"] = [{}, {}]
        elif name == "download":
            record.update(path=str(tmp_path), revision="abc")
        elif name.startswith("sft"):
            logs = tmp_path / name / "logs"
            logs.mkdir(parents=True)
            (logs / "config.json").write_text(json.dumps({"steps": 5, "train_seconds": 10}))
        return True

    monkeypatch.setattr(speed, "nvidia_smi", lambda: None)
    monkeypatch.setattr(speed, "build_environment", build)
    monkeypatch.setattr(space.job, "stage", stage)
    speed.run_job(space)
    return space.job.results["stages"], calls


@pytest.mark.parametrize("out_of_memory, sft_stages, batch", [
    ((), ["sft_600", "sft_2048"], 8),
    (("sft_600",), ["sft_600", "sft_600_batch4", "sft_2048"], 4),
])
def test_long_rows_start_at_the_batch_size_that_worked(
    monkeypatch, tmp_path, out_of_memory, sft_stages, batch
):
    records, _ = run_with_fake_stages(monkeypatch, tmp_path, out_of_memory)

    assert [name for name in records if name.startswith("sft")] == sft_stages
    assert records["sft_2048"]["batch_size"] == batch


def test_training_leaves_time_for_vllm_and_gpu_stages_wait(monkeypatch, tmp_path):
    records, calls = run_with_fake_stages(monkeypatch, tmp_path)

    for name in ("sft_600", "sft_2048"):
        assert calls[name]["reserve"] >= calls["merge"]["reserve"] >= speed.VLLM_RESERVE_SECONDS
    assert not calls["vllm_speed"].get("reserve")
    assert [name for name, kwargs in calls.items() if kwargs.get("gpu")] == [
        "sft_600", "sft_2048", "vllm_speed", "vllm_lora", "transformers",
    ]
    assert records["vllm_speed"]["python"] == records["vllm_lora"]["python"] == "3.13.9"


def test_solve_and_the_speed_test_share_the_engine_arguments(monkeypatch, tmp_path):
    built = []

    class FakeLLM:
        def __init__(self, **kwargs):
            built.append(kwargs)

        def get_tokenizer(self):
            return AutoTokenizer.from_pretrained(MODEL)

        def generate(self, prompts, params, **kwargs):
            n = getattr(params, "max_tokens")
            output = SimpleNamespace(text="x", token_ids=[0] * n)
            return [SimpleNamespace(outputs=[output]) for _ in prompts]

    fake = ModuleType("vllm")
    fake.LLM, fake.SamplingParams = FakeLLM, SimpleNamespace
    monkeypatch.setitem(sys.modules, "vllm", fake)

    solve.load_vllm(tmp_path)
    out = tmp_path / "vllm.json"
    speed.vllm_speed({"weights": str(tmp_path), "prompts": 3}, out)

    assert built[0] == built[1] == {"model": str(tmp_path), **solve.ENGINE_ARGS}
    result = json.loads(out.read_text())
    assert result["ignore_eos"] is True
    assert [(t["max_tokens"], t["output_tokens"]) for t in result["throughput"]] == [
        (400, 1200), (1024, 3072),
    ]


# Stands for the environment's Python: out of memory at batch size 8, fine at 4.
FAKE_PYTHON = """#!{python}
import json, pathlib, sys
args = sys.argv[1:]
if args[args.index("--batch-size") + 1] == "8":
    sys.exit("torch.OutOfMemoryError: CUDA out of memory")
logs = pathlib.Path(args[args.index("--out") + 1], "logs")
logs.mkdir(parents=True)
(logs / "config.json").write_text(json.dumps(
    {{"steps": 5, "train_seconds": 10.0, "command": args}}
))
"""


def test_training_uses_the_launcher_and_retries_at_batch_4(tmp_path):
    fake = tmp_path / "python"
    fake.write_text(FAKE_PYTHON.format(python=sys.executable))
    fake.chmod(0o755)
    space = speed.Workspace(job(tmp_path), ROOT, tmp_path, dry_run=False, python=str(fake))

    checkpoint, record = speed.train(
        space, "sft", "rows.jsonl.gz", 5, 2048, {"name": "m", "revision": "abc"}, 60
    )

    assert checkpoint == tmp_path / "sft_batch4/checkpoint-5"
    assert (record["batch_size"], record["tokens_per_s"]) == (4, 5 * 32 * 2048 / 10)
    assert stages(tmp_path)["sft"]["status"] == "failed"
    command = json.loads((tmp_path / "logs/sft_batch4/config.json").read_text())["command"]
    assert command[:8] == [
        "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
        "-m", "train.sft", "--data",
    ]
    assert command[-2:] == ["--revision", "abc"]


@pytest.mark.slow
def test_dry_run(tmp_path):
    """The whole job on the tiny model and the CPU. vLLM is not installed here."""
    subprocess.run(
        [sys.executable, ROOT / "kaggle_jobs/speed/speed.py", "--dry-run", "--work", tmp_path / "work",
         "--tmp", tmp_path / "tmp"],
        check=True, timeout=600,
    )
    results = json.loads((tmp_path / "work/results.json").read_text())
    status = {name: record["status"] for name, record in results["stages"].items()}

    assert status == {
        "check_env": "ok", "facts": "ok", "download": "ok", "rows": "ok", "sft_600": "ok",
        "sft_2048": "ok", "merge": "ok", "vllm_speed": "failed", "vllm_lora": "failed",
        "transformers": "ok",
    }, results["stages"]
    assert results["stages"]["sft_600"]["tokens_per_s"] > 0
    assert results["main_run_rows"] > 0
    assert results["stages"]["transformers"]["prompts"] == 32
    assert "vllm" in results["stages"]["vllm_speed"]["error"]
    assert (tmp_path / "work/logs/sft_600/config.json").is_file()
