"""The training run on Kaggle's two T4s: LoRA fine-tune, merge, and keep the logs.

Kaggle runs this file as a script. It unpacks the source dataset, builds the
same pinned environment the speed test measured, trains, merges, and leaves the
weights and the required `logs/` folder in /kaggle/working.

    python kaggle_jobs/train/train.py --dry-run --work DIR --tmp DIR

Every stage writes into results.json as it finishes, so a run that dies still
says how far it got. Batch 4 with accumulation 8 comes from the speed test:
batch 8 ran out of memory on long rows, and an out-of-memory death mid-run
cannot be afforded.
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B"
TINY_MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
INPUT = Path("/kaggle/input")
BUDGET_SECONDS = 11 * 3600  # Kaggle stops a session at 12 hours
MERGE_RESERVE_SECONDS = 20 * 60
KILL_GRACE_SECONDS = 45
BATCH_SIZE = 4  # per card; 8 ran out of memory on 2,048-token rows
EXTRA_PACKAGES = ["trl==1.20.0", "accelerate", "datasets"]
# Kaggle unpacks a gzipped dataset file and serves it under the bare name, so
# both forms are looked for. `mixed` comes first: it is the run that includes
# the organisers' own rows, and `main` is the generated-only set kept beside it.
DATA_NAMES = ("mixed.jsonl.gz", "mixed.jsonl", "main.jsonl.gz", "main.jsonl")


def write_json(path: Path, content: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    os.replace(temporary, path)


def nvidia_smi() -> str | None:
    try:
        done = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout + done.stderr


class Job:
    """The stages run so far, saved to results.json after each change."""

    def __init__(self, work: Path, budget: float = BUDGET_SECONDS):
        self.work = work
        self.deadline = time.monotonic() + budget
        (work / "logs").mkdir(parents=True, exist_ok=True)
        self.results = {"stages": {}, "nvidia_smi": nvidia_smi()}
        self.save()

    def save(self) -> None:
        write_json(self.work / "results.json", self.results)

    def skip(self, name: str, why: str) -> None:
        self.results["stages"][name] = {"status": "skipped", "error": why}
        print(f"== {name}: skipped, {why}", flush=True)
        self.save()

    def stage(self, name: str, *commands: list, timeout: float, env: dict | None = None,
              cwd: Path | None = None, reserve: float = 0) -> bool:
        remaining = self.deadline - time.monotonic() - reserve
        if remaining < 60:
            self.skip(name, "the time left is reserved for the merge")
            return False
        timeout = min(timeout, remaining)
        log = self.work / "logs" / f"{name}.log"
        record = self.results["stages"][name] = {
            "status": "running", "timeout_seconds": round(timeout),
        }
        self.save()
        print(f"== {name}: up to {timeout:.0f} s", flush=True)
        started = time.monotonic()
        status = "ok"
        with open(log, "w") as out:
            for command in commands:
                status = self._run(command, started + timeout - time.monotonic(), out, env, cwd)
                if status != "ok":
                    break
        record.update(status=status, seconds=round(time.monotonic() - started, 1))
        if status != "ok":
            record["error"] = log.read_text(errors="replace")[-3000:]
        print(json.dumps(record, indent=2), flush=True)
        self.save()
        return status == "ok"

    def _run(self, command, timeout, log, env, cwd) -> str:
        try:
            process = subprocess.Popen(
                [str(part) for part in command], stdout=log, stderr=subprocess.STDOUT,
                env=env, cwd=cwd, start_new_session=True,
            )
        except OSError as error:
            log.write(f"{error}\n")
            log.flush()
            return "failed"
        try:
            return "ok" if process.wait(timeout=max(timeout, 1)) == 0 else "failed"
        except subprocess.TimeoutExpired:
            self._signal(process, signal.SIGTERM)
            try:
                process.wait(timeout=KILL_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                pass
            return "timeout"
        finally:
            self._signal(process, signal.SIGKILL)
            process.wait()

    @staticmethod
    def _signal(process, number: int) -> None:
        try:
            os.killpg(process.pid, number)
        except OSError:
            pass


def find_source(tmp: Path) -> Path:
    """Unpack the source dataset; Kaggle may have unpacked the tarball already."""
    source = tmp / "src"
    shutil.rmtree(source, ignore_errors=True)
    tarballs = sorted(path for path in INPUT.rglob("source.tar*") if path.is_file())
    if tarballs:
        with tarfile.open(tarballs[0]) as tar:
            tar.extractall(source, filter="data")
        return source
    for trainer in sorted(INPUT.rglob("train/sft.py")):
        shutil.copytree(trainer.parent.parent, source)
        return source
    raise FileNotFoundError(f"the source dataset is not under {INPUT}")


def find_data(source: Path) -> Path:
    """The built training file, from the dataset or from the unpacked source."""
    for folder in (INPUT, source):
        for name in DATA_NAMES:
            found = sorted(path for path in folder.rglob(name) if path.is_file())
            if found:
                return found[0]
    raise FileNotFoundError(f"none of {DATA_NAMES} is in {INPUT} or {source}")


def environment(source: Path, tmp: Path, **extra) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in ("MPLBACKEND", "PYTHONHOME")}
    env.update(PYTHONPATH=str(source), PYTHONUNBUFFERED="1", HF_HOME=str(tmp / "hf"))
    env.update(extra)
    return env


def build_environment(job: Job, source: Path, tmp: Path, env: dict) -> str | None:
    """The pinned environment the speed test proved, or None if it will not build."""
    install = [sys.executable, "-m", "pip", "install", "uv"]
    if not job.stage("install_uv", install, timeout=600, env=env):
        return None
    uv = [sys.executable, "-m", "uv"]
    folder = tmp / "env"
    python = str(folder / "bin" / "python")
    pins = (source / "requirements.txt").read_text().splitlines()
    # vLLM is not needed to train, and leaving it out halves the install.
    wanted = tmp / "train-pins.txt"
    wanted.write_text("".join(f"{line}\n" for line in pins if not line.startswith("vllm")))
    built = job.stage(
        "env",
        [*uv, "venv", "--python", "3.14", folder],
        [*uv, "pip", "install", "--python", python, "-r", wanted, *EXTRA_PACKAGES],
        timeout=1800, env=env, cwd=source,
    )
    if not built:
        return None
    job.stage("freeze", [*uv, "pip", "freeze", "--python", python], timeout=120, env=env)
    return python


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--work", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--tmp", type=Path, default=Path("/tmp/train"))
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--max-rows", type=int, help="a seeded sample of the rows")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    args, _ = parser.parse_known_args(argv)

    work, tmp = args.work.resolve(), args.tmp.resolve()
    tmp.mkdir(parents=True, exist_ok=True)
    job = Job(work)
    try:
        source = Path(__file__).resolve().parents[2] if args.dry_run else find_source(tmp)
        data = find_data(source)
        job.results["data"] = str(data)
        env = environment(source, tmp)
        python = sys.executable if args.dry_run else build_environment(job, source, tmp, env)
        if python is None:
            return
        model = TINY_MODEL if args.dry_run else MODEL

        out = tmp / "adapter"
        launcher = [] if args.dry_run else [
            "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
        ]
        command = [
            python, *launcher, "-m", "train.sft", "--data", data, "--model", model,
            "--out", out, "--batch-size", BATCH_SIZE, "--lr", args.lr, "--seed", args.seed,
        ]
        if args.max_steps:
            command += ["--max-steps", args.max_steps]
        if args.max_rows:
            command += ["--max-rows", args.max_rows]
        trained = job.stage(
            "sft", command, timeout=BUDGET_SECONDS, env=env, cwd=source,
            reserve=MERGE_RESERVE_SECONDS,
        )
        # The logs are a required deliverable, so they are kept either way.
        if (out / "logs").is_dir():
            shutil.copytree(out / "logs", work / "logs", dirs_exist_ok=True)
            job.save()
        if not trained:
            return

        config = json.loads((out / "logs" / "config.json").read_text())
        job.results["train"] = config
        job.save()
        checkpoint = out / f"checkpoint-{config['steps']}"
        merged = work / "merged"
        merge = [
            python, "-m", "train.merge", "--adapter", checkpoint, "--model", model,
            "--out", merged, "--logs", work / "logs",
        ]
        if job.stage("merge", merge, timeout=MERGE_RESERVE_SECONDS, env=env, cwd=source):
            # The adapter is small and worth keeping beside the merged weights.
            shutil.copytree(checkpoint, work / "adapter", dirs_exist_ok=True)
        job.save()
    except Exception as error:
        job.results["error"] = repr(error)
        job.save()
        raise


if __name__ == "__main__":
    main()
