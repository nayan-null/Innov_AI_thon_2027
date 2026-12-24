"""Run the real `solve.py` on the kit's dev puzzles, exactly as a submission would.

Kaggle runs this file as a script. It mounts the training kernel's merged
weights, builds the pinned environment, and runs solve.py unchanged, so what
comes back is a genuine submission: predictions.csv, generations.jsonl and
run_info.json. Scoring happens off the GPU, with the organisers' own
evaluate.py, against labels that never leave the laptop.

    python kaggle_jobs/devrun/devrun.py --dry-run --work DIR --tmp DIR
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

INPUT = Path("/kaggle/input")
INPUT_NAMES = ("dev_inputs.jsonl", "dev_inputs.jsonl.gz")
EXTRA_PACKAGES = ["accelerate", "datasets"]
INSTALL_TRIES = 3


def write_json(path: Path, content: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    os.replace(temporary, path)


def find_source(tmp: Path) -> Path:
    source = tmp / "src"
    shutil.rmtree(source, ignore_errors=True)
    tarballs = sorted(path for path in INPUT.rglob("source.tar*") if path.is_file())
    if tarballs:
        with tarfile.open(tarballs[0]) as tar:
            tar.extractall(source, filter="data")
        return source
    for found in sorted(INPUT.rglob("solve.py")):
        shutil.copytree(found.parent, source)
        return source
    raise FileNotFoundError(f"the source dataset is not under {INPUT}")


def find_one(folder: Path, names) -> Path:
    for name in names:
        found = sorted(path for path in folder.rglob(name) if path.is_file())
        if found:
            return found[0]
    raise FileNotFoundError(f"none of {names} is under {folder}")


BASE_MODEL = "Qwen/Qwen3-1.7B"


def find_weights(python: str, tmp: Path, env: dict) -> tuple[Path, str]:
    """The trained weights if a training kernel is mounted, else the base model.

    With no `kernel_sources`, this job measures the untrained model on the same
    puzzles, which is the comparison the report's ablation needs. solve.py runs
    offline and wants a directory, so the base model is fetched here first.
    """
    for found in sorted(INPUT.rglob("merged/config.json")):
        return found.parent, "trained"
    target = tmp / "base"
    subprocess.run(
        [python, "-c",
         "import sys; from huggingface_hub import snapshot_download;"
         " print(snapshot_download(sys.argv[1], local_dir=sys.argv[2]))",
         BASE_MODEL, str(target)],
        check=True, env=env,
    )
    return target, "base"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--work", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--tmp", type=Path, default=Path("/tmp/devrun"))
    args, _ = parser.parse_known_args(argv)

    work, tmp = args.work.resolve(), args.tmp.resolve()
    tmp.mkdir(parents=True, exist_ok=True)
    report = {"stages": {}}
    write_json(work / "devrun.json", report)

    source = Path(__file__).resolve().parents[2] if args.dry_run else find_source(tmp)
    puzzles = find_one(source if args.dry_run else INPUT, INPUT_NAMES)
    report["input"] = str(puzzles)
    write_json(work / "devrun.json", report)

    env = {k: v for k, v in os.environ.items() if k not in ("MPLBACKEND", "PYTHONHOME")}
    env.update(PYTHONPATH=str(source), PYTHONUNBUFFERED="1", HF_HOME=str(tmp / "hf"),
               UV_CACHE_DIR=str(tmp / "uv-cache"), VLLM_NO_USAGE_STATS="1",
               CUDA_VISIBLE_DEVICES="0")

    if args.dry_run:
        python = sys.executable
        weights = Path(os.environ.get("DEVRUN_WEIGHTS", "out/merged")).resolve()
        report["model"] = "dry-run"
    else:
        subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True, env=env)
        uv = [sys.executable, "-m", "uv"]
        folder = tmp / "env"
        python = str(folder / "bin" / "python")
        subprocess.run([*uv, "venv", "--python", "3.14", folder], check=True, env=env)
        install = [*uv, "pip", "install", "--python", python, "-r",
                   str(source / "requirements.txt"), *EXTRA_PACKAGES]
        # vLLM's dependency tree is large and PyPI sometimes times out part way
        # through it. A retry costs a minute; losing the run costs the slot.
        for attempt in range(INSTALL_TRIES):
            done = subprocess.run(install, env=env, cwd=source)
            if done.returncode == 0:
                break
            report["stages"][f"install_attempt_{attempt + 1}"] = done.returncode
            write_json(work / "devrun.json", report)
            if attempt == INSTALL_TRIES - 1:
                raise RuntimeError(f"the environment would not build in {INSTALL_TRIES} tries")
            time.sleep(30)
        weights, which = find_weights(python, tmp, env)
        report["model"] = which
    report["weights"] = str(weights)
    write_json(work / "devrun.json", report)

    out_dir = work / "dev"
    started = time.monotonic()
    done = subprocess.run(
        [python, str(source / "solve.py"), "--input", str(puzzles),
         "--output-dir", str(out_dir), "--weights-dir", str(weights)],
        env=env, cwd=source,
    )
    report["stages"]["solve"] = {
        "returncode": done.returncode,
        "seconds": round(time.monotonic() - started, 1),
    }
    # solve.py writes valid files before loading anything, so these exist even
    # when it fails; that is the whole point of checking them here.
    for name in ("predictions.csv", "generations.jsonl", "run_info.json"):
        path = out_dir / name
        report["stages"].setdefault("files", {})[name] = (
            path.stat().st_size if path.exists() else None
        )
    write_json(work / "devrun.json", report)


if __name__ == "__main__":
    main()
