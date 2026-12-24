"""Score partial merges of the run-2 adapter, to see what the fine-tune cost.

Run 2 bought `seen` and `harder` by giving up `unseen`, which carries the
largest weight in the objective. A merged model is `base + s * (fine-tune -
base)`, and `train.merge --scale` can produce any `s` in between, so this job
walks that line and scores each point on all three proxies. No training: the
adapter is already trained, and only how much of it reaches the weights varies.

Kaggle runs this file as a script. Generation and scoring are the evaluate
job's, called as a subprocess, so these numbers sit on the same scale as the
ones already measured for the base model and run 2.

    python kaggle_jobs/scalesweep/scalesweep.py --dry-run --work DIR --tmp DIR
"""

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B"
TINY_MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
INPUT = Path("/kaggle/input")
BUDGET_SECONDS = 150 * 60
# The fine-tune as trained comes first, so its numbers can be checked against
# the ones already measured before any time goes on the rest; the base model
# last, as the one arm whose answer is already known.
SCALES = (1.0, 0.5, 0.75, 0.0)
# `unseen` is what this job exists to measure and is the smallest file, so it
# is scored first for every scale: a run that is cut short still has the curve.
PROXY_ORDER = ("unseen", "seen", "harder")
MERGE_SECONDS = 20 * 60


def write_json(path: Path, content: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    os.replace(temporary, path)


def find_source(tmp: Path) -> Path:
    """The code, out of the tarball the private dataset carries."""
    source = tmp / "src"
    shutil.rmtree(source, ignore_errors=True)
    tarballs = sorted(path for path in INPUT.rglob("source.tar*") if path.is_file())
    if tarballs:
        with tarfile.open(tarballs[0]) as tar:
            tar.extractall(source, filter="data")
        return source
    for found in sorted(INPUT.rglob("evalkit/score.py")):
        shutil.copytree(found.parent.parent, source)
        return source
    raise FileNotFoundError(f"the source dataset is not under {INPUT}")


def find_adapter() -> Path | None:
    """The trained LoRA adapter from the mounted training kernel's output."""
    for found in sorted(INPUT.rglob("adapter/adapter_config.json")):
        return found.parent
    return None


def load_evaluate(source: Path):
    """The evaluate job's helpers, so the two jobs cannot drift apart."""
    path = source / "kaggle_jobs" / "evaluate" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("job_evaluate", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--work", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--tmp", type=Path, default=Path("/tmp/scalesweep"))
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--scales", type=float, nargs="*", default=list(SCALES))
    args, _ = parser.parse_known_args(argv)

    work, tmp = args.work.resolve(), args.tmp.resolve()
    tmp.mkdir(parents=True, exist_ok=True)
    results: dict = {"scales": list(args.scales), "arms": {}, "stages": {}}
    write_json(work / "results.json", results)

    root = Path(__file__).resolve().parents[2]
    source = root if args.dry_run else find_source(tmp)
    evaluate = load_evaluate(source)
    proxies = {name: path for name, path in evaluate.find_proxies(source).items()}
    adapter = find_adapter()
    results["proxies"] = {name: str(path) for name, path in proxies.items()}
    results["adapter"] = str(adapter) if adapter else None
    write_json(work / "results.json", results)
    if adapter is None and [s for s in args.scales if s]:
        raise FileNotFoundError("no LoRA adapter is mounted; nothing to scale")

    python = sys.executable if args.dry_run else evaluate.build_environment(tmp, source)
    model = TINY_MODEL if args.dry_run else MODEL

    env = {k: v for k, v in os.environ.items() if k not in ("MPLBACKEND", "PYTHONHOME")}
    env.update(PYTHONPATH=str(source), PYTHONUNBUFFERED="1", HF_HOME=str(tmp / "hf"),
               VLLM_NO_USAGE_STATS="1", CUDA_VISIBLE_DEVICES="0")
    deadline = time.monotonic() + BUDGET_SECONDS

    for scale in args.scales:
        merged = tmp / f"merged-{scale}"
        if scale == 0.0:
            weights = model  # the base model is the s = 0 end of the line
        else:
            if time.monotonic() > deadline:
                results["stages"][f"merge-{scale}"] = "skipped: out of time"
                write_json(work / "results.json", results)
                continue
            shutil.rmtree(merged, ignore_errors=True)
            command = [python, "-m", "train.merge", "--adapter", str(adapter),
                       "--model", model, "--out", str(merged),
                       "--scale", str(scale), "--tmp", str(tmp)]
            print(f"== merge at scale {scale}", flush=True)
            started = time.monotonic()
            done = subprocess.run(command, env=env, cwd=source, timeout=MERGE_SECONDS)
            results["stages"][f"merge-{scale}"] = {
                "returncode": done.returncode,
                "seconds": round(time.monotonic() - started, 1),
            }
            write_json(work / "results.json", results)
            if done.returncode != 0:
                continue
            weights = str(merged)

        for proxy in PROXY_ORDER:
            if proxy not in proxies:
                continue
            name = f"scale{scale}_{proxy}"
            if time.monotonic() > deadline:
                results["arms"][name] = {"status": "skipped", "error": "out of time"}
                write_json(work / "results.json", results)
                continue
            out = tmp / f"{name}.json"
            params = {"weights": weights, "rows": str(proxies[proxy]),
                      "samples": args.samples}
            command = [python, str(source / "kaggle_jobs/evaluate/evaluate.py"),
                       "--stage", "--params", json.dumps(params), "--out", str(out)]
            print(f"== {name}", flush=True)
            done = subprocess.run(command, env=env, cwd=source)
            if done.returncode == 0 and out.exists():
                results["arms"][name] = json.loads(out.read_text())
            else:
                results["arms"][name] = {"status": "failed", "returncode": done.returncode}
            write_json(work / "results.json", results)

        # 3 GB a scale: keep only the one being scored.
        shutil.rmtree(merged, ignore_errors=True)

        sys.path.insert(0, str(source))
        from evalkit.score import objective

        parts = {
            proxy: results["arms"].get(f"scale{scale}_{proxy}", {}).get("family_accuracy")
            for proxy in PROXY_ORDER
        }
        if all(parts.get(p) is not None for p in ("seen", "harder", "unseen")):
            results.setdefault("objective", {})[str(scale)] = {
                **parts,
                "objective": objective(parts["seen"], parts["harder"], parts["unseen"]),
            }
        write_json(work / "results.json", results)


if __name__ == "__main__":
    main()
