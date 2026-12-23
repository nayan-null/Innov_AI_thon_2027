"""Score the trained weights, and the untrained base model, on the local proxies.

Kaggle runs this file as a script. It mounts the training kernel's output for
the merged weights, generates with the same prompt format and sampling that
`solve.py` uses, and scores with the same `evalkit` code, so the numbers mean
what a submission would mean.

    python kaggle_jobs/evaluate/evaluate.py --dry-run --work DIR --tmp DIR

Both models are scored on every proxy, which is the ablation the report needs:
what the fine-tune bought, per family and overall.
"""

import argparse
import gzip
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
EXTRA_PACKAGES = ["accelerate", "datasets"]
PROXIES = ("seen", "harder", "unseen")
# One sample is the honest floor; the submission votes, so the gain from voting
# is measured too, on the split that stands in for the given data.
VOTE_SPLIT = "seen"


def write_json(path: Path, content: dict) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    os.replace(temporary, path)


def read_rows(path: Path) -> list[dict]:
    opener = gzip.open if path.read_bytes()[:2] == b"\x1f\x8b" else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def find_source(tmp: Path) -> Path:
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


def find_weights() -> Path | None:
    """The merged weights from the training kernel's output, if they are mounted."""
    for found in sorted(INPUT.rglob("merged/config.json")):
        return found.parent
    return None


def find_proxies(source: Path) -> dict[str, Path]:
    """The proxy files, wherever they were mounted or packed."""
    out = {}
    for name in PROXIES:
        for folder in (INPUT, source):
            found = sorted(
                path for stem in (f"{name}.jsonl.gz", f"{name}.jsonl")
                for path in folder.rglob(stem) if path.is_file()
            )
            if found:
                out[name] = found[0]
                break
    return out


def build_environment(tmp: Path, source: Path) -> str:
    """The pinned environment, vLLM included; this stage needs it."""
    env = {k: v for k, v in os.environ.items() if k not in ("MPLBACKEND", "PYTHONHOME")}
    env.update(PYTHONPATH=str(source), PYTHONUNBUFFERED="1", HF_HOME=str(tmp / "hf"),
               UV_CACHE_DIR=str(tmp / "uv-cache"), VLLM_NO_USAGE_STATS="1")
    subprocess.run([sys.executable, "-m", "pip", "install", "uv"], check=True, env=env)
    uv = [sys.executable, "-m", "uv"]
    folder = tmp / "env"
    python = str(folder / "bin" / "python")
    subprocess.run([*uv, "venv", "--python", "3.14", folder], check=True, env=env)
    subprocess.run(
        [*uv, "pip", "install", "--python", python, "-r",
         str(source / "requirements.txt"), *EXTRA_PACKAGES],
        check=True, env=env, cwd=source,
    )
    return python


def score(rows: list[dict], outputs: list[list[str]]) -> dict:
    """Family accuracy and the per-family breakdown, scored as the organisers would."""
    from collections import defaultdict

    from evalkit.score import family_accuracy, is_correct
    from voting import pick

    marks = []
    for row, samples in zip(rows, outputs):
        chosen = samples[pick(samples)] if samples else ""
        marks.append((row["family"], is_correct(chosen, row["answer"])))
    by_family = defaultdict(list)
    for family, correct in marks:
        by_family[family].append(correct)
    return {
        "family_accuracy": family_accuracy(marks),
        "overall": sum(c for _, c in marks) / len(marks) if marks else 0.0,
        "per_family": {
            name: sum(hits) / len(hits) for name, hits in sorted(by_family.items())
        },
        "items": len(marks),
    }


def run_stage(params: dict, out: Path) -> None:
    """Generate for one model over one proxy, in the pinned environment."""
    from vllm import LLM, SamplingParams

    import solve
    from prompting import CHAT_KWARGS, build_messages

    rows = read_rows(Path(params["rows"]))
    started = time.monotonic()
    llm = LLM(model=params["weights"], **solve.ENGINE_ARGS)
    tokenizer = llm.get_tokenizer()
    prompts = [
        {"prompt_token_ids": tokenizer.apply_chat_template(
            build_messages(row["prompt"]), add_generation_prompt=True,
            return_dict=False, **CHAT_KWARGS)}
        for row in rows
    ]
    outputs = [[] for _ in rows]
    for sample in range(params["samples"]):
        sampling = SamplingParams(
            temperature=solve.TEMPERATURE, top_p=solve.TOP_P,
            max_tokens=solve.MAX_NEW_TOKENS, seed=sample,
        )
        for index, result in enumerate(llm.generate(prompts, sampling, use_tqdm=False)):
            outputs[index].append(result.outputs[0].text)
    write_json(out, {
        "seconds": round(time.monotonic() - started, 1),
        "samples": params["samples"],
        "weights": params["weights"],
        **score(rows, outputs),
        # Kept so error analysis can read what the model actually wrote.
        "outputs": [samples[0] for samples in outputs[:200]],
        "gold": [row["answer"] for row in rows[:200]],
        "families": [row["family"] for row in rows[:200]],
    })


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--work", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--tmp", type=Path, default=Path("/tmp/evaluate"))
    parser.add_argument("--samples", type=int, default=1)
    parser.add_argument("--votes", type=int, default=4, help="samples for the voting arm")
    parser.add_argument("--stage", action="store_true", help="used by the job itself")
    parser.add_argument("--params", type=json.loads, default={})
    parser.add_argument("--out", type=Path)
    args, _ = parser.parse_known_args(argv)

    if args.stage:
        run_stage(args.params, args.out)
        return

    work, tmp = args.work.resolve(), args.tmp.resolve()
    tmp.mkdir(parents=True, exist_ok=True)
    results = {"arms": {}}
    write_json(work / "results.json", results)

    source = Path(__file__).resolve().parents[2] if args.dry_run else find_source(tmp)
    proxies = find_proxies(source)
    results["proxies"] = {name: str(path) for name, path in proxies.items()}
    weights = find_weights()
    results["merged_weights"] = str(weights) if weights else None
    write_json(work / "results.json", results)

    python = sys.executable if args.dry_run else build_environment(tmp, source)
    base = TINY_MODEL if args.dry_run else MODEL
    models = {"base": base}
    if weights:
        models["trained"] = str(weights)

    env = {k: v for k, v in os.environ.items() if k not in ("MPLBACKEND", "PYTHONHOME")}
    env.update(PYTHONPATH=str(source), PYTHONUNBUFFERED="1", HF_HOME=str(tmp / "hf"),
               VLLM_NO_USAGE_STATS="1", CUDA_VISIBLE_DEVICES="0")
    deadline = time.monotonic() + BUDGET_SECONDS

    arms = [(f"{model}_{proxy}", model, proxy, args.samples)
            for model in models for proxy in proxies]
    if "trained" in models and VOTE_SPLIT in proxies:
        arms.append((f"trained_{VOTE_SPLIT}_vote{args.votes}", "trained", VOTE_SPLIT, args.votes))

    for name, model, proxy, samples in arms:
        if time.monotonic() > deadline:
            results["arms"][name] = {"status": "skipped", "error": "out of time"}
            write_json(work / "results.json", results)
            continue
        out = tmp / f"{name}.json"
        params = {"weights": models[model], "rows": str(proxies[proxy]), "samples": samples}
        command = [python, str(source / "kaggle_jobs/evaluate/evaluate.py"),
                   "--stage", "--params", json.dumps(params), "--out", str(out)]
        print(f"== {name}", flush=True)
        done = subprocess.run(command, env=env, cwd=source)
        if done.returncode == 0 and out.exists():
            results["arms"][name] = json.loads(out.read_text())
        else:
            results["arms"][name] = {"status": "failed", "returncode": done.returncode}
        write_json(work / "results.json", results)

    # The competition's objective, as far as the proxies can stand in for it.
    sys.path.insert(0, str(source))
    from evalkit.score import objective

    for model in models:
        parts = {
            proxy: results["arms"].get(f"{model}_{proxy}", {}).get("family_accuracy")
            for proxy in PROXIES
        }
        if parts.get("seen") is not None and parts.get("harder") is not None:
            results.setdefault("objective", {})[model] = {
                "seen": parts["seen"],
                "harder": parts["harder"],
                "unseen": parts.get("unseen"),
                # Without a held-out family there is no unseen term to raise to
                # 0.4; this is the two measured terms only, and is not the
                # competition's score.
                "seen_harder_only": objective(parts["seen"], parts["harder"], 1.0),
            }
    write_json(work / "results.json", results)


if __name__ == "__main__":
    main()
