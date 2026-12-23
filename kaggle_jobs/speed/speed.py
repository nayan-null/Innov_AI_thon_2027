"""Speed test on Kaggle's two T4s: LoRA training, vLLM and the transformers fallback.

Kaggle runs this file as a script. It finds the source dataset, builds a pinned
environment and runs each stage in its own process with a timeout, rewriting
results.json after every one. The same file is the code of each stage.

    python kaggle_jobs/speed/speed.py --dry-run --work DIR --tmp DIR
"""

import argparse
import gzip
import hashlib
import json
import os
import random
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path

MODEL = "Qwen/Qwen3-1.7B"
TINY_MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"  # for the dry run
INPUT = Path("/kaggle/input")
BUDGET_SECONDS = 110 * 60  # for the whole job; push with `-t 7200` as a backstop
# Kept free of training, so that a slow run cannot starve what comes after it.
VLLM_RESERVE_SECONDS = 20 * 60
MERGE_RESERVE_SECONDS = 5 * 60
# torch.distributed.run's workers are in sessions of their own, so only the launcher
# can stop them, and it gives them 30 s before it kills them.
KILL_GRACE_SECONDS = 45
RELEASE_SECONDS = 60  # the longest wait for GPU memory to be freed before a stage
FREE_MIB = 500  # a card using no more than this counts as free
POLL_SECONDS = 2
EFFECTIVE_BATCH = 32  # as in train.sft
ROW_TOKENS = 600
LONG_ROW_TOKENS = 2048
PROMPTS = 256
FALLBACK_PROMPTS = 32
MAX_TOKENS = (400, 1024)
EXTRA_PACKAGES = ["trl==1.20.0", "accelerate", "datasets"]
LIBRARIES = ["torch", "transformers", "peft", "trl", "accelerate", "datasets"]
NOTES = [
    "SFT tokens/s = steps x 32 x tokens per row / the trainer's train_runtime, "
    "so model loading is excluded.",
    "peak_memory_mib is nvidia-smi memory.used per card, sampled every 2 s; "
    "it includes memory the process has cached.",
    "vLLM throughput is measured with ignore_eos=True, so every output has exactly "
    "max_tokens tokens. Real outputs stop earlier.",
    "partial_tokens_per_s is from a training run that did not finish. It includes the "
    "first steps' warm-up, so do not mix it with tokens_per_s.",
]


# The job itself. Only the standard library: it runs under Kaggle's own Python.


def write_json(path: Path, content: dict) -> None:
    """Through a temporary file, so the file on disk is never half-written."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(content, indent=2) + "\n")
    os.replace(temporary, path)


def tail(path: Path, characters: int = 3000) -> str:
    return path.read_text(errors="replace")[-characters:]


def nvidia_smi() -> str | None:
    """The driver's own report; None without the tool."""
    try:
        done = subprocess.run(["nvidia-smi"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout + done.stderr


def gpu_memory() -> dict[str, int] | None:
    """MiB in use on each card; None if it cannot be asked."""
    query = ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"]
    try:
        lines = subprocess.run(
            query, capture_output=True, text=True, timeout=10, check=True
        ).stdout.splitlines()
        return {index: int(used) for index, used in (line.split(",") for line in lines)}
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def wait_for_free_gpus() -> dict[str, int] | None:
    """Wait a while for the last stage's memory to be released; the last reading."""
    deadline = time.monotonic() + RELEASE_SECONDS
    while True:
        used = gpu_memory()
        if not used or max(used.values()) <= FREE_MIB or time.monotonic() >= deadline:
            return used
        time.sleep(POLL_SECONDS)


class MemoryWatch:
    """The highest memory use of each GPU while the block runs; None without GPUs."""

    def __enter__(self):
        self.peak = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()

    def _poll(self):
        while not self._stop.is_set():
            for index, used in (gpu_memory() or {}).items():
                self.peak = self.peak or {}
                self.peak[index] = max(self.peak.get(index, 0), used)
            self._stop.wait(POLL_SECONDS)


def signal_group(process: subprocess.Popen, number: int) -> None:
    try:
        os.killpg(process.pid, number)
    except OSError:
        pass  # nothing left in the group


class Job:
    """The stages run so far, saved in results.json after each change."""

    def __init__(self, work: Path, budget: float = BUDGET_SECONDS):
        self.work = work
        self.deadline = time.monotonic() + budget
        (work / "logs").mkdir(parents=True, exist_ok=True)
        self.results = {"notes": NOTES, "stages": {}}
        self.save()

    def save(self) -> None:
        write_json(self.work / "results.json", self.results)

    def skip(self, name: str, why: str) -> None:
        self.results["stages"][name] = {"status": "skipped", "error": why}
        print(f"== {name}: skipped, {why}", flush=True)
        self.save()

    def stage(self, name: str, *commands: list, timeout: float, result: Path | None = None,
              env: dict | None = None, cwd: Path | None = None, reserve: float = 0,
              gpu: bool = False) -> bool:
        """Run the commands in turn under one timeout. True if all of them succeeded.

        `result` is a JSON file that the stage writes; whatever is in it is
        recorded, even if the stage then fails. `reserve` seconds of the budget are
        left for later stages. A `gpu` stage first waits for the cards to be free.
        """
        start_memory = wait_for_free_gpus() if gpu else None
        remaining = self.deadline - time.monotonic() - reserve
        if remaining < 60:
            self.skip(name, "the time left is reserved for later stages" if reserve
                      else "the time budget is used up")
            return False
        shortened = remaining < timeout
        timeout = min(timeout, remaining)
        log = self.work / "logs" / f"{name}.log"
        record = self.results["stages"][name] = {
            "status": "running", "timeout_seconds": round(timeout), "shortened_by_budget": shortened,
        }
        if start_memory:
            record["start_memory_mib"] = start_memory
        self.save()
        print(f"== {name}: up to {timeout:.0f} s", flush=True)
        if result:
            result.unlink(missing_ok=True)
        started = time.monotonic()
        status = "ok"
        with open(log, "w") as out, MemoryWatch() as memory:
            for command in commands:
                status = self._run(command, started + timeout - time.monotonic(), out, env, cwd)
                if status != "ok":
                    break
        record.update(status=status, seconds=round(time.monotonic() - started, 1))
        if memory.peak:
            record["peak_memory_mib"] = memory.peak
        if result and result.exists():
            record.update(json.loads(result.read_text()))
        if status != "ok":
            record["error"] = tail(log)
        print(json.dumps(record, indent=2), flush=True)
        self.save()
        return status == "ok"

    def _run(self, command, timeout, log, env, cwd) -> str:
        try:
            # A new process group, so that workers can be stopped with their parent.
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
            signal_group(process, signal.SIGTERM)
            try:
                process.wait(timeout=KILL_GRACE_SECONDS)
            except subprocess.TimeoutExpired:
                pass
            return "timeout"
        finally:
            signal_group(process, signal.SIGKILL)  # leftovers would hold GPU memory
            process.wait()


def tree_sha256(folder: Path) -> str:
    """One hash over the names and contents of the files in `folder`."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        content = hashlib.sha256(path.read_bytes()).hexdigest()
        digest.update(f"{path.relative_to(folder).as_posix()}\0{content}\n".encode())
    return digest.hexdigest()


def find_source(tmp: Path) -> tuple[Path, dict]:
    """Unpack the source dataset, and say which code it is.

    Kaggle may already have unpacked the tarball; then the files are hashed instead.
    """
    source = tmp / "src"
    shutil.rmtree(source, ignore_errors=True)
    # A folder can carry the tarball's name.
    tarballs = sorted(path for path in INPUT.rglob("source.tar*") if path.is_file())
    if tarballs:
        with tarfile.open(tarballs[0]) as tar:
            tar.extractall(source, filter="data")
        tarball_sha256 = hashlib.sha256(tarballs[0].read_bytes()).hexdigest()
        return source, {"source_tarball_sha256": tarball_sha256}
    for trainer in sorted(INPUT.rglob("train/sft.py")):
        shutil.copytree(trainer.parent.parent, source)
        return source, {"source_files_sha256": tree_sha256(source)}
    raise FileNotFoundError(f"the source dataset is not under {INPUT}")


@dataclass
class Workspace:
    job: Job
    source: Path
    tmp: Path
    dry_run: bool
    python: str = sys.executable  # the pinned environment's, once it is built
    python_version: str | None = None
    vllm: bool = False  # whether the environment has it

    def env(self, **extra) -> dict:
        env = {k: v for k, v in os.environ.items() if k not in ("MPLBACKEND", "PYTHONHOME")}
        env.update(PYTHONPATH=str(self.source), PYTHONUNBUFFERED="1", VLLM_NO_USAGE_STATS="1")
        if not self.dry_run:
            env["HF_HOME"] = str(self.tmp / "hf")  # keep downloads out of the job's output
        env.update(extra)
        return env

    def run(self, name: str, command: list, timeout: float, result: Path | None = None,
            reserve: float = 0, gpu: bool = False, **env) -> bool:
        return self.job.stage(
            name, command, timeout=timeout, result=result, env=self.env(**env), cwd=self.source,
            reserve=reserve, gpu=gpu,
        )

    def own_stage(self, name: str, function: str, params: dict, timeout: float,
                  gpu: bool = False, **env) -> dict | None:
        """Run a function of this file in the environment's Python; its record if it succeeded."""
        out = self.tmp / f"{name}.json"
        command = [
            self.python, self.source / "kaggle_jobs/speed/speed.py", "--stage", function,
            "--params", json.dumps(params), "--out", out,
        ]
        ok = self.run(name, command, timeout, result=out, gpu=gpu, **env)
        return self.job.results["stages"][name] if ok else None


def build_environment(space: Workspace) -> bool:
    """Python 3.14 if the pins install and import there, otherwise 3.13.

    As a last resort 3.13 without vLLM, so that training is still measured.
    """
    if space.dry_run:
        record = space.own_stage("check_env", "check_env", {"vllm": False}, 300)
        space.python_version = record and record["python"]
        return record is not None

    requirements = (space.source / "requirements.txt").read_text().splitlines()
    env = space.env(
        UV_CACHE_DIR=str(space.tmp / "uv-cache"), UV_PYTHON_INSTALL_DIR=str(space.tmp / "python")
    )
    install_uv = [sys.executable, "-m", "pip", "install", "uv"]
    if not space.job.stage("install_uv", install_uv, timeout=300, env=env):
        return False
    uv = [sys.executable, "-m", "uv"]
    for version, with_vllm in (("3.14", True), ("3.13", True), ("3.13", False)):
        name = f"env_py{version}" + ("" if with_vllm else "_no_vllm")
        folder = space.tmp / name
        pins = space.tmp / f"{name}.txt"
        pins.write_text("".join(
            f"{line}\n" for line in requirements if with_vllm or not line.startswith("vllm")
        ))
        python = str(folder / "bin" / "python")
        out = space.tmp / f"{name}.json"
        installed = space.job.stage(
            name,
            [*uv, "venv", "--python", version, folder],
            [*uv, "pip", "install", "--python", python, "-r", pins, *EXTRA_PACKAGES],
            [python, space.source / "kaggle_jobs/speed/speed.py", "--stage", "check_env",
             "--params", json.dumps({"vllm": with_vllm}), "--out", out],
            timeout=900, result=out, env=env, cwd=space.source,
        )
        if installed:
            space.python, space.vllm = python, with_vllm
            space.python_version = space.job.results["stages"].get(name, {}).get("python")
            space.job.results["environment"] = name
            # The exact versions installed, in logs/freeze.log.
            space.job.stage("freeze", [*uv, "pip", "freeze", "--python", python], timeout=60, env=env)
            return True
        shutil.rmtree(folder, ignore_errors=True)
    return False


def train(space: Workspace, name: str, rows: str, steps: int, row_tokens: int, model: dict,
          timeout: float, batch_size: int = 8, reserve: float = 0) -> tuple[Path, dict] | None:
    """Train on two cards; from batch size 8, again at 4 if out of memory.

    Returns the checkpoint and the stage's record, or None if neither attempt worked.
    """
    # The dry run goes without the launcher: its gloo group never connects on the
    # development Mac, not even for one process.
    launcher = [] if space.dry_run else [
        "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", "2",
    ]
    attempts = [(name, batch_size)]
    if batch_size > 4:
        attempts.append((f"{name}_batch4", 4))
    for attempt, batch_size in attempts:
        out = space.tmp / attempt
        command = [
            space.python, *launcher, "-m", "train.sft", "--data", rows, "--model", model["name"],
            "--out", out, "--max-steps", steps, "--batch-size", batch_size,
        ]
        if model["revision"]:
            command += ["--revision", model["revision"]]
        ok = space.run(attempt, command, timeout, reserve=reserve, gpu=True)
        record = space.job.results["stages"][attempt]
        record["batch_size"] = batch_size
        logs = out / "logs"
        if logs.is_dir():
            shutil.copytree(logs, space.job.work / "logs" / attempt, dirs_exist_ok=True)
        if ok:
            config = json.loads((logs / "config.json").read_text())
            record["steps"] = config["steps"]
            record["train_seconds"] = config["train_seconds"]
            record["tokens_per_s"] = (
                config["steps"] * EFFECTIVE_BATCH * row_tokens / config["train_seconds"]
            )
        elif (out / "progress.json").exists():
            progress = json.loads((out / "progress.json").read_text())
            record["partial_steps"] = progress["steps"]
            record["partial_train_seconds"] = progress["train_seconds"]
            record["partial_tokens_per_s"] = (
                progress["steps"] * EFFECTIVE_BATCH * row_tokens / progress["train_seconds"]
            )
        space.job.save()
        if ok:
            return out / f"checkpoint-{record['steps']}", record
        log = space.job.work / "logs" / f"{attempt}.log"
        if not log.exists() or "out of memory" not in log.read_text(errors="replace").lower():
            break
    return None


def run_job(space: Workspace) -> None:
    job, tmp = space.job, space.tmp
    # With Kaggle's own tools, so the driver is known even if every install fails.
    job.results["nvidia_smi"] = nvidia_smi()
    job.save()
    if not build_environment(space):
        return
    facts = space.own_stage("facts", "facts", {}, 300)
    gpus = len(facts["gpus"]) if facts else 0
    if not space.dry_run and gpus == 0:
        job.skip("gpu_stages", "PyTorch cannot use a GPU; see the facts stage and nvidia_smi")
        return

    name = TINY_MODEL if space.dry_run else MODEL
    download = space.own_stage("download", "download", {"model": name}, 900)
    if not download:
        return
    model = {"name": name, "revision": download["revision"]}

    steps, long_steps = (2, 1) if space.dry_run else (60, 5)
    rows = space.own_stage("rows", "rows", {
        "model": download["path"],
        "files": [
            [str(tmp / "rows_600.jsonl.gz"), steps * EFFECTIVE_BATCH, ROW_TOKENS],
            [str(tmp / "rows_2048.jsonl.gz"), long_steps * EFFECTIVE_BATCH, LONG_ROW_TOKENS],
        ],
    }, 600)

    vllm_reserve = VLLM_RESERVE_SECONDS if space.vllm else 0
    train_reserve = vllm_reserve + MERGE_RESERVE_SECONDS
    adapter = None
    if not rows or (gpus < 2 and not space.dry_run):
        job.skip("sft_600", "needs the rows and two GPUs")
        job.skip("sft_2048", "needs the rows and two GPUs")
    else:
        short = train(space, "sft_600", tmp / "rows_600.jsonl.gz", steps, ROW_TOKENS, model, 2700,
                      reserve=train_reserve)
        if short:
            sys.path.insert(0, str(space.source))
            from kaggle_jobs.pack import main_run_rows

            job.results["main_run_rows"] = main_run_rows(short[1]["tokens_per_s"])
            job.save()
        # No point in trying a batch size that has just run out of memory on shorter rows.
        batch_size = 4 if "sft_600_batch4" in job.results["stages"] else 8
        long = train(
            space, "sft_2048", tmp / "rows_2048.jsonl.gz", long_steps, LONG_ROW_TOKENS, model, 900,
            batch_size=batch_size, reserve=train_reserve,
        )
        if short or long:
            adapter = (short or long)[0]

    weights = download["path"]
    if adapter:
        merged = tmp / "merged"
        command = [
            space.python, "-m", "train.merge", "--adapter", adapter, "--model", model["name"],
            "--revision", model["revision"], "--out", merged,
        ]
        if space.run("merge", command, 900, reserve=vllm_reserve):
            weights = str(merged)
    else:
        job.skip("merge", "no checkpoint was trained")

    one_card = {"CUDA_VISIBLE_DEVICES": "0"}
    used = {"weights_used": "merged" if weights != download["path"] else "base"}
    space.own_stage("vllm_speed", "vllm_speed", {"weights": weights, "prompts": PROMPTS}, 1500,
                    gpu=True, **one_card)
    job.results["stages"]["vllm_speed"].update(used, python=space.python_version)
    if adapter:
        params = {"model": download["path"], "adapter": str(adapter)}
        space.own_stage("vllm_lora", "vllm_lora", params, 900, gpu=True, **one_card)
    else:
        job.skip("vllm_lora", "no checkpoint was trained")
    job.results["stages"]["vllm_lora"]["python"] = space.python_version
    params = {"weights": weights, "prompts": FALLBACK_PROMPTS}
    space.own_stage("transformers", "transformers", params, 900, gpu=True, **one_card)
    job.results["stages"]["transformers"].update(used)
    job.save()


# The stages. Each runs in the environment's Python and writes what it finds to `out`.


def check_env(params: dict, out: Path) -> None:
    from importlib.metadata import version
    import platform

    for name in LIBRARIES:
        __import__(name)
    libraries = LIBRARIES + (["vllm"] if params["vllm"] else [])
    if params["vllm"]:
        import vllm  # noqa: F401
    write_json(out, {
        "python": platform.python_version(),
        "libraries": {name: version(name) for name in libraries},
    })


def facts(params: dict, out: Path) -> None:
    import torch

    found = {
        "nvidia_smi": nvidia_smi(), "torch": torch.__version__, "torch_cuda": torch.version.cuda,
    }
    # Saved first: with too old a driver the cards are counted but cannot be opened.
    write_json(out, found)
    found["cuda_available"] = torch.cuda.is_available()
    gpus = [torch.cuda.get_device_properties(i) for i in range(torch.cuda.device_count())]
    found["gpus"] = [{"name": g.name, "memory_mib": g.total_memory // 2**20} for g in gpus]
    write_json(out, found)


def download(params: dict, out: Path) -> None:
    from huggingface_hub import snapshot_download

    path = Path(snapshot_download(params["model"]))
    write_json(out, {"path": str(path), "revision": path.name})


def puzzle_prompt(rng: random.Random, numbers: list[int]) -> str:
    return (
        f"Start with {rng.randint(100, 999)}. Add each of these numbers in turn: "
        f"{', '.join(map(str, numbers))}. What is the final total?"
    )


def synthetic_row(tokenizer, n_tokens: int, rng: random.Random) -> dict:
    """A training row of running sums that tokenises to exactly `n_tokens`."""
    from train.sft import tokenize_row

    numbers = [rng.randint(10, 99) for _ in range(8)]
    prompt = puzzle_prompt(rng, numbers)
    total = int(prompt.split()[2].rstrip("."))
    steps = []

    def row(filler: int) -> dict:
        trace = "".join(steps) + " ok" * filler + f"\nANSWER: {total}"
        return {"family": "arithmetic", "level": 1, "prompt": prompt, "trace": trace,
                "answer": str(total)}

    def length(filler: int) -> int:
        return len(tokenize_row(tokenizer, row(filler))["input_ids"])

    used = length(0)
    while True:
        number = rng.randint(10, 99)
        line = f"Add {number}: {total} + {number} = {total + number}.\n"
        # The margin covers a total that grows by a digit on the last line.
        used += len(tokenizer(line, add_special_tokens=False).input_ids)
        if used > n_tokens - 4:
            break
        steps.append(line)
        total += number
    filler = 0
    for _ in range(20):
        short = n_tokens - length(filler)
        if short == 0:
            return row(filler)
        filler += short
        if filler < 0:
            steps.pop()
            total = int(steps[-1].rsplit("= ", 1)[1].rstrip(".\n"))
            filler = 0
    raise ValueError(f"could not build a row of exactly {n_tokens} tokens")


def rows(params: dict, out: Path) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(params["model"])
    for index, (path, count, n_tokens) in enumerate(params["files"]):
        rng = random.Random(index)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            for _ in range(count):
                f.write(json.dumps(synthetic_row(tokenizer, n_tokens, rng)) + "\n")
    write_json(out, {"files": [{"rows": count, "tokens_per_row": n}
                               for _, count, n in params["files"]]})


def puzzle_prompts(count: int) -> list[str]:
    rng = random.Random(1234)  # not the seeds of the training rows
    return [puzzle_prompt(rng, [rng.randint(10, 99) for _ in range(8)]) for _ in range(count)]


def encode(tokenizer, prompts: list[str]) -> list[dict]:
    """vLLM's input for the prompts, formatted as solve.py formats them."""
    from prompting import CHAT_KWARGS, build_messages

    return [
        {"prompt_token_ids": tokenizer.apply_chat_template(
            build_messages(p), add_generation_prompt=True, return_dict=False, **CHAT_KWARGS
        )}
        for p in prompts
    ]


def vllm_speed(params: dict, out: Path) -> None:
    started = time.monotonic()
    from vllm import LLM, SamplingParams

    import solve

    llm = LLM(model=params["weights"], **solve.ENGINE_ARGS)
    result = {
        "startup_seconds": time.monotonic() - started,  # import and engine start
        "engine_args": solve.ENGINE_ARGS,
        "prompts": params["prompts"],
        "ignore_eos": True,
        "throughput": [],
    }
    write_json(out, result)
    prompts = encode(llm.get_tokenizer(), puzzle_prompts(params["prompts"]))
    # The first call compiles kernels; keep that out of the measurement.
    llm.generate(prompts[:4], SamplingParams(max_tokens=8, ignore_eos=True), use_tqdm=False)
    for max_tokens in MAX_TOKENS:
        sampling = SamplingParams(
            temperature=solve.TEMPERATURE, top_p=solve.TOP_P, max_tokens=max_tokens, seed=0,
            ignore_eos=True,
        )
        started = time.monotonic()
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        seconds = time.monotonic() - started
        tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
        result["throughput"].append({
            "max_tokens": max_tokens, "seconds": seconds, "output_tokens": tokens,
            "output_tokens_per_s": tokens / seconds,
        })
        write_json(out, result)


def vllm_lora(params: dict, out: Path) -> None:
    """Load the trained adapter into vLLM and compare greedy outputs with and without it."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    import solve

    llm = LLM(model=params["model"], enable_lora=True, max_lora_rank=64, max_loras=1,
              **solve.ENGINE_ARGS)
    prompts = encode(llm.get_tokenizer(), puzzle_prompts(4))
    sampling = SamplingParams(temperature=0.0, max_tokens=64)
    adapter = LoRARequest("sft", 1, params["adapter"])
    texts = {}
    for key, request in (("base", None), ("adapter", adapter)):
        outputs = llm.generate(prompts, sampling, lora_request=request, use_tqdm=False)
        texts[key] = [o.outputs[0].text for o in outputs]
    write_json(out, {
        "adapter_loaded_and_generated": all(texts["adapter"]),
        "adapter_changes_output": texts["adapter"] != texts["base"],
        "samples": texts,
    })


def transformers(params: dict, out: Path) -> None:
    import solve

    started = time.monotonic()
    generate = solve.load_transformers(Path(params["weights"]))
    loaded = time.monotonic()
    samples = generate(puzzle_prompts(params["prompts"]), 0)
    seconds = time.monotonic() - loaded
    tokens = sum(s.n_tokens for s in samples)
    write_json(out, {
        "load_seconds": loaded - started,
        "prompts": len(samples),
        "generate_seconds": seconds,
        "output_tokens": tokens,
        "output_tokens_per_s": tokens / seconds,
        # A prompt that runs out of memory on its own comes back empty.
        "empty_outputs": sum(not s.n_tokens for s in samples),
    })


STAGES = {f.__name__: f for f in
          (check_env, facts, download, rows, vllm_speed, vllm_lora, transformers)}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true",
                        help="tiny model, this Python and this checkout")
    parser.add_argument("--work", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--tmp", type=Path, default=Path("/tmp/speed"))
    parser.add_argument("--stage", choices=STAGES, help="used by the job itself")
    parser.add_argument("--params", type=json.loads, default={})
    parser.add_argument("--out", type=Path)
    # Kaggle may pass arguments of its own.
    args, _ = parser.parse_known_args(argv)

    if args.stage:
        STAGES[args.stage](args.params, args.out)
        return
    job = Job(args.work.resolve())
    tmp = args.tmp.resolve()
    tmp.mkdir(parents=True, exist_ok=True)
    try:
        if args.dry_run:
            source = Path(__file__).resolve().parents[2]
        else:
            source, digest = find_source(tmp)
            job.results.update(digest)
            job.save()
        run_job(Workspace(job, source, tmp, args.dry_run))
    except Exception as error:
        job.results["error"] = repr(error)
        job.save()
        raise


if __name__ == "__main__":
    main()
