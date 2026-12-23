"""LoRA fine-tuning on puzzle traces.

    python -m train.sft --data F.jsonl.gz --model M --out DIR

Two GPUs need the launcher:

    python -m torch.distributed.run --standalone --nproc_per_node 2 -m train.sft ...
"""

import argparse
import gzip
import json
import os
import random
import time
from importlib.metadata import version
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback
from transformers.utils.hub import cached_file
from trl import SFTConfig, SFTTrainer

from prompting import CHAT_KWARGS, build_messages
from train.runlog import sha256_file, write_logs

MAX_ROW_TOKENS = 2048
EFFECTIVE_BATCH = 32  # batch size x accumulation x processes
LORA_RANK = 64
SAVE_STEPS = 200  # the last step is always saved too
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
LIBRARIES = ["torch", "transformers", "peft", "trl", "accelerate", "datasets"]


GZIP_MAGIC = b"\x1f\x8b"


def read_rows(path: Path) -> list[dict]:
    """Rows from a .jsonl.gz or a plain .jsonl.

    Decided by the file's first two bytes, not its name: Kaggle unpacks a
    gzipped file in a dataset and serves it under the bare name.
    """
    opener = gzip.open if path.read_bytes()[:2] == GZIP_MAGIC else open
    with opener(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample_rows(rows: list, max_rows: int | None, seed: int) -> list:
    """A seeded sample, because the file may be ordered by family."""
    if max_rows is None:
        return rows
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    return rows[:max_rows]


def base_revision(model: str, revision: str | None = None) -> str | None:
    """The Hub commit that `model` resolves to; None for a local directory."""
    snapshot = Path(cached_file(model, "config.json", revision=revision)).parent
    return snapshot.name if snapshot.parent.name == "snapshots" else None


def tokenize_row(tokenizer, row: dict) -> dict:
    """The inference prompt followed by the trace; only the trace and end of turn have loss.

    TRL's own formats would also train a trailing newline or the empty think block.
    """
    ending = f"ANSWER: {row['answer']}"
    if not row["trace"].endswith(ending):
        raise ValueError(f"a {row['family']} row's trace does not end with {ending!r}")
    prompt = tokenizer.apply_chat_template(
        build_messages(row["prompt"]), add_generation_prompt=True, return_dict=False,
        **CHAT_KWARGS,
    )
    completion = tokenizer(row["trace"], add_special_tokens=False).input_ids
    completion.append(tokenizer.eos_token_id)
    return {"input_ids": prompt + completion, "labels": [-100] * len(prompt) + completion}


def tokenize_rows(tokenizer, rows: list[dict]) -> tuple[list[dict], int]:
    """The tokenised rows that fit, and how many were dropped. Nothing is truncated."""
    examples = [tokenize_row(tokenizer, row) for row in rows]
    kept = [e for e in examples if len(e["input_ids"]) <= MAX_ROW_TOKENS]
    return kept, len(examples) - len(kept)


def accumulation_steps(batch_size: int, num_processes: int) -> int:
    per_step = batch_size * num_processes
    if per_step <= 0 or EFFECTIVE_BATCH % per_step:
        raise ValueError(
            f"batch size {batch_size} on {num_processes} processes does not divide "
            f"the effective batch of {EFFECTIVE_BATCH}"
        )
    return EFFECTIVE_BATCH // per_step


def check_launcher() -> None:
    """Refuse several GPUs in one process, which would train in a way we never test."""
    if torch.cuda.device_count() > 1 and "WORLD_SIZE" not in os.environ:
        raise RuntimeError(
            "more than one GPU is visible: launch with `python -m torch.distributed.run "
            "--standalone --nproc_per_node 2 -m train.sft ...`, or set CUDA_VISIBLE_DEVICES"
        )


class LogCallback(TrainerCallback):
    """Calls `save` on rank 0 before the first step and after every checkpoint."""

    def __init__(self, save):
        self.save = save

    def on_train_begin(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.save()

    on_save = on_train_begin


class ProgressCallback(TrainerCallback):
    """Rewrites `path` on rank 0 after every step, with the steps done and the time they took.

    A run that is stopped before it ends still shows how fast it was going.
    """

    def __init__(self, path: Path):
        self.path = path

    def on_train_begin(self, args, state, control, **kwargs):
        self.started = time.monotonic()

    def on_step_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            progress = {"steps": state.global_step, "train_seconds": time.monotonic() - self.started}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.path.with_name(self.path.name + ".tmp")
            temporary.write_text(json.dumps(progress) + "\n")
            os.replace(temporary, self.path)


def make_trainer(model: str, examples: list[dict], out_dir: Path, tokenizer, lr: float = 1e-4,
                 seed: int = 0, batch_size: int = 8, max_steps: int | None = None,
                 revision: str | None = None) -> SFTTrainer:
    cuda = torch.cuda.is_available()
    args = SFTConfig(
        output_dir=str(out_dir),
        num_train_epochs=1,
        max_steps=-1 if max_steps is None else max_steps,
        per_device_train_batch_size=batch_size,
        gradient_accumulation_steps=accumulation_steps(
            batch_size, int(os.environ.get("WORLD_SIZE", 1))
        ),
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.03,  # below 1, a fraction of all steps
        gradient_checkpointing=True,
        save_strategy="steps",
        save_steps=SAVE_STEPS,
        logging_steps=1,
        report_to="none",
        seed=seed,
        data_seed=seed,
        max_length=None,  # the default of 1024 silently cuts off the answer
        # The frozen base is fp16 on CUDA; PEFT keeps the LoRA weights in fp32.
        model_init_kwargs={"dtype": "float16" if cuda else "float32", "revision": revision},
        ddp_find_unused_parameters=False,
        fp16=cuda,
        bf16=False,
        use_cpu=not cuda,  # never the Apple GPU
    )
    lora = LoraConfig(
        r=LORA_RANK, lora_alpha=LORA_RANK, lora_dropout=0.0,
        target_modules=LORA_TARGETS, task_type="CAUSAL_LM",
    )
    return SFTTrainer(
        model=model, args=args, train_dataset=Dataset.from_list(examples),
        processing_class=tokenizer, peft_config=lora,
    )


def main(argv: list[str] | None = None) -> None:
    started = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--max-rows", type=int)
    parser.add_argument("--max-steps", type=int, help="default: one full epoch")
    parser.add_argument("--batch-size", type=int, default=8, help="per device")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--revision", help="Hub revision of the base model")
    args = parser.parse_args(argv)
    check_launcher()

    rows = sample_rows(read_rows(args.data), args.max_rows, args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    examples, dropped = tokenize_rows(tokenizer, rows)
    # The trainer's sampler shuffles all families together, seeded.
    trainer = make_trainer(
        args.model, examples, args.out, tokenizer, lr=args.lr, seed=args.seed,
        batch_size=args.batch_size, max_steps=args.max_steps, revision=args.revision,
    )
    commit = base_revision(args.model, args.revision)
    data_sha256 = sha256_file(args.data)

    def save_logs(**extra) -> None:
        processes = trainer.args.world_size
        config = {
            "base_model": args.model,
            "base_model_revision": commit,
            "requested_revision": args.revision,
            "data": str(args.data),
            "data_sha256": data_sha256,
            "max_rows": args.max_rows,
            "rows": len(examples),
            "rows_dropped_over_length": dropped,
            "max_row_tokens": MAX_ROW_TOKENS,
            "seed": args.seed,
            "learning_rate": args.lr,
            "num_processes": processes,
            "effective_batch_size": EFFECTIVE_BATCH,
            "steps": trainer.state.global_step,
            "lora": trainer.model.peft_config["default"].to_dict(),
            "training_arguments": trainer.args.to_dict(),
            "libraries": {name: version(name) for name in LIBRARIES},
            **extra,
        }
        # target_modules is a set, whose order would differ from run to run.
        config["lora"]["target_modules"] = sorted(config["lora"]["target_modules"])
        gpu_hours = (time.monotonic() - started) * processes / 3600
        # No weight hashes yet: train.merge adds them, once the weights exist.
        write_logs(args.out / "logs", config, trainer.state.log_history, gpu_hours, {})

    # Written during training too, so that a run that dies still has its logs.
    trainer.add_callback(LogCallback(save_logs))
    trainer.add_callback(ProgressCallback(args.out / "progress.json"))
    result = trainer.train()
    if trainer.is_world_process_zero():
        save_logs(train_seconds=result.metrics["train_runtime"])


if __name__ == "__main__":
    main()
