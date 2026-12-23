import csv
import gzip
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompting import CHAT_KWARGS, build_messages
from train.runlog import sha256_file, write_logs
from train.sft import (
    accumulation_steps, make_trainer, sample_rows, tokenize_row, tokenize_rows,
)

MODEL = "trl-internal-testing/tiny-Qwen3ForCausalLM"
ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL)


def make_row(prompt="Ann is taller than Bo. Who is shorter?", trace="Ann is taller.\nANSWER: Bo"):
    return {"family": "ranking", "level": 1, "prompt": prompt, "trace": trace, "answer": "Bo"}


def prompt_ids(tokenizer, prompt):
    return tokenizer.apply_chat_template(
        build_messages(prompt), add_generation_prompt=True, return_dict=False, **CHAT_KWARGS
    )


def trained_text(tokenizer, example):
    return tokenizer.decode([label for label in example["labels"] if label != -100])


def test_only_assistant_tokens_have_loss(tokenizer):
    row = make_row()
    example = tokenize_row(tokenizer, row)
    n_prompt = len(prompt_ids(tokenizer, row["prompt"]))

    assert set(example) == {"input_ids", "labels"}
    assert example["labels"][:n_prompt] == [-100] * n_prompt
    assert example["labels"][n_prompt:] == example["input_ids"][n_prompt:]
    assert trained_text(tokenizer, example) == row["trace"] + tokenizer.eos_token


def test_train_and_infer_prompts_match(tokenizer):
    row = make_row()
    expected = prompt_ids(tokenizer, row["prompt"])
    assert tokenize_row(tokenizer, row)["input_ids"][:len(expected)] == expected


def test_long_row_not_truncated(tokenizer, tmp_path):
    row = make_row(prompt="word " * 400, trace="so " * 800 + "\nANSWER: Bo")
    trainer = make_trainer(MODEL, [tokenize_row(tokenizer, row)], tmp_path, tokenizer)
    example = trainer.train_dataset[0]

    assert len(example["input_ids"]) > 1200
    assert tokenizer.decode(example["input_ids"]).endswith("ANSWER: Bo<|im_end|>")
    assert trained_text(tokenizer, example) == row["trace"] + "<|im_end|>"


def test_over_long_rows_are_dropped_and_counted(tokenizer):
    short = make_row()
    long = make_row(trace="so " * 2100 + "\nANSWER: Bo")
    examples, dropped = tokenize_rows(tokenizer, [short, long, short])

    assert dropped == 1
    assert examples == [tokenize_row(tokenizer, short)] * 2


def test_max_rows_takes_a_seeded_sample():
    rows = list(range(100))  # stands for a file ordered by family

    sample = sample_rows(rows, 10, seed=0)
    assert sample == sample_rows(rows, 10, seed=0)
    assert sample != sample_rows(rows, 10, seed=1)
    assert len(set(sample)) == 10 and max(sample) >= 10
    assert sample_rows(rows, None, seed=0) == rows


@pytest.mark.parametrize("batch_size, processes, steps", [(8, 2, 2), (4, 2, 4), (8, 1, 4)])
def test_accumulation_keeps_effective_batch_at_32(batch_size, processes, steps):
    assert accumulation_steps(batch_size, processes) == steps


@pytest.mark.parametrize("batch_size, processes", [(6, 2), (64, 1), (0, 1)])
def test_accumulation_refuses_uneven_batch(batch_size, processes):
    with pytest.raises(ValueError, match="32"):
        accumulation_steps(batch_size, processes)


@pytest.mark.skipif(torch.cuda.is_available(), reason="CPU settings")
def test_cpu_training_is_fp32_and_not_on_the_apple_gpu(tokenizer, tmp_path):
    trainer = make_trainer(MODEL, [tokenize_row(tokenizer, make_row())], tmp_path, tokenizer)

    assert trainer.args.device.type == "cpu"
    assert not trainer.args.fp16 and not trainer.args.bf16
    assert {p.dtype for p in trainer.model.parameters()} == {torch.float32}


def test_logs_complete(tmp_path):
    history = [
        {"step": 1, "loss": 2.5, "learning_rate": 1e-4, "epoch": 0.5},
        {"step": 2, "loss": 1.5, "learning_rate": 5e-5, "epoch": 1.0},
        {"step": 2, "train_runtime": 3.0},  # the trainer's closing summary has no loss
    ]
    out = tmp_path / "logs"
    write_logs(out, {"base_model": "m", "seed": 7}, history, 1.25, {"model.safetensors": "ab12"})

    assert json.loads((out / "config.json").read_text()) == {"base_model": "m", "seed": 7}
    with open(out / "loss_lr.csv", newline="") as f:
        assert list(csv.reader(f)) == [
            ["step", "loss", "learning_rate"], ["1", "2.5", "0.0001"], ["2", "1.5", "5e-05"],
        ]
    hardware = json.loads((out / "hardware.json").read_text())
    assert hardware["gpu_hours"] == 1.25
    assert hardware["gpus"] == [
        torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())
    ]
    assert (out / "weights.sha256").read_text() == "ab12  model.safetensors\n"


def test_sha256_file(tmp_path):
    path = tmp_path / "data"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def run_module(*args):
    result = subprocess.run(
        [sys.executable, "-m", *map(str, args)], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.slow
def test_smoke_train_merge(tokenizer, tmp_path):
    rows = [make_row(trace=f"Step {i}: Ann is taller.\nANSWER: Bo") for i in range(40)]
    rows.append(make_row(trace="so " * 2100 + "\nANSWER: Bo"))
    data = tmp_path / "train.jsonl.gz"
    with gzip.open(data, "wt", encoding="utf-8") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    out, weights = tmp_path / "out", tmp_path / "weights"
    logs = out / "logs"

    # A high learning rate, so that the adapter visibly changes the logits in 4 steps.
    train = ("train.sft", "--data", data, "--model", MODEL, "--max-steps", 4, "--lr", 1e-2)
    run_module(*train, "--out", out)

    checkpoint = out / "checkpoint-4"
    adapter_config = json.loads((checkpoint / "adapter_config.json").read_text())
    assert (adapter_config["r"], adapter_config["lora_alpha"], adapter_config["lora_dropout"]) == (64, 64, 0)
    assert sorted(adapter_config["target_modules"]) == sorted(
        "q_proj k_proj v_proj o_proj gate_proj up_proj down_proj".split()
    )
    config = json.loads((logs / "config.json").read_text())
    assert config["base_model"] == MODEL
    assert re.fullmatch("[0-9a-f]{40}", config["base_model_revision"])
    assert config["data_sha256"] == sha256_file(data)
    assert (config["rows"], config["rows_dropped_over_length"]) == (40, 1)
    assert (config["seed"], config["learning_rate"], config["effective_batch_size"]) == (0, 1e-2, 32)
    assert len((logs / "loss_lr.csv").read_text().splitlines()) == 1 + 4

    # The same seed trains the same adapter.
    run_module(*train, "--out", tmp_path / "again")
    assert sha256_file(tmp_path / "again/checkpoint-4/adapter_model.safetensors") == sha256_file(
        checkpoint / "adapter_model.safetensors"
    )

    run_module("train.merge", "--adapter", checkpoint, "--model", MODEL, "--out", weights, "--logs", logs)

    assert not list(weights.glob("adapter*"))
    assert (logs / "weights.sha256").read_text() == "".join(
        f"{sha256_file(path)}  {path.name}\n" for path in sorted(weights.glob("*.safetensors"))
    )
    assert AutoModelForCausalLM.from_pretrained(weights, dtype="auto").dtype == torch.float16
    assert AutoTokenizer.from_pretrained(weights).eos_token == "<|im_end|>"

    ids = torch.tensor([tokenize_row(tokenizer, rows[0])["input_ids"]])
    base = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    with torch.no_grad():
        base_logits = base(ids).logits
        adapter_logits = PeftModel.from_pretrained(base, checkpoint)(ids).logits
        merged = AutoModelForCausalLM.from_pretrained(weights, dtype=torch.float32)
        merged_logits = merged(ids).logits
    assert (adapter_logits - base_logits).abs().max() > 1e-2
    assert (merged_logits - adapter_logits).abs().max() < 1e-3
