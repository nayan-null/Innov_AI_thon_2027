import csv
import hashlib
import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

import solve
from prompting import CHAT_KWARGS, build_messages
from solve import Sample, read_puzzles, run, weight_info

STARTED = 1_000_000
INFO = {"parameter_count": 7, "sha256": {"model.safetensors": "ab"}}


def puzzle(pid, prompt):
    return {"id": pid, "prompt": prompt}


PUZZLES = [puzzle("p-1", "agrees"), puzzle("पहेली-2", "alternates"), puzzle("p-3", "other")]


class FakeGenerate:
    """Answers each prompt with its own text; "alternates" changes every call."""

    def __init__(self, reply=None):
        self.calls = []
        self.reply = reply

    def __call__(self, prompts, seed):
        self.calls.append((list(prompts), seed))
        return [self.reply(p) if self.reply else self._default(p) for p in prompts]

    def _default(self, prompt):
        answer = f"{prompt}{len(self.calls)}" if prompt == "alternates" else prompt
        return Sample(f"thinking\nANSWER: {answer}", len(prompt))

    def samples_of(self, prompt):
        return sum(prompts.count(prompt) for prompts, _ in self.calls)


class Clock:
    """Jumps past the 95-minute limit once `generate` has been called `after` times."""

    def __init__(self, generate, after):
        self.generate, self.after = generate, after

    def __call__(self):
        return STARTED + (5700 if len(self.generate.calls) >= self.after else 10)


def solve_to(out, puzzles, generate, **kwargs):
    """Run, check that all three files exist and are whole, and read them back."""
    kwargs.setdefault("clock", lambda: STARTED + 10)
    run(puzzles, generate, out, INFO, STARTED, **kwargs)
    with open(out / "predictions.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(out / "generations.jsonl", encoding="utf-8") as f:
        generations = [json.loads(line) for line in f]
    assert json.loads((out / "run_info.json").read_text(encoding="utf-8")) == INFO
    assert sorted(p.name for p in out.iterdir()) == [
        "generations.jsonl", "predictions.csv", "run_info.json",
    ]
    return {row["id"]: row["answer"] for row in rows}, generations


def test_one_row_per_id_in_input_order(tmp_path):
    answers, _ = solve_to(tmp_path / "out", PUZZLES, FakeGenerate())
    assert list(answers) == ["p-1", "पहेली-2", "p-3"]
    assert answers["p-1"] == "agrees"


def test_unsettled_get_eight(tmp_path):
    generate = FakeGenerate()
    solve_to(tmp_path, PUZZLES, generate)
    assert generate.samples_of("agrees") == 4
    assert generate.samples_of("alternates") == 8


def test_seeds_follow_round_and_sample_index(tmp_path):
    generate = FakeGenerate()
    solve_to(tmp_path, PUZZLES, generate)
    assert [seed for _, seed in generate.calls] == [0, 1001, 1002, 1003, 2004, 2005, 2006, 2007]


def test_deadline_mid_round_keeps_files_valid(tmp_path):
    # Round 1 is three calls of one puzzle; round 2 starts with three calls for the first.
    generate = FakeGenerate()
    answers, generations = solve_to(
        tmp_path, PUZZLES, generate, chunk=1, clock=Clock(generate, after=6)
    )
    assert len(generate.calls) == 6
    assert len(answers) == 3 and all(answers.values())
    assert [g["id"] for g in generations] == ["p-1"] * 4 + ["पहेली-2", "p-3"]


def test_deadline_in_first_round(tmp_path):
    generate = FakeGenerate()
    answers, generations = solve_to(
        tmp_path, PUZZLES, generate, chunk=1, clock=Clock(generate, after=1)
    )
    assert answers == {"p-1": "agrees", "पहेली-2": "", "p-3": ""}
    assert len(generate.calls) == 1 and len(generations) == 1


def test_single_target(tmp_path):
    generate = FakeGenerate()
    _, generations = solve_to(tmp_path, PUZZLES, generate, targets=(1,))
    assert [g["id"] for g in generations] == ["p-1", "पहेली-2", "p-3"]


def test_all_truncated_still_valid(tmp_path):
    generate = FakeGenerate(lambda p: Sample("ran out of tokens", 1024))
    answers, _ = solve_to(tmp_path, PUZZLES, generate)
    assert answers == {"p-1": "", "पहेली-2": "", "p-3": ""}


def test_overlong_prompt_is_isolated(tmp_path):
    generate = FakeGenerate(
        lambda p: Sample("", 0) if p == "alternates" else Sample(f"ANSWER: {p}", 3)
    )
    answers, _ = solve_to(tmp_path, PUZZLES, generate)
    assert answers == {"p-1": "agrees", "पहेली-2": "", "p-3": "other"}


def test_generations_record_every_sample(tmp_path):
    generate = FakeGenerate()
    _, generations = solve_to(tmp_path, PUZZLES, generate)
    assert len(generations) == sum(len(prompts) for prompts, _ in generate.calls) == 16
    assert generations[0] == {"id": "p-1", "text": "thinking\nANSWER: agrees", "n_tokens": 6}


def test_build_messages_passes_the_puzzle_verbatim():
    system, user = build_messages("  Who sits at the end?\n")
    assert system["role"] == "system" and "ANSWER: <answer>" in system["content"]
    assert user == {"role": "user", "content": "  Who sits at the end?\n"}
    assert CHAT_KWARGS == {"enable_thinking": False}


def test_read_puzzles_skips_blank_lines(tmp_path):
    path = tmp_path / "in.jsonl"
    path.write_text(
        '{"id": "क", "prompt": "Q?", "extra": 1}\n\n  \n{"id": 2, "prompt": "R?"}\n',
        encoding="utf-8",
    )
    assert read_puzzles(path) == [puzzle("क", "Q?"), puzzle(2, "R?")]


@pytest.mark.parametrize("row,field", [('{"prompt": "Q?"}', "id"), ('{"id": 1}', "prompt")])
def test_read_puzzles_names_the_missing_field(tmp_path, row, field):
    path = tmp_path / "in.jsonl"
    path.write_text(row, encoding="utf-8")
    with pytest.raises(KeyError, match=field):
        read_puzzles(path)


@pytest.mark.parametrize("tied,count", [(True, 16), (False, 28)])
def test_weight_info_counts_tied_embeddings_once(tmp_path, tied, count):
    (tmp_path / "config.json").write_text(json.dumps({"tie_word_embeddings": tied}))
    save_file({"model.embed_tokens.weight": torch.zeros(3, 4)}, tmp_path / "a.safetensors")
    save_file(
        {"lm_head.weight": torch.zeros(3, 4), "model.norm.weight": torch.zeros(4)},
        tmp_path / "b.safetensors",
    )
    info = weight_info(tmp_path)
    assert info["parameter_count"] == count
    assert info["sha256"] == {
        name: hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
        for name in ("a.safetensors", "b.safetensors")
    }


def test_weight_info_rejects_a_directory_without_weights(tmp_path):
    with pytest.raises(FileNotFoundError):
        weight_info(tmp_path)


@pytest.mark.parametrize("vllm_starts,samples", [(True, 4), (False, 1)])
def test_main_falls_back_to_one_sample_without_vllm(tmp_path, monkeypatch, vllm_starts, samples):
    def load_vllm(weights_dir):
        if not vllm_starts:
            raise RuntimeError("engine did not start")
        return FakeGenerate()

    monkeypatch.setattr(solve, "load_vllm", load_vllm)
    monkeypatch.setattr(solve, "load_transformers", lambda weights_dir: FakeGenerate())
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS"):
        monkeypatch.setenv(name, "1")
    save_file({"w": torch.zeros(2)}, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "in.jsonl").write_text('{"id": 1, "prompt": "agrees"}', encoding="utf-8")
    solve.main([
        "--input", str(tmp_path / "in.jsonl"),
        "--output-dir", str(tmp_path / "out"),
        "--weights-dir", str(tmp_path),
    ])
    lines = (tmp_path / "out" / "generations.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == samples


@pytest.mark.slow
def test_transformers_fallback_end_to_end(tmp_path, monkeypatch):
    """Real files from a tiny random Qwen3 on CPU; vLLM is not installed here."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM

    # Downloaded once into the Hugging Face cache.
    weights = Path(snapshot_download("trl-internal-testing/tiny-Qwen3ForCausalLM"))

    def no_vllm(weights_dir):
        raise ImportError("vllm")

    monkeypatch.setattr(solve, "load_vllm", no_vllm)
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS"):
        monkeypatch.setenv(name, "1")
    puzzles = [puzzle("short", "What is 2+2?"), puzzle("long", "word " * 5000),
               puzzle("longer prompt", "A sits left of B. " * 20)]
    (tmp_path / "in.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in puzzles), encoding="utf-8"
    )
    solve.main([
        "--input", str(tmp_path / "in.jsonl"),
        "--output-dir", str(tmp_path / "out"),
        "--weights-dir", str(weights),
    ])
    lines = (tmp_path / "out" / "generations.jsonl").read_text(encoding="utf-8").splitlines()
    tokens = {g["id"]: g["n_tokens"] for g in map(json.loads, lines)}
    assert tokens["long"] == 0
    assert 0 < tokens["short"] <= 1024 and 0 < tokens["longer prompt"] <= 1024
    info = json.loads((tmp_path / "out" / "run_info.json").read_text(encoding="utf-8"))
    model = AutoModelForCausalLM.from_pretrained(weights, local_files_only=True)
    assert info["parameter_count"] == model.num_parameters()
