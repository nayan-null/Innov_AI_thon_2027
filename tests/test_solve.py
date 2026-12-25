import csv
import hashlib
import json
import sys
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import transformers
from safetensors.torch import save_file
from transformers import BatchEncoding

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


def read_outputs(out):
    """Check that all three files exist and are whole, and read them back."""
    with open(out / "predictions.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(out / "generations.jsonl", encoding="utf-8") as f:
        generations = [json.loads(line) for line in f]
    json.loads((out / "run_info.json").read_text(encoding="utf-8"))
    assert sorted(p.name for p in out.iterdir()) == [
        "generations.jsonl", "predictions.csv", "run_info.json",
    ]
    return {row["id"]: row["answer"] for row in rows}, generations


def solve_to(out, puzzles, generate, **kwargs):
    kwargs.setdefault("clock", lambda: STARTED + 10)
    run(puzzles, generate, out, INFO, STARTED, **kwargs)
    assert json.loads((out / "run_info.json").read_text(encoding="utf-8")) == INFO
    return read_outputs(out)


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
    # The submission validator requires exactly these four fields.
    assert generations[0] == {
        "id": "p-1", "sample": 0, "text": "thinking\nANSWER: agrees", "n_tokens": 6,
    }
    assert all({"id", "sample", "n_tokens", "text"} == set(g) for g in generations)


def test_generations_number_the_samples_per_puzzle():
    """`sample` counts the calls for one puzzle, so it restarts at 0 for each."""
    import tempfile
    from pathlib import Path as _Path

    with tempfile.TemporaryDirectory() as folder:
        _, generations = solve_to(_Path(folder), PUZZLES, FakeGenerate())
    for puzzle in PUZZLES:
        numbers = [g["sample"] for g in generations if g["id"] == puzzle["id"]]
        assert numbers == list(range(len(numbers)))


def test_an_overlong_answer_is_cut_to_the_validator_limit(tmp_path):
    generate = FakeGenerate(lambda p: Sample("ANSWER: " + "x" * 200, 5))
    answers, _ = solve_to(tmp_path, PUZZLES, generate)
    for value in answers.values():
        assert len(value) <= 64 and "\n" not in value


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


def _read(tmp_path, text):
    path = tmp_path / "in.jsonl"
    path.write_text(text, encoding="utf-8")
    return read_puzzles(path)


# The kit uses `id` and `question`; these are other shapes the input might take.
@pytest.mark.parametrize(
    "row,expected",
    [
        ('{"puzzle_id": 7, "question": "Q?"}', puzzle(7, "Q?")),
        ('{"qid": "a", "problem": "Q?"}', puzzle("a", "Q?")),
        ('{"index": 3, "text": "Q?"}', puzzle(3, "Q?")),
        # No id at all: the row's position stands in for one.
        ('{"prompt": "Q?"}', puzzle(0, "Q?")),
        # Names we never thought of: the longest string is the puzzle, and a
        # short unique field beside it is taken as the id.
        ('{"ref": "x1", "riddle": "a longer question here"}',
         puzzle("x1", "a longer question here")),
    ],
)
def test_read_puzzles_finds_the_fields_whatever_they_are_called(tmp_path, row, expected):
    assert _read(tmp_path, row) == [expected]


def test_read_puzzles_ignores_a_repeated_label_when_looking_for_an_id(tmp_path):
    """A category is not an id, however much it looks like one."""
    rows = '{"family": "seating", "riddle": "who sits where?"}\n' \
           '{"family": "seating", "riddle": "and who sits here?"}\n'
    assert _read(tmp_path, rows) == [puzzle(0, "who sits where?"), puzzle(1, "and who sits here?")]


def test_read_puzzles_refuses_a_row_with_no_text_at_all(tmp_path):
    with pytest.raises(KeyError, match="no puzzle text"):
        _read(tmp_path, '{"id": 1, "level": 2}')


def test_read_puzzles_of_an_empty_file(tmp_path):
    assert _read(tmp_path, "\n  \n") == []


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


def test_a_crash_on_the_second_chunk_keeps_the_first(tmp_path):
    generate = FakeGenerate()

    def crashes_on_second_call(prompts, seed):
        if generate.calls:
            raise RuntimeError("engine died")
        return generate(prompts, seed)

    with pytest.raises(RuntimeError, match="engine died"):
        run(PUZZLES, crashes_on_second_call, tmp_path, INFO, STARTED,
            clock=lambda: STARTED, chunk=1)
    answers, generations = read_outputs(tmp_path)
    assert answers == {"p-1": "agrees", "पहेली-2": "", "p-3": ""}
    assert [g["id"] for g in generations] == ["p-1"]


def run_main(tmp_path, monkeypatch, puzzles):
    """Call `main` on a stand-in weights directory and return the output directory."""
    for name in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "VLLM_NO_USAGE_STATS"):
        monkeypatch.setenv(name, "1")
    save_file({"w": torch.zeros(2)}, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text("{}")
    (tmp_path / "in.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in puzzles), encoding="utf-8"
    )
    solve.main([
        "--input", str(tmp_path / "in.jsonl"),
        "--output-dir", str(tmp_path / "out"),
        "--weights-dir", str(tmp_path),
    ])
    return tmp_path / "out"


def fails_to_load(weights_dir):
    raise RuntimeError("engine did not start")


def test_no_backend_still_leaves_three_valid_files(tmp_path, monkeypatch):
    seen_before_loading = []

    def load_vllm(weights_dir):
        seen_before_loading.append(read_outputs(tmp_path / "out")[0])
        fails_to_load(weights_dir)

    monkeypatch.setattr(solve, "load_vllm", load_vllm)
    monkeypatch.setattr(solve, "load_transformers", fails_to_load)
    with pytest.raises(RuntimeError):
        run_main(tmp_path, monkeypatch, PUZZLES)
    answers, generations = read_outputs(tmp_path / "out")
    assert list(answers.items()) == [("p-1", ""), ("पहेली-2", ""), ("p-3", "")]
    assert seen_before_loading == [answers] and generations == []


def test_fallback_sends_at_most_32_prompts(tmp_path, monkeypatch, capsys):
    generate = FakeGenerate()
    monkeypatch.setattr(solve, "load_vllm", fails_to_load)
    monkeypatch.setattr(solve, "load_transformers", lambda weights_dir: generate)
    run_main(tmp_path, monkeypatch, [puzzle(i, f"q{i}") for i in range(70)])
    assert [len(prompts) for prompts, _ in generate.calls] == [32, 32, 6]
    assert "engine did not start" in capsys.readouterr().err


def test_fallback_loads_after_the_vllm_error_is_released(tmp_path, monkeypatch):
    class Engine:
        pass

    held = []

    def load_vllm(weights_dir):
        engine = Engine()
        held.append(weakref.ref(engine))
        fails_to_load(weights_dir)

    def load_transformers(weights_dir):
        assert sys.exception() is None
        assert held[0]() is None
        return FakeGenerate()

    monkeypatch.setattr(solve, "load_vllm", load_vllm)
    monkeypatch.setattr(solve, "load_transformers", load_transformers)
    run_main(tmp_path, monkeypatch, PUZZLES)


class CharTokenizer:
    """One token per character of the puzzle; token 0 pads and ends a sequence."""

    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return [ord(c) for c in messages[-1]["content"]]

    def pad(self, encoded, return_tensors):
        width = max(map(len, encoded["input_ids"]))
        rows = [[0] * (width - len(ids)) + ids for ids in encoded["input_ids"]]
        return BatchEncoding({"input_ids": torch.tensor(rows)})

    def decode(self, tokens, skip_special_tokens):
        return "".join(chr(t) for t in tokens if t)


class SmallCardModel:
    """Echoes each prompt, but runs out of memory above `limit` rows or on "!"."""

    device = "cpu"
    generation_config = SimpleNamespace(eos_token_id=0)

    def __init__(self, limit):
        self.limit = limit

    def to(self, device):
        return self

    def eval(self):
        return self

    def generate(self, input_ids, **kwargs):
        if len(input_ids) > self.limit or (input_ids == ord("!")).any():
            raise torch.cuda.OutOfMemoryError("simulated")
        # The reply starts straight after the prompts and is padded on the right.
        width = input_ids.shape[1] + 1
        replies = [row[row > 0].tolist() for row in input_ids]
        padded = [ids + [0] * (width - len(ids)) for ids in replies]
        return torch.cat([input_ids, torch.tensor(padded)], dim=1)


def load_small_card(monkeypatch, limit):
    monkeypatch.setattr(
        transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: CharTokenizer()
    )
    monkeypatch.setattr(
        transformers.AutoModelForCausalLM, "from_pretrained",
        lambda *a, **k: SmallCardModel(limit),
    )
    return solve.load_transformers(Path("weights"))


def test_out_of_memory_batches_are_split(monkeypatch):
    generate = load_small_card(monkeypatch, limit=2)
    prompts = ["a", "bb", "ccc", "d", "ee", "f", "g"]
    samples = generate(prompts, 0)
    assert [s.text for s in samples] == prompts
    assert [s.n_tokens for s in samples] == [len(p) + 1 for p in prompts]


def test_a_prompt_that_never_fits_in_memory_gets_an_empty_sample(monkeypatch):
    generate = load_small_card(monkeypatch, limit=8)
    samples = generate(["a", "!", "c"], 0)
    assert [s.text for s in samples] == ["a", "", "c"]
    assert samples[1] == Sample("", 0)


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
