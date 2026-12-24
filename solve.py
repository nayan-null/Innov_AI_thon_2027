"""Inference entry point, run offline by the organisers.

    python solve.py --input X --output-dir out/ --weights-dir weights/
"""

import time

T0 = time.monotonic()  # the time limit includes the imports below

import argparse
import csv
import hashlib
import io
import json
import math
import os
import struct
import sys
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

from evalkit.answers import extract_answer
from prompting import CHAT_KWARGS, build_messages
from voting import pick, settled

# Input field names; Task 9 changes them if the real kit differs.
# No starter kit was released, so the input's field names are not known. These
# are tried in order; the first that a row carries is used for every row, and
# the choice is printed so the run log says which it was. Guessing beats
# failing: a loud failure on the organisers' machine scores nothing.
ID_FIELDS = ("id", "puzzle_id", "problem_id", "question_id", "example_id", "qid",
             "uid", "index", "idx")
PROMPT_FIELDS = ("prompt", "puzzle", "question", "problem", "text", "input",
                 "body", "statement", "puzzle_text", "question_text")

DEADLINE_SECONDS = 95 * 60  # no new work after this
MAX_ANSWER_CHARS = 64  # the submission validator's limit
MAX_PROMPT_TOKENS = 2048
MAX_NEW_TOKENS = 1024
TEMPERATURE = 0.6
TOP_P = 0.95
FALLBACK_CHUNK = 32  # prompts per batch in the transformers backend
# Also what the Kaggle speed test measures vLLM with.
ENGINE_ARGS = {
    "dtype": "float16",
    "gpu_memory_utilization": 0.88,
    "max_model_len": 3072,
    "max_num_seqs": 128,
    "enable_prefix_caching": True,
}


@dataclass
class Sample:
    text: str
    n_tokens: int


MAX_ID_CHARS = 64


def pick_fields(rows: list[dict]) -> tuple[str | None, str]:
    """Which key holds the id and which holds the puzzle, for rows like these.

    The puzzle text must be found: failing a known name, the longest string in
    the row is taken, since a puzzle is longer than any label beside it. For the
    id, an unknown name is accepted only on evidence -- its values must be short
    and unique across every row, as an identifier's are and a category label's
    are not. With no such field the row's position is used.
    """
    first = rows[0]
    prompt_field = next((name for name in PROMPT_FIELDS if name in first), None)
    if prompt_field is None:
        texts = [name for name, value in first.items() if isinstance(value, str)]
        if not texts:
            raise KeyError(
                f"no puzzle text in a row with keys {sorted(first)}; "
                f"expected one of {PROMPT_FIELDS}"
            )
        prompt_field = max(texts, key=lambda name: len(first[name]))
    id_field = next((name for name in ID_FIELDS if name in first), None)
    if id_field is None:
        id_field = next(
            (name for name in first if name != prompt_field and _identifies(rows, name)),
            None,
        )
    return id_field, prompt_field


def _identifies(rows: list[dict], name: str) -> bool:
    """Could this field be the id? Short values, present everywhere, all different."""
    seen = []
    for row in rows:
        value = row.get(name)
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            return False
        if isinstance(value, str) and len(value) > MAX_ID_CHARS:
            return False
        seen.append(value)
    return len(set(seen)) == len(seen)


def read_puzzles(path: Path) -> list[dict]:
    """The puzzles, as `{"id", "prompt"}`, whatever the input calls those fields."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return []
    id_field, prompt_field = pick_fields(rows)
    print(f"input fields: id={id_field!r}, prompt={prompt_field!r}", file=sys.stderr)
    return [
        {
            "id": row[id_field] if id_field is not None else number,
            "prompt": row[prompt_field],
        }
        for number, row in enumerate(rows)
    ]


def run(puzzles: list[dict], generate, out_dir: Path, info: dict, started: float,
        clock=time.monotonic, chunk=500, targets: tuple[int, ...] = (1, 4, 8)) -> None:
    """Sample in rounds up to each cumulative target, saving after every chunk.

    Targets above 4 apply only to puzzles whose vote is not yet settled.
    """
    samples: list[list[Sample]] = [[] for _ in puzzles]
    done = 0
    for round_, target in enumerate(targets):
        pending = [
            k for k in range(len(puzzles))
            if target <= 4 or not settled([s.text for s in samples[k]])
        ]
        # Each chunk finishes the round before the next starts, so that running
        # out of time leaves some puzzles with a full vote.
        for start in range(0, len(pending), chunk):
            batch = pending[start:start + chunk]
            for index in range(done, target):
                if clock() - started >= DEADLINE_SECONDS:
                    return
                new = generate([puzzles[k]["prompt"] for k in batch], 1000 * round_ + index)
                for k, sample in zip(batch, new, strict=True):
                    samples[k].append(sample)
                _write_outputs(out_dir, puzzles, samples, info)
        done = target


def _write_outputs(out_dir: Path, puzzles: list[dict], samples: list[list[Sample]],
                   info: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    table = io.StringIO()
    writer = csv.writer(table, lineterminator="\n")
    writer.writerow(["id", "answer"])
    lines = []
    for puzzle, group in zip(puzzles, samples):
        texts = [s.text for s in group]
        answer = extract_answer(texts[pick(texts)]) if texts else None
        writer.writerow([puzzle["id"], _one_line(answer)])
        # `sample` numbers the generation calls for this puzzle; the validator
        # requires it, along with id, n_tokens and text.
        lines += [
            json.dumps({"id": puzzle["id"], "sample": number, **asdict(sample)}) + "\n"
            for number, sample in enumerate(group)
        ]
    _replace(out_dir / "predictions.csv", table.getvalue())
    _replace(out_dir / "generations.jsonl", "".join(lines))
    _replace(out_dir / "run_info.json", json.dumps(info, indent=2) + "\n")


def _one_line(answer: str | None) -> str:
    """One line, at most MAX_ANSWER_CHARS: the validator refuses anything longer."""
    if not answer:
        return ""
    flat = " ".join(answer.split())
    return flat[:MAX_ANSWER_CHARS]


def _replace(path: Path, content: str) -> None:
    """Write through a temporary file, so the file on disk is never half-written."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(content, encoding="utf-8", newline="")
    os.replace(temporary, path)


def weight_info(weights_dir: Path) -> dict:
    """The parameter count (tied embeddings once) and a SHA-256 per weight file."""
    files = sorted(weights_dir.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {weights_dir}")
    shapes, hashes = {}, {}
    for path in files:
        with open(path, "rb") as f:
            # A safetensors file starts with the header length and a JSON header.
            (length,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
            f.seek(0)
            hashes[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
        header.pop("__metadata__", None)
        shapes.update({name: tensor["shape"] for name, tensor in header.items()})
    config = json.loads((weights_dir / "config.json").read_text(encoding="utf-8"))
    if config.get("tie_word_embeddings") and "model.embed_tokens.weight" in shapes:
        shapes.pop("lm_head.weight", None)
    return {"parameter_count": sum(map(math.prod, shapes.values())), "sha256": hashes}


def _guarded(tokenizer, complete):
    """A `generate` that formats prompts and never sends one that is too long.

    `complete(token_id_lists, seed)` returns one Sample per list.
    """
    def generate(prompts: list[str], seed: int) -> list[Sample]:
        encoded = [
            tokenizer.apply_chat_template(
                build_messages(p), add_generation_prompt=True, return_dict=False, **CHAT_KWARGS
            )
            for p in prompts
        ]
        fits = [i for i, ids in enumerate(encoded) if len(ids) <= MAX_PROMPT_TOKENS]
        samples = [Sample("", 0) for _ in prompts]
        if fits:
            new = complete([encoded[i] for i in fits], seed)
            for i, sample in zip(fits, new, strict=True):
                samples[i] = sample
        return samples

    return generate


def _split_when_out_of_memory(complete):
    """Retry a batch that does not fit on the GPU as two halves.

    A prompt that does not fit on its own gets an empty sample.
    """
    def split(token_ids: list, seed: int) -> list[Sample]:
        import torch

        try:
            return complete(token_ids, seed)
        except torch.cuda.OutOfMemoryError:
            pass
        # Outside the except block, so the failed batch's tensors can be freed.
        torch.cuda.empty_cache()
        if len(token_ids) == 1:
            return [Sample("", 0)]
        half = len(token_ids) // 2
        return split(token_ids[:half], seed) + split(token_ids[half:], seed)

    return split


def load_vllm(weights_dir: Path):
    """The normal backend. Untested: vLLM does not run on the development Mac."""
    from vllm import LLM, SamplingParams

    llm = LLM(model=str(weights_dir), **ENGINE_ARGS)

    def complete(token_ids, seed):
        params = SamplingParams(
            temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_NEW_TOKENS, seed=seed
        )
        outputs = llm.generate(
            [{"prompt_token_ids": ids} for ids in token_ids], params, use_tqdm=False
        )
        return [Sample(o.outputs[0].text, len(o.outputs[0].token_ids)) for o in outputs]

    return _guarded(llm.get_tokenizer(), complete)


def load_transformers(weights_dir: Path):
    """The fallback backend, used if vLLM does not start."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        weights_dir, local_files_only=True, padding_side="left"
    )
    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        weights_dir, local_files_only=True, dtype=torch.float16 if cuda else torch.float32
    ).to("cuda" if cuda else "cpu").eval()
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])

    def complete(token_ids, seed):
        torch.manual_seed(seed)
        batch = tokenizer.pad({"input_ids": token_ids}, return_tensors="pt").to(model.device)
        output = model.generate(
            **batch, do_sample=True, temperature=TEMPERATURE, top_p=TOP_P,
            max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.pad_token_id,
        )
        samples = []
        for row in output[:, batch["input_ids"].shape[1]:].tolist():
            # A row that finishes early is padded up to the longest in the batch.
            end = next((i + 1 for i, token in enumerate(row) if token in eos), len(row))
            text = tokenizer.decode(row[:end], skip_special_tokens=True)
            samples.append(Sample(text, end))
        return samples

    return _guarded(tokenizer, _split_when_out_of_memory(complete))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    # Set before any model library is imported: the run is offline.
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", VLLM_NO_USAGE_STATS="1")

    puzzles = read_puzzles(args.input)
    info = weight_info(args.weights_dir)
    # Valid files, every answer empty, in case nothing below works.
    _write_outputs(args.output_dir, puzzles, [[] for _ in puzzles], info)

    generate, options = None, {}
    try:
        generate = load_vllm(args.weights_dir)
    except Exception:
        traceback.print_exc()
    # Outside the except block, so the failed engine is not kept alive.
    if generate is None:
        print("vLLM did not start; falling back to transformers, one sample per puzzle",
              file=sys.stderr)
        generate = load_transformers(args.weights_dir)
        options = {"targets": (1,), "chunk": FALLBACK_CHUNK}
    run(puzzles, generate, args.output_dir, info, started=T0, **options)


if __name__ == "__main__":
    main()
