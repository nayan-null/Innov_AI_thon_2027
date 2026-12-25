# Small-model puzzle reasoning

A LoRA fine-tune of **Qwen/Qwen3-1.7B** (1,720,574,976 parameters) that solves
aptitude-style reasoning puzzles, trained on traces from verified generators we
wrote ourselves. Inference runs offline through vLLM with self-consistency
voting, and never reads the puzzle text except to pass it to the model.

## Approach

The problem is that a 1.7B model has to reason, and there is no large supply of
puzzles with correct worked solutions to teach it from. So we generate them.

**Every puzzle is solved twice, independently.** A family generates a puzzle and
a worked solution; a separate solver then recovers the answer from the stored
`facts` alone, without seeing the generator's answer or its trace. A puzzle is
only used if the independent solver finds **exactly one** answer and the trace
ends in it. For the constraint families that solver is a brute-force search
(`puzzles/csp.py: all_solutions`); for the rest it is a replay of the walk, the
date arithmetic, the family tree, or the rule.

**The write-up is a deduction, not a search.** `puzzles/csp.py: explain` never
calls the solver. It filters one clue at a time and writes down each step, so a
trace shows reasoning a reader can follow rather than an enumeration. Every
family writes each puzzle in at least two styles, so the model does not learn one
phrasing of one method.

**Nine families**, each at six levels, `level n` using `n + 2` people or steps:

| Family | Mechanism | Independent solver |
|---|---|---|
| `seating` | rows facing north or south, circles facing the centre | brute-force CSP |
| `ranking` | taller-than, k-th from the top, between | brute-force CSP |
| `scheduling` | people over days and sessions | brute-force CSP |
| `blood_relations` | a family tree, gender revealed indirectly | search over every gender assignment the clues allow |
| `direction` | walks with diagonal turns | exact replay; coordinates kept as `a + b·√2/2` with rational parts |
| `clock_calendar` | clock angles, drifting clocks, leap-year spans | `datetime` and `Fraction`; the trace counts odd days by hand |
| `arithmetic` | chained ratio, work, speed and percentage steps | `Fraction` throughout, so the printed working cannot disagree with the answer |
| `series` | next term | every rule in an explicit list that fits the shown terms must agree |
| `coding` | letter substitution | every rule in an explicit list consistent with the examples must agree |

**Ambiguity is designed out, not hoped away.** A puzzle is rejected if a second
rule in the list predicts a different answer, if a relation word is not unique
under some allowed gender assignment, or if any single clue already answers the
question — checked exactly, by solving with that clue alone, wherever the search
is small enough to do so.

**Inference** samples in rounds of 1, 4, then 8, stopping early once three
samples agree (`voting.py`), writes valid output files before the model is even
loaded, and starts no new work after 95 minutes. If vLLM will not start it falls
back to transformers at one sample per puzzle.

## Reproducing the weights

**The submitted weights are run 2: `configs/mixed.json`, 36,000 rows, fifteen
families.** `configs/main.json` builds run 1, the 24,000-row generated-only set
whose failure the report's ablation turns on; it is not the submission.

Requires two GPUs. We used Kaggle's two T4s; the speed test and every run log
are in `docs/measurements.md`, and the submitted run's own logs are in `logs/`.

```sh
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt

# 1. Build the training set the submitted weights were trained on.
#    Deterministic: this must reproduce the data_sha256 in logs/config.json,
#    af8ccd5deb13366056d31d8e66209e6e3764acb29cf618c52e16af874659d6fa.
.venv/bin/python -m puzzles.build --config configs/mixed.json --out data/mixed.jsonl.gz

# 2. Build the local evaluation proxies, excluding every training puzzle.
.venv/bin/python -m puzzles.build --proxies --config configs/mixed.json \
    --exclude data/mixed.jsonl.gz --out data/proxies

# 3. Fine-tune on two GPUs. TRL refuses a plain `python -m train.sft` here.
#    1,125 steps, one epoch, seed 0, effective batch 32.
.venv/bin/python -m torch.distributed.run --standalone --nproc_per_node 2 \
    -m train.sft --data data/mixed.jsonl.gz --model Qwen/Qwen3-1.7B \
    --out out/run --batch-size 4

# 4. Merge the adapter into the base model and hash the result. The SHA-256
#    must come out as a7c6a3697733bf4ac902a3806d2b7ab36e787f6dc1b7dcb649aaa0aaffb3efd3.
.venv/bin/python -m train.merge --adapter out/run/checkpoint-1125 \
    --model Qwen/Qwen3-1.7B --out out/merged --logs out/run/logs
```

`data/mixed.jsonl.gz` is committed, and the build is deterministic besides: the
gzip carries neither a timestamp nor a filename, so the same rows give the same
bytes on any machine, whatever `PYTHONHASHSEED` is. Step 1 can therefore be
checked against the committed file before a GPU is touched.

`--scale` on step 4 merges only part of the adapter, which the report uses to
measure what the fine-tune cost on unseen puzzle types; the submission is the
default, the whole adapter.

On Kaggle these steps run as private kernels, which is how the submitted
weights were actually made:

```sh
.venv/bin/python -m kaggle_jobs.pack out/upload   # tracked sources only, no secrets
.venv/bin/kaggle datasets create -p out/upload    # private by default
.venv/bin/kaggle kernels push -p kaggle_jobs/train --accelerator NvidiaTeslaT4
.venv/bin/kaggle kernels push -p kaggle_jobs/evaluate --accelerator NvidiaTeslaT4
.venv/bin/kaggle kernels push -p kaggle_jobs/scalesweep --accelerator NvidiaTeslaT4
```

Set your Kaggle username in each `kernel-metadata.json` first; the repository
keeps a placeholder rather than an account name.

## Running inference

```sh
.venv/bin/python solve.py --input PUZZLES.jsonl --output-dir OUT --weights-dir WEIGHTS
```

No starter kit was released, so the input's field names are not known.
`solve.py` tries the likely names for the id and the puzzle text, falls back to
the longest string in the row, accepts an unrecognised id field only when its
values are short and unique across every row, and prints which fields it read.

## Layout

| Path | Responsibility |
|---|---|
| `puzzles/core.py` | the contract every family keeps, and the registry |
| `puzzles/csp.py` | brute-force solver, and the separate deduction tracer |
| `puzzles/families/` | one family per file; a new file registers itself |
| `puzzles/build.py` | assemble the training set and the proxies |
| `train/` | LoRA fine-tune, merge, and the required run logs |
| `solve.py`, `voting.py`, `prompting.py` | inference, the stop rule, the one chat format |
| `evalkit/` | answer extraction and normalisation, family-averaged accuracy |
| `kaggle_jobs/` | the private Kaggle jobs: speed test, training, evaluation |

## Testing

```sh
.venv/bin/pytest -q          # 457 tests; the family contract is most of them
```

The contract test runs every registered family at every level and style over 40
seeds, checking that the independent solver agrees, that the trace ends in the
answer, that regeneration from the same seed is identical, that the only
difference between styles is the write-up, and that no trace exceeds 800 tokens.

## Limitations

- **The unseen term is not measured.** The competition scores
  `seen^0.3 x harder^0.3 x unseen^0.4`, and with no family held out of training
  there is nothing local to measure the 40% term against. `seen` and `harder`
  are measured; the objective reported in `docs/measurements.md` is explicitly
  the two measured terms only, and is not the competition's score.
- No starter kit was released, so `seen` is drawn from our own level 1-3
  generators rather than from `dev.jsonl`, and the input field names in
  `solve.py` are an informed guess rather than a known format.
- `arithmetic` prompts at levels 5-6 read as mechanical chains rather than
  natural word problems. Levels 1-3, which imitate the given data, read
  naturally.
- `blood_relations` has four phrasings per clue type, but they are syntactic
  variants rather than genuinely different sentence shapes.

## Disclosures

Every model, dataset and tool used is listed in `DISCLOSURES.md`.
