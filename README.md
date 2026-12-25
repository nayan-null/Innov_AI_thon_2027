# Small brain, big reasoning

A LoRA fine-tune of **Qwen/Qwen3-1.7B** (1,720,574,976 parameters) that solves
logic and aptitude puzzles, built for Innov-AI-tion 2027 (Elan & nVision, IIT
Hyderabad). It is trained on a mix of the organisers' worked solutions and
puzzles from 15 generators we wrote, and runs offline through vLLM with
self-consistency voting.

| | Untrained | Submitted |
|---|---|---|
| Organisers' dev set, 1,000 puzzles, official scorer | 0.350 | **0.598** |
| Estimated objective on our own proxies | 0.518 | **0.542** |

The full story, including a first run that scored *below* the untrained model,
is in [`docs/report.pdf`](docs/report.pdf).

## Submission

| | |
|---|---|
| Model weights, version 1 | [Kaggle: `puzzle-sft-qwen3-1-7b`, `run2-mixed`](https://www.kaggle.com/models/nayanreddy05/puzzle-sft-qwen3-1-7b/Transformers/run2-mixed/1) |
| Parameters | 1,720,574,976 |
| SHA-256 of `model.safetensors` | `a7c6a3697733bf4ac902a3806d2b7ab36e787f6dc1b7dcb649aaa0aaffb3efd3` |
| Report | [`docs/report.pdf`](docs/report.pdf) |
| Video and slides | [`video/`](video/) |
| AI tools used | Claude Code, and Gemini for the cover image of the slides |

The same Kaggle page also holds `run1-generated-only`, our first attempt. It is
not the submission.

## Approach

**The training mix** (`configs/mixed.json`, 36,000 rows) has three parts, one for
each part of the score:

| Rows | Source | Purpose |
|---|---|---|
| 16,000 | the kit's `train.jsonl`, 2,000 per family, difficulty 1-3 | the real wording |
| 8,000 | our generators for the same 8 families, levels 4-5 | harder puzzles |
| 12,000 | 7 families the kit does not have, levels 1-5 | breadth |

**Every generated puzzle is solved twice.** The generator writes a puzzle and a
worked solution; a separate solver recovers the answer from the puzzle's stored
facts, without seeing the generator's answer. The puzzle is kept only if the
solver finds exactly one answer and the worked solution ends in it.

**The worked solution is a deduction, not a search.** It applies one clue at a
time and writes each step down. Each family has at least two writing styles.

**Inference** (`solve.py`) samples each puzzle 4 times, and up to 8 when fewer
than three samples agree. It writes valid output files before loading the model,
starts no new work after 95 minutes, and falls back to transformers if vLLM will
not start. It never reads the puzzle text except to pass it to the model.

### Families

| | Families |
|---|---|
| In the kit, and generated at levels 4-5 | `seating`, `blood_relations`, `scheduling`, `direction`, `coding`, `series`, `clock_calendar`, `arithmetic` |
| Generated for breadth | `ranking`, `inequality`, `io_machine`, `floor_grid`, `age_coin_legs`, `invented_rules`, `odd_one_out` |
| Held out of training, to estimate `unseen` | `truth_tellers`, `syllogism` |

## Setup

Python 3.14. Inference needs one GPU; training used Kaggle's two free T4s.

```sh
python3.14 -m venv .venv
.venv/bin/pip install -r requirements.txt       # inference (vLLM; Linux with CUDA)
.venv/bin/pip install -r requirements-dev.txt   # data generation, training, tests
```

## Running inference

```sh
python solve.py --input test_inputs.jsonl --output-dir out/ --weights-dir weights/
```

`weights/` is the merged model. The script writes `predictions.csv`,
`generations.jsonl` and `run_info.json`.

## Reproducing the weights

```sh
# 1. Build the training set. Needs the kit's train.jsonl at data/kit/train.jsonl.
#    The result is also committed, so this step can be skipped or checked:
#    the rebuild is byte-identical to data/mixed.jsonl.gz.
python -m puzzles.build --config configs/mixed.json --out data/mixed.jsonl.gz

# 2. Fine-tune on two GPUs: 1,125 steps, one epoch, about 3.3 hours on two T4s.
REV=70d244cc86ccca08cf5af4e1e306ecf908b1ad5e
python -m torch.distributed.run --standalone --nproc_per_node 2 \
    -m train.sft --data data/mixed.jsonl.gz --model Qwen/Qwen3-1.7B \
    --revision $REV --out out/run --batch-size 4

# 3. Merge the adapter into the base model, and hash the result.
python -m train.merge --adapter out/run/checkpoint-1125 --model Qwen/Qwen3-1.7B \
    --revision $REV --out out/merged --logs out/run/logs
```

| File | SHA-256 |
|---|---|
| `mixed.jsonl`, uncompressed | `af8ccd5deb13366056d31d8e66209e6e3764acb29cf618c52e16af874659d6fa` |
| submitted `model.safetensors` | `a7c6a3697733bf4ac902a3806d2b7ab36e787f6dc1b7dcb649aaa0aaffb3efd3` |

Everything is seeded, and [`logs/`](logs/) holds the exact configuration and
package versions of the submitted run. We trained this configuration once, so we
have not tested whether a second GPU run gives bit-identical weights.

### On Kaggle

The submitted weights were made this way. Replace `INSERT_KAGGLE_USERNAME` in
each `*-metadata.json` first. Every asset is private.

```sh
python -m kaggle_jobs.pack out/upload              # code and generated data
kaggle datasets create -p out/upload
kaggle kernels push -p kaggle_jobs/train           # writes merged/, adapter/, logs/
# once training has finished:
kaggle kernels push -p kaggle_jobs/evaluate        # base and trained, on the proxies
kaggle kernels push -p kaggle_jobs/scalesweep      # the partial-merge ablation
kaggle kernels push -p kaggle_jobs/devrun          # solve.py on the dev set
```

`devrun` also needs `dev_inputs.jsonl` in the dataset: the kit's `dev.jsonl` with
only `id` and `question` kept. Score its `predictions.csv` with the kit's
`evaluate.py`.

## Layout

| Path | Contents |
|---|---|
| `solve.py`, `voting.py`, `prompting.py` | inference, the voting rule, the one chat format |
| `evalkit/` | answer extraction, normalisation and scoring |
| `puzzles/` | generators (`families/`), solver and deduction writer (`csp.py`), kit reader (`kit.py`), dataset builder (`build.py`) |
| `configs/` | `mixed.json` is the submitted run; `main.json` is run 1, kept for the ablation |
| `data/` | the generated training data and local proxies |
| `train/` | LoRA fine-tune, merge, run logs |
| `kaggle_jobs/` | training and evaluation as private Kaggle jobs |
| `logs/` | logs of the run that produced the submitted weights |
| `docs/` | the report, and the raw measurements behind it |
| `video/` | the submission video and its slides |
| `tests/` | `python -m pytest -q`, about 13 minutes |

To read some generated puzzles:
`python -m puzzles.show --family ranking --level 3 --n 5`

## Disclosures

Every model, dataset, library and AI tool is listed in
[`DISCLOSURES.md`](DISCLOSURES.md).
