# Measurements

From `results.json` of `kaggle_jobs/speed/speed.py`, kernel version 2, run
2026-12-24 on Kaggle's two T4s. Every stage succeeded. The raw file is kept at
`.superpowers/sdd/2026-12-22-puzzle-sft-pipeline/speed-results.json`.

Attempt 1 (kernel version 1) produced no numbers: the session came up with no
GPU and no network, though the kernel asked for both, and stopped 208 s in when
`pip install uv` could not reach pypi.org. Kaggle gates both accelerators and
internet behind phone verification of the account; once verified, attempt 2 ran
normally.

## Run

- Kernel: `nayanreddy05/puzzle-sft-speed-test` version 2, private, `-t 7200`
- Environment: **Python 3.14.11**, the first choice -- every pin installs and
  imports there, vLLM included, so no fallback to 3.13 was needed
- torch 2.13.0+cu130, transformers 5.19.0, peft 0.22.0, TRL 1.20.0,
  accelerate 1.16.0, datasets 5.2.0, vLLM 0.32.0 (exact set in `logs/freeze.log`)
- GPUs: 2 x Tesla T4, 14,911 MiB each, CUDA 13.0
- Base model revision: `70d244cc86ccca08cf5af4e1e306ecf908b1ad5e`
- Session GPU time billed: **2,489 s total for both attempts**, against a
  wall-clock of about the same, so **two T4s are billed once**, not twice

## Training (LoRA, two cards)

- 600-token rows, batch 8 per card: **1,671.6 tokens/s** over 60 steps
  (689 s of trainer time), peak **7,243 MiB** per card
- 2,048-token rows, batch 8 per card: **out of memory**, peak 13,821 MiB of
  14,911 before it died
- 2,048-token rows, batch 4 per card: **1,074.6 tokens/s** over 5 steps,
  peak **11,553 MiB** per card
- `main_run_rows(1671.6)` = **50,000** (the cap; the formula gives 60,156)

## vLLM (one card)

- Start-up: **124 s** (import plus engine start)
- 256 prompts, `max_tokens` 400: **868.2 output tokens/s**
- 256 prompts, `max_tokens` 1,024: **497.2 output tokens/s**
- LoRA checkpoint loads and generates with `enable_lora=True,
  max_lora_rank=64, max_loras=1`: **yes**, and the adapter changes the output
- Merged weights load and serve: yes, peak 13,095 MiB

Throughput is measured with `ignore_eos=True`, so every output has exactly
`max_tokens` tokens. Real outputs stop earlier, so these are lower bounds.

## Transformers fallback (one card)

- 32 prompts: 223 s, **83.4 output tokens/s**, peak 14,897 MiB, no empty outputs
- Load: 6.9 s

## Decisions (Task 4, Step 8)

1. **Batch 4 with accumulation 8** (effective batch 32) in every later run.
   Batch 8 ran out of memory on 2,048-token rows. Our own rows are shorter --
   traces are capped at 800 tokens and the longest prompts add about 250 -- but
   a mid-run OOM cannot be recovered from before the deadline, and it costs
   nothing: at either batch size `main_run_rows` is capped at 50,000 by the
   six-hour budget rather than by throughput.
2. **vLLM is the default backend.** It starts and serves merged weights and
   adapters, so the transformers fallback stays a fallback. At 83 tokens/s it
   is 10x slower and would not finish a real test set in 120 minutes, which is
   why `solve.py` drops to one sample per puzzle when it is used.
3. **SFT is well over 500 tokens/s**, so the per-family row counts in Task 9
   are not cut.
4. **Python 3.14**, as pinned. No fallback needed.

## Budget

At 1,671 tokens/s a 600-token row costs 0.36 s, so:

| Run | Rows | Hours |
|---|---|---|
| Main run, 50,000 rows at batch 8 | 50,000 | 5.0 |
| Main run, 50,000 rows at batch 4 (assumed 1,400 tokens/s) | 50,000 | 6.0 |
| Main run as actually planned, 24,000 rows at batch 4 | 24,000 | 2.9 |
| Evaluation, three splits through vLLM | -- | 1.5-2.0 |
| Untrained baseline on the same splits | -- | 0.7 |

**Against the deadline**, the main run is cut to about 24,000 rows rather than
50,000. The limit is wall-clock, not throughput or quota: the weekly quota
refreshes after the deadline, so the ~25 GPU-hours left are all there will be,
and a six-hour run that fails cannot be repeated and still leave time for the
report, the video and the weights upload. Three hours of training leaves room
for one full retry.

## Scale sweep (partial merges of the run-2 adapter)

From `results.json` of `kaggle_jobs/scalesweep/scalesweep.py`, kernel version 2,
run 2026-12-25 on one T4. All twelve arms succeeded. One sample per puzzle, so
these are the honest floor, without voting.

Version 1 produced only the base arm: all three merge stages died on
`ModuleNotFoundError: No module named 'trl'`, because `train.merge` imported
`base_revision` from `train.sft`, which imports the trainer at module scope,
and the evaluation environment installs `requirements.txt` plus accelerate and
datasets only. The helper moved to `train.runlog` and version 2 ran clean.

A merged model is `base + s * (fine-tune - base)`; `--scale` sets `s` by
dividing `lora_alpha`, which `tests/test_merge_scale.py` pins as exact to
7.5e-09 on a tiny model, with `s = 0` reproducing the base bit-for-bit.

| scale | seen (15 fam) | harder (15 fam) | unseen (2 fam) | objective |
|---|---|---|---|---|
| 0.00 (base) | 0.5307 | 0.2747 | 0.8200 | 0.5184 |
| 0.50 | 0.5587 | 0.2720 | 0.5600 | 0.4506 |
| 0.75 | 0.6573 | 0.3453 | 0.5800 | 0.5154 |
| 1.00 (run 2) | 0.6600 | 0.4173 | 0.5700 | **0.5424** |

- Merge stages: 77.2 s, 32.7 s, 31.5 s (the first includes the base download)
- Generation: 150-220 s for `seen` and `unseen`, 450-790 s for `harder`, which
  generates longest because the model is least sure there
- The base arm reproduced the earlier standalone measurement on `seen` (0.5307
  both times) and `unseen` (0.8200 both times); `harder` came out 0.2747 against
  0.265, so the harness is consistent to about a point
- Scale 1.0 reproduced run 2's standalone numbers: `seen` 0.660 both times,
  `unseen` 0.570 both times, `harder` 0.4173 against 0.421

**Reading.** `unseen` does not slope, it cliffs: 0.560, 0.580 and 0.570 at
scales 0.5, 0.75 and 1.0 against 0.820 at zero. Three separately merged models
agreeing within two points while the base sits 25 above them is why the drop is
read as real rather than as noise on 100 items. `seen` and `harder` do rise with
`s`, so scale 1.0 dominates: the full `unseen` price is paid at any `s > 0`, and
only `s = 1` collects the full benefit. Scale 0.5 scores below not training.
