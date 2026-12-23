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
