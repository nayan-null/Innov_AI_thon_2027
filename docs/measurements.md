# Measurements

Filled from `results.json` of `kaggle_jobs/speed/speed.py` (two T4s). Nothing here has been run yet.

Attempt 1 (2026-12-24, kernel version 1) produced no numbers: the session came up
with no GPU and no network, though the kernel asked for both, and stopped 208 s
in when `pip install uv` could not reach pypi.org. The weekly quota still shows
0 s of GPU used. Kaggle gates both accelerators and internet behind phone
verification of the account, so that is the thing to fix before re-running.

## Run

- Date and kernel version: not measured yet
- Environment (Python and library versions): not measured yet
- GPUs, driver and CUDA: not measured yet

## Training (LoRA, two cards)

- Tokens/s over 60 steps, 600-token rows: not measured yet
- Batch size per card: not measured yet
- Peak memory per card, 600-token rows: not measured yet
- Peak memory per card, 5 steps of 2,048-token rows (and whether batch 4 was needed): not measured yet
- `main_run_rows(tokens/s)`: not measured yet

## vLLM (one card)

- Start-up seconds: not measured yet
- Output tokens/s, 256 prompts, `max_tokens` 400: not measured yet
- Output tokens/s, 256 prompts, `max_tokens` 1,024: not measured yet
- LoRA checkpoint loads and generates (`enable_lora=True, max_lora_rank=64, max_loras=1`): not measured yet

Throughput is measured with `ignore_eos=True`, so every output has exactly `max_tokens` tokens.

## Transformers fallback (one card)

- 32 prompts, seconds and output tokens/s: not measured yet

## Budget

Not measured yet (Task 4, Step 7).
