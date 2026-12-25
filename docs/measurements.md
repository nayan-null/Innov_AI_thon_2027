# Measurements

The raw numbers behind the report. All runs were private Kaggle sessions on
Tesla T4s, 24-25 December 2026. "Proxies" are the files in `data/proxies/`.

## Dev set, official scorer

`solve.py` with voting, on the kit's 1,000 dev puzzles.

| Family | Untrained | Run 1 | Run 2 (submitted) |
|---|---|---|---|
| arith | 0.680 | 0.432 | 0.808 |
| blood | 0.288 | 0.184 | 0.808 |
| calendar | 0.400 | 0.248 | 0.424 |
| coding | 0.168 | 0.152 | 0.400 |
| direction | 0.232 | 0.136 | 0.712 |
| scheduling | 0.312 | 0.304 | 0.472 |
| seating | 0.216 | 0.232 | 0.424 |
| series | 0.504 | 0.464 | 0.736 |
| **mean** | **0.350** | **0.269** | **0.598** |
| difficulty 1 / 2 / 3 | .486 / .324 / .270 | .444 / .232 / .168 | .703 / .609 / .508 |

Generated tokens per puzzle: 1,264 for run 1, 996 for run 2.

## Run 2 on dev, by how the vote went

| Samples | Largest agreement | Puzzles | Accuracy |
|---|---|---|---|
| 4 | 4 | 457 | 0.919 |
| 4 | 3 | 162 | 0.463 |
| 8 | any | 381 | 0.270 |

| Family | First sample | Voted | Any sample right |
|---|---|---|---|
| arith | 0.808 | 0.808 | 0.832 |
| blood | 0.768 | 0.808 | 0.888 |
| calendar | 0.448 | 0.424 | 0.744 |
| coding | 0.368 | 0.400 | 0.504 |
| direction | 0.704 | 0.712 | 0.896 |
| scheduling | 0.360 | 0.472 | 0.776 |
| seating | 0.296 | 0.424 | 0.800 |
| series | 0.720 | 0.736 | 0.880 |

## Scale sweep: partial merges of run 2's adapter

One sample per puzzle, all scales in one session (`kaggle_jobs/scalesweep`).

| Scale | seen | harder | unseen | objective | `syllogism` | `truth_tellers` |
|---|---|---|---|---|---|---|
| 0.00 (untrained) | 0.531 | 0.275 | 0.820 | 0.518 | 0.94 | 0.70 |
| 0.50 | 0.559 | 0.272 | 0.560 | 0.451 | 0.90 | 0.22 |
| 0.75 | 0.657 | 0.345 | 0.580 | 0.515 | 0.90 | 0.26 |
| 1.00 (run 2) | 0.660 | 0.417 | 0.570 | 0.542 | 0.76 | 0.38 |

The same, with `seen` and `harder` restricted to the eight official families:

| Scale | seen | harder | objective |
|---|---|---|---|
| 0.00 | 0.475 | 0.200 | 0.456 |
| 0.50 | 0.533 | 0.208 | 0.410 |
| 0.75 | 0.593 | 0.338 | 0.496 |
| 1.00 | 0.575 | 0.413 | 0.519 |

Mean output length on `truth_tellers`: 2,359 characters at scale 0, 1,180 at
0.5, 1,358 at 1.0.

An earlier session gave the same `seen` and `unseen` for both endpoints, and
`harder` of 0.265 (untrained) and 0.421 (run 2).

## Run 2 per family on the proxies

| Family | seen, untrained | seen, run 2 | harder, untrained | harder, run 2 |
|---|---|---|---|---|
| age_coin_legs | 0.96 | 0.94 | 0.80 | 0.44 |
| arithmetic | 0.68 | 0.94 | 0.36 | 0.92 |
| blood_relations | 0.26 | 0.74 | 0.10 | 0.52 |
| clock_calendar | 0.64 | 0.60 | 0.54 | 0.48 |
| coding | 0.04 | 0.08 | 0.00 | 0.00 |
| direction | 0.64 | 0.82 | 0.08 | 0.42 |
| floor_grid | 0.28 | 0.50 | 0.12 | 0.28 |
| inequality | 0.84 | 0.98 | 0.62 | 0.82 |
| invented_rules | 0.38 | 0.62 | 0.10 | 0.14 |
| io_machine | 0.62 | 0.96 | 0.16 | 0.50 |
| odd_one_out | 0.78 | 0.70 | 0.60 | 0.62 |
| ranking | 0.30 | 0.60 | 0.12 | 0.16 |
| scheduling | 0.36 | 0.52 | 0.08 | 0.26 |
| seating | 0.34 | 0.52 | 0.12 | 0.28 |
| series | 0.84 | 0.38 | 0.32 | 0.42 |

Voting with four samples raised run 2's `seen` from 0.660 to 0.696.

Run 1, on its own nine training families: `seen` 0.411 untrained, 0.729 trained;
`harder` 0.136 untrained, 0.387 trained.

## Hardware

Measured on two T4s (14.9 GB each) before training, to choose the batch size:

- LoRA training at batch 8 per card: 1,672 tokens/s on 600-token rows, but out
  of memory on 2,048-token rows. Batch 4 per card fits, at 1,075 tokens/s.
- vLLM on one card: starts in 124 s, then 868 output tokens/s at `max_tokens`
  400 and 497 at 1,024.
- The transformers fallback: 83 output tokens/s.
