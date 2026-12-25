# Data

| File | Rows | Contents |
|---|---|---|
| `mixed.jsonl.gz` | 36,000 | **The submitted run's training set**: 16,000 kit rows, 20,000 generated |
| `main.jsonl.gz` | 24,000 | Run 1's training set, generated rows only; kept for the ablation |
| `proxies/seen.jsonl.gz` | 750 | the 15 generated training families, levels 1-3 |
| `proxies/harder.jsonl.gz` | 750 | the same 15 families at level 6, which is never trained on |
| `proxies/unseen.jsonl.gz` | 100 | `truth_tellers` and `syllogism`, never trained on |

Each row has `family`, `level`, `prompt`, `trace` and `answer`. Kit rows keep the
kit's family names (`arith`, `blood`, `calendar`), so those stay
distinguishable from ours (`arithmetic`, `blood_relations`, `clock_calendar`).

The kit's own files are not redistributed whole. To rebuild `mixed.jsonl.gz`,
put `train.jsonl` in `data/kit/`.

```sh
python -m puzzles.build --config configs/mixed.json --out data/mixed.jsonl.gz
python -m puzzles.build --config configs/main.json --out data/main.jsonl.gz
python -m puzzles.build --proxies --config configs/mixed.json \
    --exclude data/mixed.jsonl.gz --out data/proxies
```

Rebuilds are byte-identical. `mixed.jsonl.gz` uncompresses to SHA-256
`af8ccd5deb13366056d31d8e66209e6e3764acb29cf618c52e16af874659d6fa`, the
`data_sha256` recorded in `logs/config.json`.
