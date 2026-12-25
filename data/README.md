# Training and evaluation data

The generated data the submitted weights were trained on, so the training can
be reproduced. The organisers' own starter-kit files are deliberately absent:
they are the organisers' to distribute, and `.gitignore` keeps `data/kit/` out.

| File | Rows | What it is |
|---|---|---|
| `mixed.jsonl.gz` | 36,000 | **what the submitted weights trained on.** 16,000 kit rows at difficulty 1-3, 8,000 of ours at levels 4-5, 12,000 across seven families the kit does not cover |
| `main.jsonl.gz` | 24,000 | run 1, generated rows only, 9 families. Kept because the ablation in the report turns on it: training on this alone scored *below* the untrained model |
| `proxies/seen.jsonl.gz` | 750 | 15 families at trained levels |
| `proxies/harder.jsonl.gz` | 750 | the same 15 families above those levels |
| `proxies/unseen.jsonl.gz` | 100 | `truth_tellers` and `syllogism`, held out of training entirely |

`mixed.jsonl.gz` uncompresses to SHA-256
`af8ccd5deb13366056d31d8e66209e6e3764acb29cf618c52e16af874659d6fa`, which is
the `data_sha256` recorded in `logs/config.json` by the training run itself.
That is the link between this file and the submitted weights.

## Rebuilding

    python -m puzzles.build --config configs/mixed.json --out data/mixed.jsonl.gz
    python -m puzzles.build --proxies --config configs/mixed.json \
        --exclude data/mixed.jsonl.gz

Generation is seeded and the gzip header carries no filename or timestamp, so a
rebuild is byte-identical, whatever `PYTHONHASHSEED` is set to. The second
command writes all three proxies: `unseen` is the config's `held_out` families,
and `--exclude` keeps any puzzle that appears in the training file out of them.
Both took about a minute each on a laptop CPU.

Every puzzle is solved twice by independent code before it becomes a row: once
by the generator that constructed it, once by a solver that only reads the
finished prompt. Rows whose two answers disagree are a build failure, not a
warning. See `DISCLOSURES.md` for sources and licensing.
