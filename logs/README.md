# Run 2 — the run that produced the submitted weights

Everything here is Kaggle's own output from `nayanreddy05/puzzle-sft-train2`,
copied unedited. The submitted weights are the `merged/` output of this run.

| File | What it is |
|---|---|
| `config.json` | base model and its Hub commit, data file and its SHA-256, row count, seeds, LoRA config, every training argument, library versions |
| `loss_lr.csv` | loss and learning rate at all 1,125 steps |
| `hardware.json` | the cards, the GPU hours, the platform |
| `weights.sha256` | SHA-256 of the merged `model.safetensors` |
| `sft.log` | the trainer's own stdout |
| `merge.log` | merging the adapter into the base model |
| `env.log`, `freeze.log` | the resolved environment, every pin |
| `install_uv.log` | building that environment |

Reproducing it: `configs/mixed.json` builds the data, whose uncompressed
SHA-256 must come out as the `data_sha256` in `config.json`; then
`train/sft.py` under the launcher in the README, with `seed` 0.

Tokens in `config.json` are placeholders (`<HUB_TOKEN>`, `<PAD_TOKEN>`,
`<EOS_TOKEN>`) as the trainer writes them; no credential is recorded here.
