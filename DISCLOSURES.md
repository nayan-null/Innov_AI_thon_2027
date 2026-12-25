# Disclosures

## Models

| Model | Use | Licence |
|---|---|---|
| [Qwen/Qwen3-1.7B](https://huggingface.co/Qwen/Qwen3-1.7B), commit `70d244cc86cc` | Base model and tokenizer | Apache-2.0 |

## Datasets

| Dataset | Use | Source |
|---|---|---|
| Starter kit `train.jsonl` | 16,000 of its 50,000 rows are in the training set | The organisers |
| Starter kit `dev.jsonl` | Evaluation only, never trained on | The organisers |
| Our generated puzzles | 20,000 rows of the training set, and all local proxies | The code in `puzzles/` |

No external puzzle dataset is used.

## AI tools

| Tool | Use |
|---|---|
| Claude Code (Anthropic) | Coding assistant: wrote most of the code, including the generators and their wording templates, and helped with the experiments, documentation, slides and video script |
| Gemini (Google) | Generated the cover illustration of the slides in `video/` |

The training text comes from the kit and from running the generators. No language
model was sampled to produce training rows.

## Libraries

vLLM, PyTorch, transformers, peft, TRL, datasets, accelerate, pytest and the
Kaggle CLI. Versions are in `requirements.txt`, `requirements-dev.txt` and
`logs/freeze.log`.

The organisers' `evaluate.py` and `validate.py` were used to check our scoring
and output format. They are not redistributed here.
