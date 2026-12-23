"""Merge a LoRA checkpoint into the base model, for submission.

    python -m train.merge --adapter CKPT --model M --out weights/ --logs DIR/logs
"""

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from solve import weight_info
from train.runlog import write_weight_hashes
from train.sft import base_revision


def merge(adapter: Path, model: str, out: Path, revision: str | None = None) -> None:
    """Merge in fp32 on the CPU, then save fp16 safetensors and the tokenizer."""
    base = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=torch.float32)
    merged = PeftModel.from_pretrained(base, adapter).merge_and_unload()
    merged.half().save_pretrained(out)
    AutoTokenizer.from_pretrained(model, revision=revision).save_pretrained(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--logs", type=Path, help="the run's log folder, for the weight hashes")
    parser.add_argument("--revision", help="Hub revision of the base model")
    args = parser.parse_args(argv)

    merge(args.adapter, args.model, args.out, revision=args.revision)
    commit = base_revision(args.model, args.revision)
    print(f"base model {args.model} at commit {commit}")
    info = weight_info(args.out)
    if args.logs:
        write_weight_hashes(args.logs, info["sha256"])
        config_path = args.logs / "config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text())
            config["merge_base_model_revision"] = commit
            config_path.write_text(json.dumps(config, indent=2) + "\n")
    print(f"{info['parameter_count']:,} parameters")
    for name, digest in info["sha256"].items():
        print(f"{digest}  {name}")


if __name__ == "__main__":
    main()
