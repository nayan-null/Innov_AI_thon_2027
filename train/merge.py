"""Merge a LoRA checkpoint into the base model, for submission.

    python -m train.merge --adapter CKPT --model M --out weights/ --logs DIR/logs

`--scale` merges only part of the adapter, which interpolates between the base
model and the fine-tune; see `scaled_adapter`.
"""

import argparse
import json
import shutil
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from solve import weight_info
from train.runlog import write_weight_hashes
from train.sft import base_revision


def scaled_adapter(adapter: Path, scale: float, out: Path) -> Path:
    """An adapter whose LoRA scaling is `scale` times the one it was trained with.

    A merged model is `base + (alpha / r) * BA`, so dividing alpha down scales
    how much of the fine-tune reaches the weights: 1.0 is the adapter as
    trained, 0.0 is the base model untouched, and the values between are a
    straight line from one to the other. Only the config is rewritten; the
    weights themselves are linked, not copied, because they are hundreds of
    megabytes and nothing here changes them.
    """
    if not 0.0 <= scale <= 1.0:
        raise ValueError(f"scale must be between 0 and 1, not {scale}")
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("use_rslora"):
        raise ValueError("rslora scales by alpha / sqrt(r); this helper assumes alpha / r")
    out.mkdir(parents=True, exist_ok=True)
    for path in sorted(adapter.iterdir()):
        if not path.is_file() or path.name == "adapter_config.json":
            continue
        link = out / path.name
        if not link.exists():
            link.symlink_to(path.resolve())
    config["lora_alpha"] = config["r"] * scale
    (out / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")
    return out


def merge(adapter: Path, model: str, out: Path, revision: str | None = None,
          scale: float = 1.0, tmp: Path | None = None) -> None:
    """Merge in fp32 on the CPU, then save fp16 safetensors and the tokenizer."""
    if scale != 1.0:
        folder = (tmp or out.parent) / f"{out.name}-adapter-scale-{scale}"
        shutil.rmtree(folder, ignore_errors=True)
        adapter = scaled_adapter(adapter, scale, folder)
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
    parser.add_argument("--scale", type=float, default=1.0,
                        help="how much of the adapter to merge, 0.0 to 1.0")
    parser.add_argument("--tmp", type=Path, help="where to put the rescaled adapter")
    args = parser.parse_args(argv)

    merge(args.adapter, args.model, args.out, revision=args.revision,
          scale=args.scale, tmp=args.tmp)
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
