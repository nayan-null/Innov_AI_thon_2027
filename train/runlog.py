"""The `logs/` folder the organisers compare against their re-run."""

import csv
import hashlib
import json
import platform
from pathlib import Path

import torch
from transformers.utils.hub import cached_file


def base_revision(model: str, revision: str | None = None) -> str | None:
    """The Hub commit that `model` resolves to; None for a local directory."""
    snapshot = Path(cached_file(model, "config.json", revision=revision)).parent
    return snapshot.name if snapshot.parent.name == "snapshots" else None


def sha256_file(path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_logs(dir, config: dict, history: list[dict], gpu_hours: float,
               weight_sha256: dict[str, str]) -> None:
    """`history` is the trainer's `log_history`; entries without a loss are skipped."""
    dir = Path(dir)
    dir.mkdir(parents=True, exist_ok=True)
    (dir / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    with open(dir / "loss_lr.csv", "w", newline="") as f:
        writer = csv.DictWriter(
            f, ["step", "loss", "learning_rate"], extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(entry for entry in history if "loss" in entry)
    hardware = {
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        "gpu_hours": gpu_hours,
        "platform": platform.platform(),
    }
    (dir / "hardware.json").write_text(json.dumps(hardware, indent=2) + "\n")
    write_weight_hashes(dir, weight_sha256)


def write_weight_hashes(dir, weight_sha256: dict[str, str]) -> None:
    """In `sha256sum` format, so `sha256sum -c` can check the weights."""
    lines = [f"{digest}  {name}\n" for name, digest in sorted(weight_sha256.items())]
    (Path(dir) / "weights.sha256").write_text("".join(lines))
