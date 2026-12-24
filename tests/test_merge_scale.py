"""`train.merge --scale` must interpolate along the line from base to fine-tune.

The scale sweep reads a tradeoff off that line, so if a partial merge were not
exactly `base + s * (fine-tune - base)` the sweep would be measuring something
else. These tests pin the arithmetic on a tiny model built from a config, so
they need no download and no GPU.
"""

import json
from pathlib import Path

import pytest
import torch

from train.merge import scaled_adapter

peft = pytest.importorskip("peft")
transformers = pytest.importorskip("transformers")

ROOT = Path(__file__).resolve().parent.parent
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    """A two-layer Qwen3 and a LoRA adapter on it, with B drawn away from zero."""
    folder = tmp_path_factory.mktemp("tiny")
    torch.manual_seed(0)
    config = transformers.Qwen3Config(
        vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        tie_word_embeddings=False)
    transformers.Qwen3ForCausalLM(config).save_pretrained(folder / "base")
    lora = peft.LoraConfig(r=64, lora_alpha=64, lora_dropout=0.0, bias="none",
                           task_type="CAUSAL_LM", target_modules=TARGETS)
    model = peft.get_peft_model(
        transformers.Qwen3ForCausalLM.from_pretrained(folder / "base"), lora)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:  # B is initialised to zero, so every merge would be a no-op
                parameter.copy_(torch.randn_like(parameter) * 0.02)
    model.save_pretrained(folder / "adapter")
    return folder


def merged_state(tiny, scale: float, tmp_path) -> dict:
    adapter = scaled_adapter(tiny / "adapter", scale, tmp_path / f"scaled-{scale}")
    base = transformers.Qwen3ForCausalLM.from_pretrained(tiny / "base")
    return peft.PeftModel.from_pretrained(base, adapter).merge_and_unload().state_dict()


def test_scaled_adapter_only_rewrites_the_config(tiny, tmp_path):
    before = (tiny / "adapter" / "adapter_config.json").read_text()
    out = scaled_adapter(tiny / "adapter", 0.25, tmp_path / "quarter")
    config = json.loads((out / "adapter_config.json").read_text())
    assert config["lora_alpha"] / config["r"] == 0.25
    weights = out / "adapter_model.safetensors"
    # Linked, not copied: the real adapter is hundreds of megabytes.
    assert weights.is_symlink()
    assert weights.resolve() == (tiny / "adapter" / "adapter_model.safetensors")
    assert (tiny / "adapter" / "adapter_config.json").read_text() == before


@pytest.mark.parametrize("scale", [-0.5, 1.5])
def test_scale_outside_the_line_is_refused(tiny, tmp_path, scale):
    with pytest.raises(ValueError, match="between 0 and 1"):
        scaled_adapter(tiny / "adapter", scale, tmp_path / "bad")


def test_rslora_is_refused(tiny, tmp_path):
    """rslora scales by alpha / sqrt(r), so dividing alpha would not be the line."""
    folder = tmp_path / "rs"
    folder.mkdir()
    config = json.loads((tiny / "adapter" / "adapter_config.json").read_text())
    config["use_rslora"] = True
    (folder / "adapter_config.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="rslora"):
        scaled_adapter(folder, 0.5, tmp_path / "out")


def test_scale_zero_is_the_base_model_untouched(tiny, tmp_path):
    base = transformers.Qwen3ForCausalLM.from_pretrained(tiny / "base").state_dict()
    for name, tensor in merged_state(tiny, 0.0, tmp_path).items():
        assert torch.equal(tensor, base[name]), name


def test_scale_one_changes_every_targeted_tensor(tiny, tmp_path):
    base = transformers.Qwen3ForCausalLM.from_pretrained(tiny / "base").state_dict()
    one = merged_state(tiny, 1.0, tmp_path)
    changed = [name for name in base if not torch.equal(base[name], one[name])]
    assert len(changed) == 2 * len(TARGETS)


@pytest.mark.parametrize("scale", [0.25, 0.5, 0.75])
def test_a_partial_merge_is_on_the_line(tiny, tmp_path, scale):
    base = transformers.Qwen3ForCausalLM.from_pretrained(tiny / "base").state_dict()
    one = merged_state(tiny, 1.0, tmp_path)
    part = merged_state(tiny, scale, tmp_path)
    changed = [name for name in base if not torch.equal(base[name], one[name])]
    for name in changed:
        want = base[name] + scale * (one[name] - base[name])
        assert torch.allclose(part[name], want, atol=1e-6), name
        # And it really did move, so the check above is not comparing zeros.
        assert not torch.equal(part[name], base[name]), name


def test_merging_does_not_need_the_trainer():
    """The evaluation environment has peft but not trl.

    The first scale sweep lost three arms because `train.merge` reached
    `base_revision` through `train.sft`, which imports trl at module scope. The
    helper now lives in `train.runlog`; this keeps it from drifting back.
    """
    import subprocess
    import sys

    probe = (
        "import sys, train.merge, train.runlog;"
        "assert 'trl' not in sys.modules, sorted(m for m in sys.modules if 'trl' in m);"
        "assert train.runlog.base_revision is train.merge.base_revision"
    )
    subprocess.run([sys.executable, "-c", probe], check=True, cwd=ROOT)


def test_sft_still_exports_base_revision():
    """Moving it must not break the trainer or the callers that import it there."""
    from train import runlog, sft

    assert sft.base_revision is runlog.base_revision
