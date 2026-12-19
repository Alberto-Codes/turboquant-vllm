"""Unit tests for benchmark._detect_model_config division guard."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from turboquant_vllm.benchmark import _detect_model_config

pytestmark = [pytest.mark.unit]


def _make_config(
    *,
    head_dim: int | None = 128,
    num_heads: int = 8,
    hidden_size: int = 1024,
    num_kv_heads: int = 8,
    num_layers: int = 32,
    has_head_dim: bool = True,
) -> SimpleNamespace:
    """Build a mock model with config attributes."""
    cfg_attrs: dict = {
        "hidden_size": hidden_size,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "num_hidden_layers": num_layers,
    }
    if has_head_dim:
        cfg_attrs["head_dim"] = head_dim
    return SimpleNamespace(config=SimpleNamespace(**cfg_attrs))


def _make_vlm_config(
    *,
    head_dim: int | None = 128,
    num_heads: int = 8,
    hidden_size: int = 1024,
    num_kv_heads: int = 8,
    num_layers: int = 32,
) -> SimpleNamespace:
    """Build a mock VLM model with nested text_config."""
    text_cfg = SimpleNamespace(
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        head_dim=head_dim,
        num_key_value_heads=num_kv_heads,
        num_hidden_layers=num_layers,
    )
    return SimpleNamespace(config=SimpleNamespace(text_config=text_cfg))


class TestDetectModelConfig:
    """Tests for _detect_model_config head_dim resolution and division guard."""

    def test_explicit_head_dim(self) -> None:
        model = _make_config(head_dim=128)
        result = _detect_model_config(model)
        assert result["head_dim"] == 128

    def test_head_dim_none_falls_back(self) -> None:
        model = _make_config(head_dim=None, hidden_size=1024, num_heads=8)
        result = _detect_model_config(model)
        assert result["head_dim"] == 128

    def test_num_heads_zero_with_explicit_head_dim(self) -> None:
        model = _make_config(head_dim=128, num_heads=0)
        result = _detect_model_config(model)
        assert result["head_dim"] == 128

    def test_num_heads_zero_without_head_dim_raises(self) -> None:
        model = _make_config(head_dim=None, num_heads=0)
        with pytest.raises(ValueError, match="num_attention_heads=0"):
            _detect_model_config(model)

    def test_explicit_head_dim_zero_raises(self) -> None:
        model = _make_config(head_dim=0)
        with pytest.raises(ValueError, match="head_dim=0"):
            _detect_model_config(model)

    def test_explicit_head_dim_negative_raises(self) -> None:
        model = _make_config(head_dim=-1)
        with pytest.raises(ValueError, match="head_dim=-1"):
            _detect_model_config(model)

    def test_head_dim_absent_falls_back(self) -> None:
        model = _make_config(has_head_dim=False, hidden_size=1024, num_heads=8)
        result = _detect_model_config(model)
        assert result["head_dim"] == 128

    def test_vlm_nested_text_config(self) -> None:
        model = _make_vlm_config(head_dim=128)
        result = _detect_model_config(model)
        assert result["head_dim"] == 128


def test_benchmark_reports_payload_storage_and_unknown_peak(
    monkeypatch, capsys
) -> None:
    import json

    import torch
    from transformers import DynamicCache

    from turboquant_vllm import benchmark

    def infer(*args, **kwargs):
        cache = DynamicCache()
        key, value = torch.randn(2, 1, 1, 1, 128, dtype=torch.bfloat16)
        cache.update(key, value, 0)
        return "text", benchmark._get_vram_mb(), 1.0

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(
        benchmark, "load_model", lambda _: (_make_config(), None, False)
    )
    monkeypatch.setattr(benchmark, "run_inference", infer)
    result = benchmark.run_benchmark("cpu", "test", bits=4, compressed=True)
    report = json.loads(json.dumps(result))
    assert report["baseline"]["vram_peak_mib"] is None
    assert report["turboquant"]["vram_peak_mib"] is None
    assert report["comparison"]["vram_delta_mib"] is None
    stats = report["turboquant"]["compression_stats"]
    assert stats["packed_bytes"] == 136
    assert stats["retained_bytes"] == 648
    assert stats["padded_slot_bytes"] is None
    output = capsys.readouterr().out
    assert "Payload ratio: 3.76x" in output
    assert "Retained KV storage: 648 bytes" in output
    assert "Padded serving slot: not applicable" in output
    assert "unmeasured" in output
    assert "saved" not in output
