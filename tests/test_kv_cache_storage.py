"""CPU storage accounting for the HF reference cache."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import DynamicCache

from turboquant_vllm import CompressedDynamicCache

pytestmark = [pytest.mark.unit]


@pytest.mark.parametrize(
    ("v_bits", "packed", "ratio"), [(4, 8704, 3.76), (3, 12800, 2.56)]
)
def test_prefill_and_decode_storage(v_bits: int, packed: int, ratio: float) -> None:
    cache = DynamicCache()
    with CompressedDynamicCache(
        cache, head_dim=128, k_bits=4, v_bits=v_bits
    ) as wrapper:
        for tokens in (63, 1):
            key, value = torch.randn(2, 1, 1, tokens, 128, dtype=torch.bfloat16)
            cache.update(key, value, 0)
        stats = wrapper.compression_stats()
        assert stats["packed_bytes"] == wrapper.vram_bytes() == packed
        assert stats["baseline_bytes"] == wrapper.baseline_vram_bytes() == 32768
        assert stats["payload_ratio"] == stats["compression_ratio"] == ratio
        assert stats["savings_mib"] == (32768 - packed) / 2**20
        # Decoded buffers referenced by the layer count once.
        assert stats["retained_bytes"] == wrapper.retained_bytes() == packed + 32768
        assert stats["padded_slot_bytes"] is None


def test_bypassed_storage_excluded_from_payload_only() -> None:
    cache = DynamicCache()
    config = SimpleNamespace(layer_types=["sliding_attention", "full_attention"])
    with pytest.warns(UserWarning, match="sliding window"):
        wrapper = CompressedDynamicCache(
            cache, head_dim=128, bits=4, model_config=config
        )
    key, value = torch.randn(2, 1, 1, 1, 128, dtype=torch.bfloat16)
    cache.update(key, value, 1)
    stats = wrapper.compression_stats()
    assert stats["retained_bytes"] == 512
    assert stats["payload_ratio"] is None
    assert stats["packed_bytes"] == stats["baseline_bytes"] == 0
    cache.update(key, value, 0)
    stats = wrapper.compression_stats()
    assert stats["packed_bytes"] == 136
    assert stats["baseline_bytes"] == 512
    assert stats["retained_bytes"] == 136 + 512 + 512


def test_fused_placeholders_retain_shared_input_storage() -> None:
    """Exercise fused-mode storage only, without running an attention kernel."""
    cache = DynamicCache()
    with CompressedDynamicCache(cache, head_dim=128, bits=4) as wrapper:
        wrapper.fused_mode = True
        # Two offset views into a larger allocation retain all three slices.
        inputs = torch.ones(3, 1, 1, 1, 128, dtype=torch.bfloat16)
        cache.update(inputs[0], inputs[1], 0)
        assert wrapper.retained_bytes() == 136 + 3 * 256
        cache.update(inputs[0], inputs[1], 0)
        assert cache.get_seq_length() == 2
        assert wrapper.retained_bytes() == 2 * 136 + 3 * 256
        cache.reset()
        assert inputs.eq(1).all()
        assert wrapper.retained_bytes() == 0


def test_reset_releases_buffers_and_allows_reuse() -> None:
    cache = DynamicCache()
    original_reset = cache.reset
    key, value = torch.randn(2, 1, 1, 4, 128, dtype=torch.bfloat16)
    with CompressedDynamicCache(cache, head_dim=128, bits=4) as wrapper:
        cache.update(key, value, 0)
        cache.reset()
        assert cache.get_seq_length() == 0
        assert wrapper.compression_stats() == {}
        assert wrapper.vram_bytes() == wrapper.retained_bytes() == 0
        decoded, _ = cache.update(key, value, 0)
        assert decoded.shape == key.shape
        assert wrapper.retained_bytes() == 4 * (136 + 512)
    assert cache.reset == original_reset


def test_payload_projection_uses_each_layers_shape() -> None:
    cache = DynamicCache()
    with CompressedDynamicCache(cache, head_dim=128, bits=4) as wrapper:
        for i, (heads, width) in enumerate([(1, 128), (2, 256)]):
            key, value = torch.randn(2, 1, heads, 2, width, dtype=torch.bfloat16)
            cache.update(key, value, i)
        stats = wrapper.compression_stats()
        assert stats["vram_estimate"][4096] == round((136 + 2 * 264) * 4096 / 2**20, 2)


def test_sliding_window_drops_evicted_packed_storage() -> None:
    from transformers.cache_utils import DynamicSlidingWindowLayer

    cache = DynamicCache()
    layer = DynamicSlidingWindowLayer(sliding_window=4)
    cache.layers.append(layer)
    with CompressedDynamicCache(cache, head_dim=128, bits=4) as wrapper:
        for tokens, total in [(7, 7), (1, 8), (2, 10)]:
            key, value = torch.randn(2, 1, 1, tokens, 128, dtype=torch.bfloat16)
            cache.update(key, value, 0)
            assert cache.get_seq_length() == total
            assert layer.keys is not None and layer.values is not None
            assert layer.keys.shape[-2] == layer.values.shape[-2] == 3
            indices, norms, values, value_norms = wrapper.get_compressed(0)
            assert indices.shape[-2] == values.shape[-2] == 3
            assert norms.shape[-2] == value_norms.shape[-2] == 3
            torch.testing.assert_close(
                norms[..., -1, :], key[..., -1, :].float().norm(dim=-1, keepdim=True)
            )
            assert wrapper.vram_bytes() == 3 * 136
            decoded = sum(
                tensor.untyped_storage().nbytes()
                for tensor in (layer.keys, layer.values)
            )
            assert wrapper.retained_bytes() == decoded + 3 * 136
