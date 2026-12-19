"""Offline CPU smoke test for a wheel installed alongside Transformers."""

from contextlib import nullcontext
from inspect import signature

import torch
from transformers import DynamicCache, LlamaConfig, LlamaForCausalLM

from turboquant_vllm import CompressedDynamicCache


@torch.inference_mode()
def run(v_bits: int | None) -> None:
    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=128,
    )
    model = LlamaForCausalLM(config).to(torch.bfloat16).eval()
    cache = DynamicCache()
    original = cache.update, cache.get_seq_length, cache.reset
    argument = (
        "cache" if "cache" in signature(model.forward).parameters else "past_key_values"
    )
    wrapper = (
        CompressedDynamicCache(cache, head_dim=128, k_bits=4, v_bits=v_bits)
        if v_bits is not None
        else nullcontext()
    )
    with wrapper as compressed:
        for start, end in [(0, 63), (63, 64)]:
            output = model(
                input_ids=torch.arange(start, end).unsqueeze(0),
                use_cache=True,
                **{argument: cache},
            )
            assert output.logits.shape == (1, end - start, 256)
            assert torch.isfinite(output.logits).all()
            assert cache.get_seq_length() == end
            if compressed is not None:
                assert compressed.vram_bytes() > 0
    assert (cache.update, cache.get_seq_length, cache.reset) == original
    assert cache.get_seq_length() == 64
    mode = "control" if v_bits is None else f"K4/V{v_bits}"
    print(f"{mode} ({argument}): 63 + 1 tokens, finite logits, cache restored")


if __name__ == "__main__":
    for bits in (None, 4, 3):
        run(bits)
