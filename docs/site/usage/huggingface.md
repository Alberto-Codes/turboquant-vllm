# Hugging Face reference

This example runs a randomly initialized Llama on CPU. It uses local tensors without downloading model weights or a tokenizer. For serving, follow the [native vLLM migration guide](vllm.md).

## Run the wheel example

Use uv and a checkout containing [the example](https://github.com/Alberto-Codes/turboquant-vllm/blob/main/scripts/hf_reference.py). Run the following from its root on Linux. The temporary directory keeps the installed wheel separate from the checkout and any existing server.

```bash
repo="$PWD"
work=$(mktemp -d)
uv build --wheel --out-dir "$work/dist"
uv venv --python 3.12 "$work/hf"
cd "$work"
uv pip install --torch-backend cpu --python "$work/hf/bin/python" "$work"/dist/*.whl torch==2.14.0 transformers==5.27.1
uv pip check --python "$work/hf/bin/python"
"$work/hf/bin/python" -I "$repo/scripts/hf_reference.py"
```

Expect an uncompressed control and K4/V4 and K4/V3 runs with finite logits and cache length growing from 63 to 64. Each run starts fresh. The model uses BF16, one dense layer, hidden size 256, intermediate size 512, two attention heads, one KV head, head dimension 128 and vocabulary size 256. A successful run tests cache integration. It says nothing about generated text quality, GPU kernels, multimodal models, shared KV, sliding windows or heterogeneous head widths.

## Compatibility matrix

The unreleased wheel declares `torch>=2.6` and `transformers>=4.57.6,<5.28`. Use these exact test points with Python 3.12 and torch 2.14.0 on CPU. Other combinations inside dependency bounds may differ.

| Transformers | Llama forward argument with `input_ids` and `use_cache=True` | Internal update | Role |
| --- | --- | --- | --- |
| 5.27.1 | `cache=cache` | `kwargs=kwargs` | Quick start |
| 5.25.1 | `cache=cache` | `kwargs=kwargs` | Modern regression |
| 4.57.6 | `past_key_values=cache` | Fourth positional cache metadata | Historical control |

For a control run, use a new temporary directory and substitute the exact Transformers pin. With the **published 1.5.0** package, the modern compressed runs failed with `unexpected keyword argument 'kwargs'` ([#94](https://github.com/Alberto-Codes/turboquant-vllm/issues/94)). The original 5.27.1 probe omitted a required vLLM dependency. Installing 1.5.0 normally pulls in vLLM and registers its plugin. For the original environment, see [historical reproduction](vllm.md#reproducing-historical-results).

## Wrapping your cache

Wrap a fresh `DynamicCache` and pass the underlying cache object to the model using the argument above. Keep prefill and decode inside the same context. Reading stats before leaving the context captures the retained storage during use.

```python
from transformers import DynamicCache
from turboquant_vllm import CompressedDynamicCache

cache = DynamicCache()
with CompressedDynamicCache(cache, head_dim=128, k_bits=4, v_bits=3) as wrapper:
    # Run prefill and decode here, as in scripts/hf_reference.py.
    stats = wrapper.compression_stats()
```

Exiting restores the cache methods. Use a fresh cache for each independent run. For a quantize-and-reconstruct control that stores only reconstructed tensors in the original cache, use `TurboQuantKVCache`.

## Memory accounting

For a direct non-fused update of 63 + 1 BF16 tokens, one batch, one layer, one KV head and width 128, the uncompressed pair costs `2 × 128 × 2 = 512` bytes per token. Each compressed vector stores a four-byte norm. Four-bit indices pack two per byte, while three-bit indices each occupy a byte.

| Mode | Packed bytes per pair | Packed bytes | BF16 equivalent | Payload ratio | Retained bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| K4/V4 | 68 + 68 | 8,704 | 32,768 | 3.76× | 41,472 |
| K4/V3 | 68 + 132 | 12,800 | 32,768 | 2.56× | 45,568 |

The reference keeps both compressed and reconstructed tensors for ordinary attention. This explains how a smaller payload can increase the bytes retained.

- `compression_stats()` reports `packed_bytes`, `baseline_bytes` and `payload_ratio`. Legacy `vram_bytes()`, `baseline_vram_bytes()`, `compression_ratio`, `savings_mib` and `vram_estimate` describe payloads only.
- `retained_bytes()` and the `retained_bytes` field count distinct underlying cache storage once, including aliases, bypassed layers and any fused placeholders. Model weights, compressor state, temporary tensors and allocator overhead are outside this count.
- `padded_slot_bytes` is unset here. The [serving layouts](vllm.md#choosing-a-layout) use their own alignment rules.
- **Peak VRAM is unknown** in this CPU check. A fused flag alone cannot establish which kernel ran. Measure peak allocation separately on the target GPU.

## Updating benchmark JSON readers

Treat `baseline.vram_peak_mib`, `turboquant.vram_peak_mib` and `comparison.vram_delta_mib` as nullable numbers. Without CUDA the benchmark now emits `null` where 1.5.0 reported zero. A measured peak covers PyTorch allocations on the current CUDA device, including the model and transient allocations. The delta subtracts the compressed run’s peak from the baseline peak.

In `turboquant.compression_stats`, a cache with only bypassed layers has zero packed bytes and null `payload_ratio` and `compression_ratio`. An empty cache returns an empty object. If the benchmark never observed a wrapped cache, this object is absent.
