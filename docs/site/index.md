# turboquant-vllm

Use this [TurboQuant](https://arxiv.org/abs/2504.19874) reference to study how quantization changes a Hugging Face `DynamicCache`. For serving, use the native TurboQuant backend in a supported vLLM installation.

!!! warning "Breaking change after 1.5.0"
    The published 1.5.0 package requires vLLM and registers a CUSTOM backend even for HF users. The unreleased reference wheel removes the dependency, plugin, extra and manual registration API. Its modern Transformers fix also requires the new wheel.

## Choose your workflow

- **Research** — [Run a tiny Llama from a clean wheel](usage/huggingface.md) on CPU with Python 3.12, torch 2.14.0 and Transformers 5.27.1. Compare an uncompressed control with K4/V4 and K4/V3 across prefill and decode. Check the [compatibility matrix](usage/huggingface.md#compatibility-matrix) before changing versions.
- **Serving** — [Migrate from CUSTOM to native vLLM](usage/vllm.md). Check existing environments for stale plugins and choose a vLLM 0.35.0 cache preset. For image changes see [containers](usage/container.md).
- **Historical experiments** — [Use the matching release and dependencies](usage/vllm.md#reproducing-historical-results) in isolation.

## What does 3.76× measure?

At head width 128, the non-fused K4/V4 reference packs a BF16 key and value pair from 512 to 136 bytes. With 64 tokens and one KV head in a single layer, the packed payload occupies 8,704 bytes. The reconstructed tensors stay live too, bringing the total for those buffers to **41,472 bytes**. Peak GPU allocation remains unmeasured.

Read the [memory accounting example](usage/huggingface.md#memory-accounting), [architecture](architecture.md) and [API reference](reference/index.md).
