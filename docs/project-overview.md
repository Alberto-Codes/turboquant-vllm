# Project overview

`turboquant-vllm` implements [TurboQuant](https://arxiv.org/abs/2504.19874) components and a Hugging Face `DynamicCache` reference. The package name reflects its history. Native vLLM serving is independent of this library.

## Choosing an experiment

- For a reproducible model check, run [prefill and decode on CPU](site/usage/huggingface.md). Comparing the control and two compressed modes tests model compatibility at specific dependency versions.
- For quantization experiments, use `TurboQuantKVCache` to round-trip K/V through a compressor. Use `CompressedDynamicCache` to inspect stored indices, norms and reconstructed cache storage.
- For a serving deployment, follow the [migration guide](site/usage/vllm.md). It distinguishes the mandatory plugin in 1.5.0 from the unreleased wheel and explains why the native presets differ.

[Payload bytes and retained storage](site/usage/huggingface.md#memory-accounting) answer different questions. A change in payload size alone cannot predict peak VRAM, context capacity or generation speed.

See [architecture](site/architecture.md), [source tree](source-tree-analysis.md), [development](development-guide.md) and [the roadmap](ROADMAP.md). The [archived overview](https://github.com/Alberto-Codes/turboquant-vllm/blob/v1.5.0/docs/project-overview.md) describes earlier experiments.
