# Documentation

The unreleased wheel provides the Hugging Face cache reference. Published 1.5.0 still requires vLLM and registers CUSTOM. Keep serving environments separate from old experiments.

## Start here

- [Hugging Face quick start and compatibility matrix](site/usage/huggingface.md) — install the wheel and compare BF16, K4/V4 and K4/V3 on a tiny CPU Llama.
- [Migrate to native vLLM](site/usage/vllm.md) — identify stale hooks, choose a native 0.35.0 preset or reproduce a historical release.
- [Container migration](site/usage/container.md) — remove legacy image layers and launcher overrides.
- [Memory accounting](site/usage/huggingface.md#memory-accounting) — compare packed payloads, retained storage and measured allocation.

## Library and development

- [Project overview](project-overview.md)
- [Architecture](site/architecture.md)
- [Source tree](source-tree-analysis.md)
- [Development guide](development-guide.md)
- [Roadmap and historical experiments](ROADMAP.md)
- [Experiment logs](../experiments/logs/) — measurements apply only to the versions, hardware and workloads recorded in each log.

## Research Documents

- [TurboQuant Paper Analysis](./research/technical-google-turboquant-research-2026-03-25.md) -- Core algorithm deep dive (arXiv 2504.19874)
- [Fused Triton Kernel Research](./research/technical-fused-turboquant-triton-kernel-research-2026-03-25.md) -- Q@K^T kernel design
- [Flash Attention Fusion Research](./research/technical-flash-attention-fusion-turboquant-kv-cache-research-2026-03-26.md) -- FA + TQ4 fusion strategy
- [Triton FA Tutorial Deep Dive](./research/technical-triton-flash-attention-tutorial-deep-dive-2026-03-26.md) -- Triton Flash Attention implementation guide
