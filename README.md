[![PyPI](https://img.shields.io/pypi/v/turboquant-vllm)](https://pypi.org/project/turboquant-vllm/)
[![Python](https://img.shields.io/pypi/pyversions/turboquant-vllm)](https://pypi.org/project/turboquant-vllm/)
[![License](https://img.shields.io/pypi/l/turboquant-vllm)](https://github.com/Alberto-Codes/turboquant-vllm/blob/main/LICENSE)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![docs vetted](https://img.shields.io/badge/docs%20vetted-docvet-purple)](https://github.com/Alberto-Codes/docvet)

# turboquant-vllm

A [TurboQuant](https://arxiv.org/abs/2504.19874) reference for Hugging Face `DynamicCache`. Compare key and value quantization using a real model forward pass, then inspect the payload and the tensors still in memory.

- **Research** — run the CPU example below. It needs no model downloads or vLLM installation.
- **Serving** — use native TurboQuant in a supported vLLM setup. The [migration guide](https://alberto-codes.github.io/turboquant-vllm/usage/vllm/) covers vLLM 0.35.0 presets, stale plugin detection and historical environments.

> **Breaking change after 1.5.0** — The published 1.5.0 package requires vLLM and registers a CUSTOM backend. This unreleased reference wheel removes the dependency, the `[vllm]` extra, automatic registration and the `turboquant_vllm.vllm` module. Use the wheel built below for the modern Transformers fix. See [the discovery failure](https://github.com/Alberto-Codes/turboquant-vllm/issues/93) and [the model regression](https://github.com/Alberto-Codes/turboquant-vllm/issues/94).

## Run prefill and decode on CPU

From a [source checkout](https://github.com/Alberto-Codes/turboquant-vllm) with uv on Linux, build a wheel and run the example outside the source tree.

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

The [example](https://github.com/Alberto-Codes/turboquant-vllm/blob/main/scripts/hf_reference.py) runs a tiny randomly initialized Llama in BF16. The control, K4/V4 and K4/V3 runs should all produce finite logits as the cache grows from 63 to 64 tokens. This checks dense cache integration. Evaluate quality, other architectures and GPU behavior separately.

See the [compatibility matrix](https://alberto-codes.github.io/turboquant-vllm/usage/huggingface/#compatibility-matrix) for the 5.25.1 and 4.57.6 controls and their forward arguments.

## Interpret the memory numbers

With one KV head, width 128 and 64 tokens in one layer, a BF16 cache stores 32,768 bytes. The non-fused K4/V4 reference packs indices and FP32 norms into 8,704 bytes, a **3.76× payload ratio**. It also retains the reconstructed tensors, bringing those buffers to **41,472 bytes**. Peak GPU allocation is unknown in this CPU example.

[Memory accounting](https://alberto-codes.github.io/turboquant-vllm/usage/huggingface/#memory-accounting) explains why three-bit values can cost more bytes than four-bit values. The historical CUSTOM plugin and native vLLM use different slot layouts. [Historical serving measurements](https://alberto-codes.github.io/turboquant-vllm/usage/vllm/#reproducing-historical-results) apply only to the documented hardware, versions and workload.

## Documentation

- [Architecture](https://alberto-codes.github.io/turboquant-vllm/architecture/)
- [API reference](https://alberto-codes.github.io/turboquant-vllm/reference/)
- [Development guide](https://alberto-codes.github.io/turboquant-vllm/development/)
- [Roadmap](https://github.com/Alberto-Codes/turboquant-vllm/blob/main/docs/ROADMAP.md)

## Citation

```bibtex
@misc{zandieh2025turboquant,
  title={TurboQuant: Online Vector Quantization with Near-optimal Distortion Rate},
  author={Zandieh, Amir and Daliri, Majid and Hadian, Majid and Mirrokni, Vahab},
  year={2025},
  eprint={2504.19874},
  archivePrefix={arXiv}
}
```

## License

[Apache 2.0](https://github.com/Alberto-Codes/turboquant-vllm/blob/main/LICENSE)
