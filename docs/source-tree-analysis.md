# Source tree

| Path | Purpose |
| --- | --- |
| [Package root](../src/turboquant_vllm/__init__.py) | Eight declared public symbols |
| [Codebook](../src/turboquant_vllm/lloyd_max.py) and [quantizer](../src/turboquant_vllm/quantizer.py) | Scalar quantization, rotation and inner-product estimation |
| [Compressors](../src/turboquant_vllm/compressors.py) | Tensor shape handling and compression |
| [Cache](../src/turboquant_vllm/kv_cache.py) | Hugging Face wrappers, lifecycle and storage counters |
| [Triton](../src/turboquant_vllm/triton/) | Separate GPU experiments |
| [Verify](../src/turboquant_vllm/verify.py) and [benchmark](../src/turboquant_vllm/benchmark.py) | Model and performance tools |
| [CPU reference](../scripts/hf_reference.py) | Prefill and decode with a tiny Llama |
| [Tests](../tests/) and [CI](../.github/workflows/ci.yml) | Validation |
| [Site](site/) and [reference generator](../scripts/gen_ref_pages.py) | Handwritten guides and generated API pages |
| [Experiment logs](../experiments/logs/) | Historical results |

The [1.5.0 source tree](https://github.com/Alberto-Codes/turboquant-vllm/tree/v1.5.0/src/turboquant_vllm/vllm) included a serving plugin. See the [migration guide](site/usage/vllm.md) for its removal.
