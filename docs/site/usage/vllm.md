# Migrating from CUSTOM

**Choose a fresh environment for each workflow.** For serving, vLLM 0.35.0 provides its own TurboQuant backend. For research, use the [Hugging Face wheel example](huggingface.md). Use an old release only to reproduce the corresponding experiment.

The published `turboquant-vllm==1.5.0` requires vLLM and advertises `tq4_backend` even without the extra. The **unreleased reference wheel** removes that dependency, the `[vllm]` extra, the entry point and the `turboquant_vllm.vllm` module, including `register_tq4_backend()`. Remove those imports and registration calls from launchers. The distribution and top-level Python import keep their names.

## Check an existing installation

Run this with the Python interpreter used by the server. It reads metadata without importing the plugin.

```bash
python - <<'PY'
from importlib.metadata import entry_points
for ep in entry_points(group="vllm.general_plugins", name="tq4_backend"):
    print(ep.dist.name, ep.dist.version, ep.value)
PY
```

No output is expected in a clean environment. A line ending in `turboquant_vllm.vllm:register_tq4_backend` identifies the old hook. Even a passing dependency check can miss these failures.

| Symptom | Evidence |
| --- | --- |
| Import of `FullAttentionSpec` fails during plugin loading | [1.5.0 with vLLM 0.35.0](https://github.com/Alberto-Codes/turboquant-vllm/issues/93) |
| `TQ4FullAttentionSpec` rejects `tq_slot_size` | [Reported on an earlier vLLM development build](https://github.com/vllm-project/vllm/issues/41403) |

If either occurs, rebuild the serving environment without this package. Removing `CUSTOM` from the command alone leaves the hook discoverable. For a shared environment, rehearse the change in a disposable copy first. Replace 1.5.0 there with the new local wheel using `uv pip install --reinstall-package turboquant-vllm /path/to/wheel.whl`, then run `uv pip check` and repeat the metadata check in a fresh process. The previously installed vLLM and its dependencies can remain. If the hook persists, check the launcher’s interpreter, editable installations and inherited site packages. Restart workers only after verifying the replacement environment.

## Native serving with vLLM 0.35.0

On a supported Linux host, start in an empty directory with uv. Check the native CLI and preset without starting a server.

```bash
uv venv --python 3.12 .venv
. .venv/bin/activate
uv pip install vllm==0.35.0 torch==2.14.0 transformers==5.25.1
uv pip check
vllm serve --help=all | grep -F turboquant_4bit_nc
python - <<'PY'
from vllm.model_executor.layers.quantization.turboquant.config import TurboQuantConfig
preset = TurboQuantConfig.from_cache_dtype("turboquant_4bit_nc", 128)
print(preset.slot_size_aligned)
PY
```

Expect the CLI to list `turboquant_4bit_nc` and the preset to report **134** bytes. Repeat the metadata check above. These checks cover discovery and configuration only. GPU inference, quality and available context need separate tests with your model and hardware.

For a supported deployment, remove `--attention-backend CUSTOM` and the legacy `TQ4_K_BITS` and `TQ4_V_BITS` settings. Select a native preset by cache dtype. This launch example requires a real model path and has **not** been run as part of the CPU checks.

```bash
vllm serve /path/to/supported-model --kv-cache-dtype turboquant_4bit_nc
```

See the [container migration checklist](container.md) for image and service changes.

## Choosing a layout

The [vLLM 0.35.0 configuration](https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/model_executor/layers/quantization/turboquant/config.py) also defines `turboquant_k8v4` (FP8 keys), `turboquant_k3v4_nc` and `turboquant_3bit_nc`. The suffix `nc` enables key norm correction. There is no native K4/V3 preset in this version.

The following sizes cover one **key and value pair**, per token and KV head, at width 128 on a compressed layer.

| Implementation | Keys | Values | Bytes |
| --- | --- | --- | ---: |
| HF K4/V3 | 64 index + 4 norm | 128 index + 4 norm | 200 |
| Native `turboquant_k3v4_nc` | 48 index + 2 norm | 64 index + 4 scale and zero | 118 |
| HF K4/V4 | 64 index + 4 norm | 64 index + 4 norm | 136 |
| Native `turboquant_4bit_nc` | 64 index + 2 norm | 64 index + 4 scale and zero | 134 |

The HF reference rotates and Lloyd–Max quantizes both tensors. Its three-bit values use a full byte per index. Native K3/V4 reduces the **key** width and packs three-bit indices. Both native rows use Hadamard rotation and Lloyd–Max keys with uniform value quantization. Even equal bit widths produce incompatible data. The [1.5.0 CUSTOM backend](https://github.com/Alberto-Codes/turboquant-vllm/blob/v1.5.0/src/turboquant_vllm/vllm/tq4_backend.py#L92-L125) additionally padded a 136-byte K4/V4 payload to a **256-byte slot**. Discard old cached pages when switching implementations.

Layer exclusions, padding and [retained tensors](huggingface.md#memory-accounting) affect totals. A slot calculation cannot predict peak VRAM.

## Reproducing historical results

Keep archived environments separate from serving. Match the experiment’s commit, dependencies, model and workload. The [1.5.0 instructions](https://github.com/Alberto-Codes/turboquant-vllm/blob/v1.5.0/docs/site/usage/vllm.md) and [lockfile](https://github.com/Alberto-Codes/turboquant-vllm/blob/v1.5.0/uv.lock) describe the former plugin with vLLM 0.19.0, torch 2.10.0 and Transformers 4.57.6. Several experiments predate those pins.

For example, [experiment 029](https://github.com/Alberto-Codes/turboquant-vllm/blob/v1.5.0/experiments/logs/experiment-029-vllm-serving-benchmarks.md) used **1.3.0 CUSTOM K4/V4** with vLLM 0.18.0 on an RTX 4090. At saturation with 200 Llama-8B prompts, median output throughput was 967 tokens/s versus 1,042 for the isolated FP16 KV baseline. Neither the HF example nor native vLLM was the subject of that measurement.
