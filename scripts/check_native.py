"""Compare discovery and CUDA backend selection with vLLM 0.35.0 installed.

Run in fresh processes before and after installing the reference wheel.
This exercises selection only. No model, cache allocation or inference.
"""

from importlib.metadata import entry_points

import torch
from vllm.platforms import current_platform
from vllm.plugins import load_general_plugins
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.attention.selector import AttentionSelectorConfig

plugins = sorted(
    (ep.name, ep.value) for ep in entry_points(group="vllm.general_plugins")
)
assert all(name != "tq4_backend" for name, _ in plugins)
load_general_plugins()
print("General plugins", plugins)
for dtype in ("auto", "turboquant_4bit_nc"):
    config = AttentionSelectorConfig(128, torch.bfloat16, dtype, 16)
    selected = current_platform.get_attn_backend_cls(None, config)
    print(dtype, selected)
    if dtype == "turboquant_4bit_nc":
        assert selected == AttentionBackendEnum.TURBOQUANT.get_path()
