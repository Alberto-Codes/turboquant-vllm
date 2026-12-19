"""Check the installed reference wheel from outside the checkout."""

from importlib.metadata import PackageNotFoundError, distribution
from importlib.util import find_spec

from packaging.requirements import Requirement

dist = distribution("turboquant-vllm")
assert all(Requirement(req).name.lower() != "vllm" for req in dist.requires or [])
assert "vllm" not in (dist.metadata.get_all("Provides-Extra") or [])
assert not any(ep.group == "vllm.general_plugins" for ep in dist.entry_points)
assert find_spec("turboquant_vllm.vllm") is None
try:
    distribution("vllm")
except PackageNotFoundError:
    pass
else:
    raise AssertionError("vLLM distribution present in HF-only environment")
assert find_spec("vllm") is None
print(f"{dist.name} {dist.version} installed without vLLM")
