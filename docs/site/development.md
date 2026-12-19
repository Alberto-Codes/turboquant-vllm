# Development

## Prerequisites

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | >=3.12 | Required by pyproject.toml |
| uv | Latest | Package manager and build tool |
| CUDA GPU | Optional | Required for Triton kernels and GPU tests |

## Setup

```bash
git clone https://github.com/Alberto-Codes/turboquant-vllm.git
cd turboquant-vllm
uv sync --locked
```

## Testing

```bash
# All tests (CPU)
uv run pytest tests/ -v -m "not benchmark and not gpu"

# Unit tests only
uv run pytest -m unit

# GPU tests
uv run pytest -m gpu

# Specific test file
uv run pytest tests/test_per_layer_cosine.py -v
```

## Linting

```bash
uv run ruff check .
uv run ruff format .
uv run ty check
uv run docvet check --all
```

## Building

```bash
uv build
# dist/turboquant_vllm-*.whl
# dist/turboquant_vllm-*.tar.gz
```

## Documentation

```bash
uv sync --extra docs
uv run --extra docs mkdocs serve    # local preview at http://127.0.0.1:8000
uv run --extra docs mkdocs build    # build to site/
```

## Protected pull requests

Changes to `main` go through a pull request. The [main branch rules](https://github.com/Alberto-Codes/turboquant-vllm/rules/14467142) request Copilot review on ready pull requests and require review conversations to be resolved. Keep the history linear. The code scanning and quality rules also apply.

Check all nine required Actions results on the proposed revision.

| Checks | Evidence |
| --- | --- |
| `lint`, `type-check`, `docvet` | Ruff, lock consistency, dependency audit, Python types and docstrings |
| `test (3.12)`, `test (3.13)` | CPU regression suite and coverage |
| `wheel (4.57.6)`, `wheel (5.25.1)`, `wheel (5.27.1)` | [Installed reference](usage/huggingface.md#compatibility-matrix) without vLLM, public exports and model forward passes |
| `analyze` | CodeQL analysis |

Use `uv audit --locked` to check the entire dependency graph locally. If a required check is missing, inspect its workflow and trigger conditions before merging. A passing pull request does not publish the package or the documentation.
