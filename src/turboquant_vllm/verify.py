"""Verify TurboQuant compression quality on a specific model and environment.

Runs a 128-token random Gaussian prefill through CompressedDynamicCache and
reports per-layer cosine similarity vs uncompressed DynamicCache. Outputs
PASS/FAIL against a configurable threshold (default 0.99, compression quality tier).

Gated HuggingFace models (e.g. Llama-3.2) are supported via the ``HF_TOKEN``
environment variable, which is passed to all ``from_pretrained`` calls.

Validated model families (Molmo2, Mistral, Llama, Qwen2.5, Phi, Gemma 2, Gemma 3,
Gemma 4) report ``"validation": "VALIDATED"`` in the output; unvalidated models
report ``"UNVALIDATED"`` as a warning.

Models with shared KV cache layers (e.g., Gemma 4 with ``num_kv_shared_layers``)
are handled by iterating only over unique cache layers.

Usage:
    ```bash
    # Human-readable summary to stdout
    python -m turboquant_vllm.verify --model allenai/Molmo2-4B --bits 4

    # JSON to stdout, human summary to stderr (pipe-friendly)
    python -m turboquant_vllm.verify --model mistralai/Mistral-7B-v0.1 --bits 4 --json
    ```

Examples:
    ```python
    from turboquant_vllm.verify import main

    main(["--model", "allenai/Molmo2-4B", "--bits", "4", "--json"])
    ```

See Also:
    :mod:`turboquant_vllm.benchmark`: Full inference benchmark harness.
    :class:`turboquant_vllm.CompressedDynamicCache`: Compressed cache wrapper.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

# model_type (from config.model_type) -> display name
# Only models validated by the project are listed here.
# Llama and Mistral are added by stories 2.3 and 2.4 respectively.
VALIDATED_MODELS: dict[str, str] = {
    "molmo2": "Molmo2",
    "mistral": "Mistral",
    "llama": "Llama",
    "qwen2": "Qwen2.5",
    "phi3": "Phi",
    "gemma2": "Gemma 2",
    "gemma3": "Gemma 3",
    "gemma4": "Gemma 4",
}

COMPRESSION_QUALITY_THRESHOLD = (
    0.99  # compression quality tier (compressed vs uncompressed)
)


def _detect_model_config(model: Any) -> dict[str, Any]:
    """Extract KV cache parameters from a model's config.

    Handles both VLMs (``text_config`` wrapper) and text-only models.
    Falls back to ``hidden_size // num_heads`` when ``head_dim`` is
    absent or ``None`` and ``num_attention_heads`` is positive.

    For heterogeneous architectures (Gemma 4), also returns
    ``global_head_dim``, ``global_kv_heads``, and ``layer_types``.

    Args:
        model: A loaded HuggingFace model.

    Returns:
        Dict with head_dim, global_head_dim, num_heads, num_kv_heads,
        global_kv_heads, layer_types, num_layers, and
        num_kv_shared_layers.

    Raises:
        ValueError: If ``head_dim`` is explicit but non-positive, or if
            ``num_attention_heads`` is 0 with no explicit ``head_dim``.
    """
    config = model.config
    # Molmo2 wraps a text config inside the main config
    text_config = getattr(config, "text_config", config)
    hidden_size = text_config.hidden_size
    num_heads = text_config.num_attention_heads
    raw_head_dim = getattr(text_config, "head_dim", None)
    if raw_head_dim is not None:
        if raw_head_dim <= 0:
            msg = f"Model config has head_dim={raw_head_dim}; head_dim must be positive"
            raise ValueError(msg)
        head_dim = raw_head_dim
    elif num_heads == 0:
        msg = (
            "Model config has num_attention_heads=0 and no explicit head_dim; "
            "cannot compute head_dim"
        )
        raise ValueError(msg)
    else:
        head_dim = hidden_size // num_heads
    num_kv_heads = getattr(text_config, "num_key_value_heads", num_heads)
    global_head_dim = getattr(text_config, "global_head_dim", None)
    global_kv_heads = getattr(text_config, "num_global_key_value_heads", None)
    layer_types = getattr(text_config, "layer_types", None)
    num_layers = text_config.num_hidden_layers
    num_kv_shared_layers = getattr(text_config, "num_kv_shared_layers", 0) or 0
    return {
        "head_dim": head_dim,
        "global_head_dim": global_head_dim,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "global_kv_heads": global_kv_heads,
        "layer_types": layer_types,
        "num_layers": num_layers,
        "num_kv_shared_layers": num_kv_shared_layers,
    }


def _run_verification(
    model_id: str,
    bits: int,
    threshold: float,
    *,
    k_bits: int | None = None,
    v_bits: int | None = None,
) -> dict[str, Any]:
    """Run the verification protocol and return a result dict.

    Loads the model, runs a 128-token random Gaussian prefill through both
    uncompressed and compressed caches, and computes per-layer cosine
    similarity. For heterogeneous architectures (Gemma 4: d=256/512),
    generates per-layer tensors with the correct head_dim from
    ``layer_types``. Caches are created with
    ``DynamicCache(config=text_config)`` for SWA-aware layer instantiation
    (Gemma models). Models with shared KV cache layers
    (``num_kv_shared_layers``) iterate only over unique cache layers.
    Uses seeded generators to produce identical tensors for both caches
    without retaining all per-layer tensors in memory. Reads ``HF_TOKEN``
    from the environment and passes it to all ``from_pretrained`` calls
    so that gated repositories work without ``huggingface-cli login``.

    Args:
        model_id: HuggingFace model identifier.
        bits: Quantization bits per coordinate (2–5).
        threshold: Minimum cosine similarity for PASS.
        k_bits: Key quantization bits (2–5; overrides ``bits`` for keys).
        v_bits: Value quantization bits (2–5; overrides ``bits`` for values).

    Returns:
        Dict with model, bits, k_bits, v_bits, status, validation,
        threshold, per_layer_cosine, min_cosine, and versions fields.

    Raises:
        ValueError: If ``num_kv_shared_layers >= num_hidden_layers``,
            leaving zero unique cache layers to verify.
        RuntimeError: If cache layers are missing keys or values after
            population, including layers without dense K/V tensors.
    """
    from importlib.metadata import version

    import torch
    from transformers import AutoConfig, DynamicCache

    from turboquant_vllm.kv_cache import CompressedDynamicCache

    # Load config first (cheap, no GPU memory)
    token = os.environ.get("HF_TOKEN")
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True, token=token)
    model_type = config.model_type

    # Determine validation status
    if model_type in VALIDATED_MODELS:
        validation = "VALIDATED"
        family_name = VALIDATED_MODELS[model_type]
    else:
        validation = "UNVALIDATED"
        family_name = None

    # Detect loader class from config
    is_vlm = hasattr(config, "text_config")
    if is_vlm:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            token=token,
        )
    else:
        from transformers import AutoModelForCausalLM

        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
            token=token,
        )

    model_cfg = _detect_model_config(model)
    head_dim = model_cfg["head_dim"]
    num_kv_heads = model_cfg["num_kv_heads"]
    num_layers = model_cfg["num_layers"]
    num_kv_shared = model_cfg["num_kv_shared_layers"]
    num_cache_layers = num_layers - num_kv_shared
    if num_cache_layers <= 0:
        msg = (
            f"Model has {num_layers} layers and {num_kv_shared} shared KV "
            f"layers, leaving {num_cache_layers} unique cache layers. "
            f"Check model config for invalid num_kv_shared_layers."
        )
        raise ValueError(msg)
    device = next(model.parameters()).device
    text_config = getattr(config, "text_config", config)

    # 128-token random Gaussian prefill.
    # Heterogeneous models (Gemma 4) have different head_dim/kv_heads per
    # layer type, so we generate per-layer tensors when layer_types is set.
    seq_len = 128
    global_head_dim = model_cfg["global_head_dim"]
    global_kv_heads = model_cfg["global_kv_heads"]
    layer_types = model_cfg["layer_types"]

    def _make_fake(
        layer_idx: int, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ld = head_dim
        lh = num_kv_heads
        if layer_types and layer_idx < len(layer_types):
            if "full" in layer_types[layer_idx]:
                ld = global_head_dim or head_dim
                lh = global_kv_heads or num_kv_heads
        shape = (1, lh, seq_len, ld)
        k = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)
        v = torch.randn(shape, dtype=torch.bfloat16, device=device, generator=generator)
        return k, v

    # Uncompressed reference cache — use text_config so DynamicCache sees
    # layer_types and num_kv_shared_layers for models like Gemma 4.
    # Use a seeded generator so tensors can be regenerated identically
    # for the compressed cache without retaining all of them in memory.
    rng = torch.Generator(device=device).manual_seed(42)
    ref_cache = DynamicCache(config=text_config)
    for layer_idx in range(num_cache_layers):
        fk, fv = _make_fake(layer_idx, generator=rng)
        ref_cache.update(fk, fv, layer_idx)

    # Resolve per-component bits
    resolved_k = k_bits if k_bits is not None else bits
    resolved_v = v_bits if v_bits is not None else bits

    # Compressed cache via context manager
    compressed_cache = DynamicCache(config=text_config)
    with CompressedDynamicCache(
        compressed_cache,
        head_dim=head_dim,
        bits=bits,
        k_bits=k_bits,
        v_bits=v_bits,
        model_config=text_config,
    ):
        rng_comp = torch.Generator(device=device).manual_seed(42)
        for layer_idx in range(num_cache_layers):
            fk, fv = _make_fake(layer_idx, generator=rng_comp)
            compressed_cache.update(fk, fv, layer_idx)

        # Compute per-layer cosine similarity
        per_layer_cosine: list[float] = []
        for layer_idx in range(num_cache_layers):
            ref_layer = ref_cache.layers[layer_idx]
            comp_layer = compressed_cache.layers[layer_idx]

            ref_k = getattr(ref_layer, "keys", None)
            ref_v = getattr(ref_layer, "values", None)
            if ref_k is None or ref_v is None:
                raise RuntimeError(
                    f"Reference cache missing keys/values for layer {layer_idx}"
                )

            comp_k = getattr(comp_layer, "keys", None)
            comp_v = getattr(comp_layer, "values", None)
            if comp_k is None or comp_v is None:
                raise RuntimeError(
                    f"Compressed cache missing keys/values for layer {layer_idx}"
                )

            k_cos = torch.nn.functional.cosine_similarity(
                ref_k.flatten().float(), comp_k.flatten().float(), dim=0
            ).item()
            v_cos = torch.nn.functional.cosine_similarity(
                ref_v.flatten().float(), comp_v.flatten().float(), dim=0
            ).item()
            per_layer_cosine.append(min(k_cos, v_cos))

    min_cosine = min(per_layer_cosine)
    status = "PASS" if min_cosine >= threshold else "FAIL"

    versions = {
        "turboquant_vllm": version("turboquant-vllm"),
        "transformers": version("transformers"),
        "torch": version("torch"),
    }

    result: dict[str, Any] = {
        "model": model_id,
        "bits": bits,
        "k_bits": resolved_k,
        "v_bits": resolved_v,
        "status": status,
        "validation": validation,
        "threshold": threshold,
        "per_layer_cosine": per_layer_cosine,
        "min_cosine": min_cosine,
        "versions": versions,
    }
    if family_name is not None:
        result["family_name"] = family_name

    return result


def _format_human_summary(result: dict[str, Any]) -> str:
    """Format a human-readable verification summary.

    Displays asymmetric K/V bits when ``k_bits != v_bits``.

    Args:
        result: Result dict from _run_verification.

    Returns:
        Multi-line human-readable summary string.
    """
    lines = []
    lines.append(f"Model: {result['model']}")
    if result["k_bits"] != result["v_bits"]:
        lines.append(f"K bits: {result['k_bits']}, V bits: {result['v_bits']}")
    else:
        lines.append(f"Bits: {result['bits']}")
    lines.append(f"Validation: {result['validation']}")
    if "family_name" in result:
        lines.append(f"Family: {result['family_name']}")

    per_layer = result["per_layer_cosine"]
    num_layers = len(per_layer)
    if num_layers <= 8:
        for i, cos in enumerate(per_layer):
            lines.append(f"  Layer {i}: {cos:.6f}")
    else:
        for i in range(3):
            lines.append(f"  Layer {i}: {per_layer[i]:.6f}")
        lines.append(f"  ... ({num_layers - 6} more layers)")
        for i in range(num_layers - 3, num_layers):
            lines.append(f"  Layer {i}: {per_layer[i]:.6f}")

    lines.append(f"Min cosine: {result['min_cosine']:.6f}")
    lines.append(f"Threshold: {result['threshold']}")
    lines.append(f"Result: {result['status']}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    """CLI entry point for the verify command.

    Parses ``--model``, ``--bits`` (or ``--k-bits`` and ``--v-bits`` together),
    ``--threshold`` (default 0.99), and ``--json`` flags, runs verification,
    and exits 0 (PASS) or 1 (FAIL).  ``--k-bits`` and ``--v-bits`` must be
    used together; ``--bits`` cannot be combined with per-component flags.

    Args:
        argv: Command-line arguments. Uses sys.argv[1:] if None.
    """
    parser = argparse.ArgumentParser(
        description="Verify TurboQuant compression quality on a model"
    )
    parser.add_argument(
        "--model",
        required=True,
        help="HuggingFace model ID (e.g., allenai/Molmo2-4B)",
    )
    parser.add_argument(
        "--bits",
        type=int,
        choices=[2, 3, 4, 5],
        default=None,
        help="Quantization bits per coordinate (shorthand for --k-bits and --v-bits)",
    )
    parser.add_argument(
        "--k-bits",
        type=int,
        choices=[2, 3, 4, 5],
        default=None,
        help="Key quantization bits (overrides --bits for keys)",
    )
    parser.add_argument(
        "--v-bits",
        type=int,
        choices=[2, 3, 4, 5],
        default=None,
        help="Value quantization bits (overrides --bits for values)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=COMPRESSION_QUALITY_THRESHOLD,
        help=f"Minimum cosine similarity for PASS (default: {COMPRESSION_QUALITY_THRESHOLD})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        dest="json_output",
        help="Output JSON to stdout (human summary to stderr)",
    )

    args = parser.parse_args(argv)

    # Validate argument combinations
    if args.bits is not None and (args.k_bits is not None or args.v_bits is not None):
        parser.error("--bits cannot be used with --k-bits or --v-bits")
    if args.bits is None and args.k_bits is None and args.v_bits is None:
        parser.error("Specify --bits or --k-bits/--v-bits")
    if (args.k_bits is None) != (args.v_bits is None):
        parser.error("--k-bits and --v-bits must be used together")

    result = _run_verification(
        args.model,
        args.bits if args.bits is not None else args.k_bits,
        args.threshold,
        k_bits=args.k_bits,
        v_bits=args.v_bits,
    )
    human_summary = _format_human_summary(result)

    if args.json_output:
        # JSON to stdout, human to stderr
        print(json.dumps(result, indent=2), file=sys.stdout)
        print(human_summary, file=sys.stderr)
    else:
        # Human-readable to stdout only
        print(human_summary, file=sys.stdout)

    sys.exit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
