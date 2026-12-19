r"""Benchmark harness for TurboQuant KV cache compression on supported models.

Loads a model via HuggingFace transformers and runs inference with:
1. Baseline: standard DynamicCache (no compression)
2. TurboQuant: accuracy-only or compressed mode

Supports both VLMs (e.g., Molmo2) and text-only models (e.g., Llama,
Mistral). Model type is detected automatically from the config.

Two modes:

- **Accuracy-only** (default): TurboQuantKVCache compresses then
  immediately decompresses. Measures quality impact, no VRAM savings.
- **Compressed** (``--compressed``): CompressedDynamicCache stores uint8
  indices and FP32 norms alongside decompressed attention buffers.

Measures output text diff, peak PyTorch CUDA allocation, time and (in compressed
mode) KV cache compression statistics.

Usage:
    ```bash
    # Text-only model
    python -m turboquant_vllm.benchmark \
        --model mistralai/Mistral-7B-v0.1 --bits 4 \
        --prompt "The capital of France is"

    # VLM with video
    python -m turboquant_vllm.benchmark \
        --model allenai/Molmo2-4B --bits 3 --compressed \
        --video /path/to/clip.mp4
    ```

Requires GPU with sufficient VRAM for the chosen model.

Examples:
    ```python
    from turboquant_vllm.benchmark import run_benchmark
    results = run_benchmark("allenai/Molmo2-4B", "Describe the scene.", bits=3)
    ```

See Also:
    :class:`turboquant_vllm.TurboQuantKVCache`: Accuracy-only cache wrapper.
    :class:`turboquant_vllm.CompressedDynamicCache`: Packed and decoded KV storage.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch


def _get_vram_mb() -> float | None:
    """Get peak PyTorch allocation on the current CUDA device.

    Returns:
        Peak allocation in MiB, or None if CUDA is unavailable.
    """
    if torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / (1024 * 1024)
    return None


def _format_peak(value: float | None) -> str:
    """Format a PyTorch peak or difference in peaks.

    Args:
        value: Allocation in MiB, or None when unavailable.

    Returns:
        Allocation with units or an explicit unmeasured label.
    """
    return f"{value:.1f} MiB" if value is not None else "unmeasured"


def _reset_vram_tracking() -> None:
    """Reset CUDA peak memory tracking for a fresh measurement."""
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.empty_cache()


def load_model(
    model_id: str,
) -> tuple[Any, Any, bool]:
    """Load a supported model and tokenizer/processor from HuggingFace.

    Detects whether the model is a VLM (e.g., Molmo2) or text-only (e.g.,
    Llama, Mistral) and loads the appropriate classes. The config is loaded
    once and reused for model instantiation to avoid redundant Hub calls.
    Reports the peak PyTorch CUDA allocation during loading when available.

    Args:
        model_id: HuggingFace model identifier (e.g., 'allenai/Molmo2-8B').

    Returns:
        Tuple of (model, processor, is_vlm) ready for inference.
    """
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    is_vlm = hasattr(config, "text_config")

    if is_vlm:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        print(f"Loading VLM processor from {model_id}...")
        processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)

        print(f"Loading VLM model from {model_id} (bfloat16)...")
        _reset_vram_tracking()
        model = AutoModelForImageTextToText.from_pretrained(
            model_id,
            config=config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"Loading tokenizer from {model_id}...")
        processor = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

        print(f"Loading model from {model_id} (bfloat16)...")
        _reset_vram_tracking()
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            config=config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )

    model_vram = _get_vram_mb()
    print(f"Model loaded, peak PyTorch CUDA allocation: {_format_peak(model_vram)}")

    return model, processor, is_vlm


def run_inference(
    model: Any,
    processor: Any,
    prompt: str,
    video_path: str | None = None,
    max_new_tokens: int = 256,
    *,
    is_vlm: bool = False,
) -> tuple[str, float | None, float]:
    """Run a single inference pass and measure performance.

    Args:
        model: Loaded HuggingFace model (VLM or text-only).
        processor: Loaded processor (AutoProcessor for VLMs, AutoTokenizer
            for text-only models).
        prompt: Text prompt for the model.
        video_path: Optional path to a video file (VLM only).
        max_new_tokens: Maximum tokens to generate.
        is_vlm: Whether the model is a VLM (True) or text-only (False).

    Returns:
        Tuple of (output_text, vram_peak_mib, elapsed_seconds). The peak is
        None without CUDA. It includes model and transient allocations.
    """
    if is_vlm:
        content = [{"type": "text", "text": prompt}]
        if video_path:
            content.insert(0, {"type": "video", "video": video_path})
        messages = [{"role": "user", "content": content}]
        inputs = processor.apply_chat_template(
            messages,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )
    else:
        inputs = processor(prompt, return_tensors="pt")

    inputs = {
        k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()
    }

    input_len = inputs["input_ids"].shape[-1]
    print(f"  Input tokens: {input_len}")

    # Generate
    _reset_vram_tracking()
    start = time.perf_counter()

    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )

    elapsed = time.perf_counter() - start
    vram_peak = _get_vram_mb()

    # Decode output (skip input tokens)
    generated_ids = output_ids[0, input_len:]
    output_text = processor.decode(generated_ids, skip_special_tokens=True)

    output_len = len(generated_ids)
    tokens_per_sec = output_len / elapsed if elapsed > 0 else 0
    print(
        f"  Output tokens: {output_len}, {tokens_per_sec:.1f} tok/s, "
        f"peak PyTorch CUDA allocation: {_format_peak(vram_peak)}, time: {elapsed:.1f}s"
    )

    return output_text, vram_peak, elapsed


def _detect_model_config(model: Any) -> dict[str, int]:
    """Extract KV cache parameters from a model's config.

    Handles both VLMs (nested ``text_config``) and text-only models
    (params on root config). Falls back to ``hidden_size // num_heads``
    when ``head_dim`` is absent or ``None`` and ``num_attention_heads``
    is positive.

    Args:
        model: A loaded HuggingFace model.

    Returns:
        Dict with head_dim, num_heads, num_kv_heads, num_layers.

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
    num_layers = text_config.num_hidden_layers
    return {
        "head_dim": head_dim,
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "num_layers": num_layers,
    }


def _patch_cache(
    cache_cls: type,
    wrapper_cls: type,
    head_dim: int,
    bits: int,
) -> tuple[Any, list]:
    """Monkey-patch DynamicCache.__init__ to inject a TurboQuant wrapper.

    Args:
        cache_cls: The DynamicCache class to patch.
        wrapper_cls: The wrapper class (TurboQuantKVCache or
            CompressedDynamicCache).
        head_dim: Model head dimension.
        bits: Quantization bits per coordinate.

    Returns:
        Tuple of (original_init, wrappers_list) where wrappers_list
        collects wrapper instances for post-run inspection.
    """
    original_init = cache_cls.__init__
    wrappers: list = []

    def patched_init(self_cache: Any, *args: Any, **kwargs: Any) -> None:
        """Wrap a new DynamicCache with TurboQuant compression.

        Other Parameters:
            **kwargs: Forwarded to the original ``DynamicCache.__init__``.
        """
        original_init(self_cache, *args, **kwargs)
        wrapper = wrapper_cls(self_cache, head_dim=head_dim, bits=bits)
        wrappers.append(wrapper)

    setattr(cache_cls, "__init__", patched_init)  # noqa: B010
    return original_init, wrappers


def run_benchmark(
    model_id: str,
    prompt: str,
    video_path: str | None = None,
    bits: int = 3,
    max_new_tokens: int = 256,
    *,
    compressed: bool = False,
) -> dict:
    """Run baseline vs TurboQuant comparison benchmark.

    Detects model type (VLM or text-only) and runs both baseline and
    TurboQuant inference passes for comparison. Warns if ``video_path``
    is provided for a text-only model.

    Args:
        model_id: HuggingFace model identifier.
        prompt: Text prompt for inference.
        video_path: Optional path to a video file (VLM only).
        bits: TurboQuant bits per coordinate.
        max_new_tokens: Maximum tokens to generate.
        compressed: If True, report packed and retained KV storage with
            CompressedDynamicCache. Otherwise use TurboQuantKVCache.

    Returns:
        Dict with benchmark results including both runs and comparison metrics.
    """
    from transformers import DynamicCache

    from turboquant_vllm.kv_cache import (
        CompressedDynamicCache,
        TurboQuantKVCache,
    )

    model, processor, is_vlm = load_model(model_id)
    if video_path and not is_vlm:
        print("Warning: --video ignored for text-only models")
    model_cfg = _detect_model_config(model)
    head_dim = model_cfg["head_dim"]

    print(
        f"Model config: {model_cfg['num_layers']} layers, "
        f"{model_cfg['num_heads']} heads, "
        f"{model_cfg['num_kv_heads']} KV heads, head_dim={head_dim}"
    )

    results: dict = {
        "vram_peak_scope": "PyTorch peak allocation on the current CUDA device, including model",
        "model_id": model_id,
        "bits": bits,
        "mode": "compressed" if compressed else "accuracy_only",
        **model_cfg,
        "prompt": prompt,
        "video_path": video_path,
    }

    # --- Baseline run (no compression) ---
    print("\n=== BASELINE (no compression) ===")
    baseline_text, baseline_vram, baseline_time = run_inference(
        model, processor, prompt, video_path, max_new_tokens, is_vlm=is_vlm
    )
    results["baseline"] = {
        "output_text": baseline_text,
        "vram_peak_mib": baseline_vram,
        "elapsed_s": baseline_time,
    }

    # --- TurboQuant run ---
    wrapper_cls = CompressedDynamicCache if compressed else TurboQuantKVCache
    mode_label = "COMPRESSED" if compressed else "ACCURACY-ONLY"
    print(f"\n=== TURBOQUANT TQ{bits} K+V ({mode_label}) ===")

    original_init, wrappers = _patch_cache(DynamicCache, wrapper_cls, head_dim, bits)

    try:
        tq_text, tq_vram, tq_time = run_inference(
            model, processor, prompt, video_path, max_new_tokens, is_vlm=is_vlm
        )
    finally:
        setattr(DynamicCache, "__init__", original_init)  # noqa: B010

    tq_results: dict[str, Any] = {
        "output_text": tq_text,
        "vram_peak_mib": tq_vram,
        "elapsed_s": tq_time,
    }

    # Report compression stats if using CompressedDynamicCache
    if compressed and wrappers:
        stats = wrappers[-1].compression_stats()
        tq_results["compression_stats"] = stats
        if stats:
            ratio = stats["payload_ratio"]
            print(
                f"  Packed KV payload: {stats['packed_bytes']} bytes vs "
                f"{stats['baseline_bytes']} bytes at 16 bits (compressed layers only)"
            )
            print("  Payload ratio:", f"{ratio}x" if ratio is not None else "undefined")
            print(f"  Retained KV storage: {stats['retained_bytes']} bytes")
            print("  Padded serving slot: not applicable to the HF cache")
    elif compressed:
        print("  No wrapped cache observed. KV storage unmeasured.")

    results["turboquant"] = tq_results

    # --- Comparison ---
    texts_match = baseline_text.strip() == tq_text.strip()
    time_ratio = tq_time / baseline_time if baseline_time > 0 else 0
    vram_delta = (
        round(baseline_vram - tq_vram, 1)
        if baseline_vram is not None and tq_vram is not None
        else None
    )

    results["comparison"] = {
        "texts_identical": texts_match,
        "time_ratio": round(time_ratio, 3),
        "vram_delta_mib": vram_delta,
        "baseline_text_preview": baseline_text[:200],
        "turboquant_text_preview": tq_text[:200],
    }

    print("\n=== COMPARISON ===")
    print(f"  Texts identical: {texts_match}")
    print(f"  Time ratio (TQ/baseline): {time_ratio:.2f}x")
    print(f"  Peak CUDA allocation delta (baseline - TQ): {_format_peak(vram_delta)}")
    if not texts_match:
        print(f"  Baseline: {baseline_text[:100]}...")
        print(f"  TQ{bits}:     {tq_text[:100]}...")

    return results


def main() -> None:
    """CLI entry point for the benchmark harness.

    Supports VLMs (e.g., Molmo2) and text-only models (e.g., Llama, Mistral).
    Unmeasured CUDA peaks and deltas are represented by JSON null.
    """
    parser = argparse.ArgumentParser(
        description="Benchmark TurboQuant KV cache compression on supported models"
    )
    parser.add_argument(
        "--model",
        default="allenai/Molmo2-8B",
        help="HuggingFace model ID (default: allenai/Molmo2-8B)",
    )
    parser.add_argument(
        "--prompt",
        default="Describe what you see in detail.",
        help="Text prompt for inference",
    )
    parser.add_argument(
        "--video",
        default=None,
        help="Path to video file (optional — text-only if omitted)",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=3,
        help="TurboQuant bits per coordinate (default: 3)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Maximum tokens to generate (default: 256)",
    )
    parser.add_argument(
        "--compressed",
        action="store_true",
        default=False,
        help="Report packed payload and retained KV storage (default: accuracy-only mode)",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Path to save JSON results (default: stdout)",
    )

    args = parser.parse_args()

    results = run_benchmark(
        model_id=args.model,
        prompt=args.prompt,
        video_path=args.video,
        bits=args.bits,
        max_new_tokens=args.max_new_tokens,
        compressed=args.compressed,
    )

    output_json = json.dumps(results, indent=2, default=str)

    if args.output:
        Path(args.output).write_text(output_json)
        print(f"\nResults saved to {args.output}")
    else:
        print(f"\n{output_json}")


if __name__ == "__main__":
    main()
