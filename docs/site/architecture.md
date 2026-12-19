# Architecture

The public package exposes eight cache, compression and quantization symbols. The Hugging Face integration operates on an individual cache. It installs no process-wide serving backend. [Native vLLM](usage/vllm.md) uses its own configuration, cache layout and kernels.

## Reference data flow

```mermaid
flowchart TD
    LM["Lloyd–Max codebook"] --> Q["Rotation and scalar quantization"]
    Q --> C["Tensor compressors"]
    C --> A["TurboQuantKVCache"]
    C --> B["CompressedDynamicCache"]
    A --> D["Original cache update with reconstructed tensors"]
    B --> E["Index and norm buffers"]
    E --> F["Incremental reconstruction"]
    F --> G["Full-length K and V for ordinary attention"]
```

The wrappers save and replace methods on the supplied cache. A context manager restores the original methods even on exceptional exit. Pass the underlying cache into the model. The [version matrix](usage/huggingface.md#compatibility-matrix) shows how Llama calls the cache across Transformers versions.

## What gets stored

The standard compressed path normalizes each vector, rotates it with a seeded orthogonal matrix and looks up Lloyd–Max indices. Keys and values use separate bit widths and the MSE compressor. Each four-bit pair shares a byte. Each three-bit index consumes a full byte. Both formats store FP32 norms.

Ordinary attention needs reconstructed tensors. On each update the reference decodes the new indices, applies the inverse rotation and scales by the norms. It retains the accumulated reconstruction alongside the compressed buffers. Any bypassed layers can also retain ordinary cache storage. The [memory example](usage/huggingface.md#memory-accounting) counts aliases once.

The package also contains separate inner-product estimators and experimental Triton kernels. CPU prefill and decode do not establish correctness or speed for those paths.
