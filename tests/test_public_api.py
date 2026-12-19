"""Tests for the public API surface and HuggingFace path without vLLM."""

import unittest

import torch
from transformers import DynamicCache

import turboquant_vllm as tq

EXPECTED_PUBLIC_API = {
    "TurboQuantMSE",
    "TurboQuantProd",
    "TurboQuantCompressorMSE",
    "TurboQuantCompressorV2",
    "TurboQuantKVCache",
    "CompressedDynamicCache",
    "LloydMaxCodebook",
    "solve_lloyd_max",
}


class TestPublicAPI(unittest.TestCase):
    def test_public_exports_match_expected(self):
        self.assertCountEqual(tq.__all__, EXPECTED_PUBLIC_API)
        namespace = {}
        exec("from turboquant_vllm import *", namespace)
        namespace.pop("__builtins__")
        self.assertEqual(set(namespace), EXPECTED_PUBLIC_API)
        for name in EXPECTED_PUBLIC_API:
            symbol = getattr(tq, name)
            self.assertIs(namespace[name], symbol)
            self.assertTrue(callable(symbol))

    def test_hf_cache_operation(self):
        for wrapper in (tq.CompressedDynamicCache, tq.TurboQuantKVCache):
            with self.subTest(wrapper=wrapper):
                cache = DynamicCache()
                states = torch.randn(1, 1, 2, 128)
                with wrapper(cache, head_dim=128, bits=4):
                    keys, values = cache.update(states, states.clone(), 0)
                    self.assertEqual(cache.get_seq_length(), 2)
                    for tensor in (keys, values):
                        self.assertEqual(tensor.shape, states.shape)
                        self.assertTrue(torch.isfinite(tensor).all())


if __name__ == "__main__":
    unittest.main()
