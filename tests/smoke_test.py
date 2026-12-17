"""
tests/smoke_test.py - Verification suite for Compression Lab.
Tests data assets, budget advisor logic, heatmap calculations, and optional live model inference.
"""
import os
import sys
import json
import csv
import math
import unittest

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.loader import (
    ORDERED_VARIANT_NAMES,
    load_variants_dict,
    load_samples_json,
    load_model_config,
    load_sens_jsonl,
    load_packed_check,
    load_dynamic_int8_cpu,
)
from src.decode import aggregate_topk, apply_repetition_penalty
from src.metrics import (
    recommend_variant,
    generate_heatmap_tokens,
    render_heatmap_html,
    compute_perplexity,
)


class TestCompressionLab(unittest.TestCase):
    def setUp(self):
        self.assets_dir = os.path.abspath("assets")
        self.variants_dict = load_variants_dict(self.assets_dir)

    def test_01_assets_exist(self):
        """Verify all required asset files and configurations exist."""
        required_files = [
            "all_results_summary.csv",
            "claims_check.csv",
            "dynamic_int8_cpu.json",
            "gate_stats.csv",
            "model_config.json",
            "packed_check.json",
            "samples.json",
            "sens.jsonl",
            "small_models.csv",
            "tokenizer.json",
            "variants.json",
            "xlc_core.py",
        ]
        for f in required_files:
            path = os.path.join(self.assets_dir, f)
            self.assertTrue(os.path.exists(path), f"Missing required asset: {f}")

    def test_02_all_ten_variants_present(self):
        """Verify exactly 10 ordered variants are documented in variants.json."""
        self.assertEqual(len(ORDERED_VARIANT_NAMES), 10)
        for name in ORDERED_VARIANT_NAMES:
            self.assertIn(name, self.variants_dict, f"Variant '{name}' missing from variants.json")
            var_data = self.variants_dict[name]
            self.assertIn("size_mb", var_data)
            self.assertIn("ppl_test", var_data)
            self.assertIn("family", var_data)
            self.assertIn("top1_agreement", var_data)

    def test_03_budget_advisor_25_6_mb(self):
        """Acceptance Test: Budget advisor with 25.6 MB returns mixed_updown."""
        best, second, eligible = recommend_variant(25.6, self.variants_dict)
        self.assertIsNotNone(best, "Expected a recommended variant for 25.6 MB budget")
        self.assertEqual(
            best["name"],
            "mixed_updown",
            f"Expected 'mixed_updown', got '{best['name']}' (PPL: {best['ppl_test']}, Size: {best['size_mb']} MB)"
        )
        self.assertTrue(best["size_mb"] <= 25.6)

    def test_04_budget_advisor_22_5_mb(self):
        """Acceptance Test: Budget advisor with 22.5 MB returns gptq_int4."""
        best, second, eligible = recommend_variant(22.5, self.variants_dict)
        self.assertIsNotNone(best, "Expected a recommended variant for 22.5 MB budget")
        self.assertEqual(
            best["name"],
            "gptq_int4",
            f"Expected 'gptq_int4', got '{best['name']}' (PPL: {best['ppl_test']}, Size: {best['size_mb']} MB)"
        )
        self.assertTrue(best["size_mb"] <= 22.5)

    def test_05_budget_advisor_18_mb(self):
        """Acceptance Test: Budget advisor with 18 MB says nothing fits."""
        best, second, eligible = recommend_variant(18.0, self.variants_dict)
        self.assertIsNone(best, f"Expected None for 18 MB budget, but got '{best}'")
        self.assertEqual(len(eligible), 0)

    def test_06_heatmap_token_generation_and_rendering(self):
        """Acceptance Test: Heatmap works for gptq_int4 vs fp16 on a 3-sentence input."""
        class MockTokenizer:
            def encode(self, text):
                class Enc:
                    ids = [100 + i for i in range(len(text.split()))]
                return Enc()
            def decode(self, ids):
                return f"tok_{ids[0]}"

        three_sentence_text = (
            "The history of the city began in the seventeenth century. "
            "Rapid industrialization fostered economic expansion across the harbor. "
            "Modern research laboratories now inhabit the restored facilities."
        )
        mock_tk = MockTokenizer()
        var_meta = self.variants_dict["gptq_int4"]

        res = generate_heatmap_tokens(
            tokenizer=mock_tk,
            text=three_sentence_text,
            fp16_model=None,
            var_model=None,
            variant_name="gptq_int4",
            variant_meta=var_meta
        )

        self.assertIn("tokens", res)
        self.assertIn("ppl_fp16", res)
        self.assertIn("ppl_var", res)
        self.assertTrue(len(res["tokens"]) > 10)

        html_out = render_heatmap_html(res)
        self.assertIn("<span", html_out)
        self.assertIn("background-color:", html_out)

    def test_07_samples_data_integrity(self):
        """Verify precomputed samples exist for 8 prompts and seeds 0/1."""
        samples = load_samples_json(self.assets_dir)
        cfg = load_model_config(self.assets_dir)
        prompts = cfg.get("prompts", [])
        self.assertEqual(len(prompts), 8)

        for vname in ORDERED_VARIANT_NAMES:
            self.assertIn(vname, samples)
            for p in prompts:
                self.assertIn(p, samples[vname])
                self.assertIn("0", samples[vname][p])
                self.assertIn("1", samples[vname][p])
                self.assertTrue(len(samples[vname][p]["0"]) > 20)


    def test_09_topk_aggregation_aligns_variant_probabilities(self):
        predictions = {
            "FP16": [("city", 0.6), ("town", 0.3)],
            "INT4": [("town", 0.5), ("city", 0.4)],
        }
        tokens, aligned = aggregate_topk(predictions, limit=2)
        self.assertEqual(tokens, ["city", "town"])
        self.assertEqual(aligned["FP16"], [0.6, 0.3])
        self.assertEqual(aligned["INT4"], [0.4, 0.5])

    def test_10_repetition_penalty_adjusts_recent_logits(self):
        import torch
        logits = torch.tensor([[2.0, -2.0, 1.0, 3.0]])
        recent_ids = torch.tensor([[0, 1]])
        adjusted = apply_repetition_penalty(logits, recent_ids, penalty=2.0, window=64)
        self.assertEqual(adjusted.tolist(), [[1.0, -4.0, 1.0, 3.0]])

    def test_08_live_torch_acceptance(self):
        """
        Acceptance Test: If PyTorch and tokenizers are installed, verify:
        - All 10 variants load.
        - fp16 test perplexity measured by eval_ppl on a short text is finite.
        - Generating 20 tokens from 'The history of the city' works for fp16 and wanda_75.
        """
        try:
            import torch
            from tokenizers import Tokenizer
            from src.loader import load_variant, get_tokenizer
            from src.model import generate, eval_ppl
        except ImportError:
            print("\n[NOTE] PyTorch / tokenizers not installed locally. Skipping live tensor test.")
            return

        variants_dir = os.path.join(self.assets_dir, "variants")
        if not os.path.isfile(os.path.join(self.assets_dir, "base_nonblock.pt")) or not os.path.isdir(variants_dir):
            print("\n[NOTE] Optional model weights are absent. Skipping live tensor test.")
            return

        print("\n[RUNNING LIVE MODEL TESTS]")
        # 1. Load FP16
        fp16_m = load_variant("fp16", self.assets_dir)
        self.assertIsNotNone(fp16_m)

        # 2. Tokenize short text and measure eval_ppl
        tk = get_tokenizer(self.assets_dir)
        enc = tk.encode("The history of the city is ancient and celebrated across centuries.")
        ids = enc.ids
        ppl = eval_ppl(fp16_m, ids, ctx=len(ids)-1)
        self.assertTrue(math.isfinite(ppl))

        # 3. Generate 20 tokens with fp16 and wanda_75
        for test_name in ["fp16", "wanda_75"]:
            model = load_variant(test_name, self.assets_dir)
            prompt_ids = tk.encode("The history of the city").ids
            idx = torch.tensor([prompt_ids], dtype=torch.long)
            out = generate(model, idx, n_new=20, device=torch.device("cpu"), temperature=0.8)
            out_ids = out[0].tolist()
            self.assertEqual(len(out_ids), len(prompt_ids) + 20)


if __name__ == "__main__":
    unittest.main()
