import json
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest
from src.loader import ORDERED_VARIANT_NAMES


ROOT = Path(__file__).resolve().parents[1]


class TestUIData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.variants = json.loads((ROOT / "assets" / "variants.json").read_text(encoding="utf-8"))
        cls.app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        if cls.app.exception:
            raise AssertionError([str(error) for error in cls.app.exception])

    def test_hero_cards_match_variants_json(self):
        fp16 = self.variants["fp16"]
        mixed = self.variants["mixed_updown"]
        smallest = min(self.variants.values(), key=lambda variant: variant["size_mb"])
        reduction = (1 - mixed["size_mb"] / fp16["size_mb"]) * 100
        ppl_change = (mixed["ppl_test"] / fp16["ppl_test"] - 1) * 100
        expected_values = [
            f">{reduction:.1f}%</div>",
            f">{ppl_change:+.2f}%</div>",
            f">{smallest['size_mb']:.2f} MB</div>",
        ]
        rendered = "\n".join(str(getattr(element, "value", "")) for element in self.app.markdown)
        for expected in expected_values:
            self.assertIn(expected, rendered)

    def test_device_preset_below_embedding_floor_shows_no_fit(self):
        self.app.button(key="budget_preset_8").click().run()
        self.assertTrue(any(
            "No variant fits" in str(getattr(element, "value", ""))
            and "12.67 MB" in str(getattr(element, "value", ""))
            for element in self.app.markdown
        ))

    def test_all_ordered_variants_are_in_variants_json(self):
        self.assertEqual(len(ORDERED_VARIANT_NAMES), 10)
        self.assertTrue(all(name in self.variants for name in ORDERED_VARIANT_NAMES))

    def test_weightless_demo_has_five_tabs_and_disables_live_predictions(self):
        self.assertEqual(
            [tab.label for tab in self.app.tabs],
            ["Overview", "Shrink it yourself", "See the damage", "Will it fit my device?", "Evidence"],
        )
        self.assertTrue(self.app.button(key="compare_next_words").disabled)
        notices = [str(element.value) for element in self.app.info]
        self.assertTrue(any("no prompt-specific probabilities" in notice for notice in notices))
        self.assertTrue(any("no local checkpoints or recorded token-by-token results" in notice for notice in notices))


if __name__ == "__main__":
    unittest.main()
