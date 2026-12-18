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

    def test_five_tabs_click_to_run_inputs_and_primary_actions(self):
        self.assertEqual(
            [tab.label for tab in self.app.tabs],
            ["Overview", "Shrink it yourself", "See the damage", "Will it fit my device?", "Evidence"],
        )
        self.assertFalse(self.app.button(key="compare_methods").disabled)
        self.assertFalse(self.app.button(key="analyze_damage").disabled)
        self.assertEqual(
            self.app.multiselect(key="dial_methods").value,
            ["Original", "Smaller numbers - 4-bit", "Pruning - 75%"],
        )
        self.assertEqual(
            self.app.selectbox(key="compare_run").options,
            ["Run 1", "Run 2"],
        )
        self.assertFalse(any('<article class="method-card">' in str(element.value) for element in self.app.markdown))

    def test_preset_compare_click_renders_three_methods(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        app.selectbox(key="compare_prompt_preset").select("The river flows").run()
        app.button(key="compare_methods").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["compare_result"]["outputs"]), 3)
        rendered = "\n".join(str(element.value) for element in app.markdown)
        self.assertEqual(rendered.count('class="method-card"'), 3)
        self.assertIn("Matches the original for the first", rendered)
        self.assertIn("word-match", rendered)

    def test_close_custom_prompt_selects_river_run(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        app.radio(key="compare_prompt_mode").set_value("Write your own").run()
        app.text_input(key="compare_prompt_custom").set_value("the river runs").run()
        captions = "\n".join(str(element.value) for element in app.caption)
        self.assertIn("Closest recorded prompt: 'The river flows' (match", captions)
        app.button(key="compare_methods").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["compare_result"]["prompt"], "The river flows")
        rendered = "\n".join(str(element.value) for element in app.markdown)
        self.assertEqual(rendered.count('class="method-card"'), 3)

    def test_unmatched_custom_prompt_shows_suggestions_without_cards(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        app.radio(key="compare_prompt_mode").set_value("Write your own").run()
        app.text_input(key="compare_prompt_custom").set_value("zzqxv plmokn rrrttt").run()
        captions = "\n".join(str(element.value) for element in app.caption)
        self.assertIn("No close recorded prompt", captions)
        app.button(key="compare_methods").click().run()
        self.assertFalse(app.exception)
        self.assertIsNone(app.session_state["compare_result"])
        rendered = "\n".join(str(element.value) for element in app.markdown)
        self.assertNotIn('<article class="method-card">', rendered)
        prompts = set(self.app.selectbox(key="compare_prompt_preset").options)
        self.assertEqual(sum(button.label in prompts for button in app.button), 8)

    def test_prompt_suggestion_fills_custom_input(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        app.radio(key="compare_prompt_mode").set_value("Write your own").run()
        app.text_input(key="compare_prompt_custom").set_value("zzqxv plmokn rrrttt").run()
        app.button(key="compare_prompt_suggestion_2").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.text_input(key="compare_prompt_custom").value, "The river flows")
        captions = "\n".join(str(element.value) for element in app.caption)
        self.assertIn("Closest recorded prompt: 'The river flows'", captions)

    def test_damage_click_renders_recorded_tiles_diff_and_layer_chart(self):
        for method, expected_title in (
            ("gptq_int4", "Layer fragility — GPTQ INT4"),
            ("sparsegpt_75", "Layer fragility — recorded for 4-bit"),
        ):
            with self.subTest(method=method):
                app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
                app.selectbox(key="damage_method").select(method).run()
                app.button(key="analyze_damage").click().run()
                self.assertFalse(app.exception)
                self.assertEqual(app.session_state["damage_result"]["prompt"], "The history of the city")
                self.assertEqual(len(app.metric), 4)
                metric_labels = [element.label for element in app.metric]
                self.assertIn("Same answer", metric_labels)
                self.assertIn("Next-word top-5 accuracy change", metric_labels)
                self.assertIn("Size saved", metric_labels)
                rendered = "\n".join(str(element.value) for element in app.markdown)
                self.assertIn(expected_title, rendered)
                self.assertIn("completion-compare", rendered)
                self.assertIn("word-change", rendered)
                self.assertTrue(any("words changed" in str(element.value) for element in app.markdown))


if __name__ == "__main__":
    unittest.main()
