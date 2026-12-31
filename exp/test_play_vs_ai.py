"""Offline play device selection, checkpoint compatibility and card catalogue."""
import json
import unittest

from play_vs_ai import ROOT, catalogue, resolve_device, supports_legend


class PlayOptions(unittest.TestCase):
    def test_auto_device(self):
        self.assertEqual(resolve_device("auto", True), "cuda")
        self.assertEqual(resolve_device("auto", False), "cpu")

    def test_explicit_device(self):
        self.assertEqual(resolve_device("cpu", True), "cpu")
        self.assertEqual(resolve_device("cuda", True), "cuda")
        with self.assertRaisesRegex(ValueError, "CUDA is unavailable"):
            resolve_device("cuda", False)

    def test_legend_requires_compatible_hand_head(self):
        self.assertTrue(supports_legend(dict(hand_prediction=True, history_mode="none")))
        self.assertFalse(supports_legend(dict(hand_prediction=True, history_mode="full")))
        self.assertFalse(supports_legend(dict(history_mode="none")))
        self.assertFalse(supports_legend({}))


class ViewerCards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = catalogue()

    def test_basic_hero_power(self):
        name, text, cn, translated = self.cards["CS2_056"]
        self.assertEqual((name, cn), ("Life Tap", "生命分流"))
        self.assertIn("Draw", text)
        self.assertIn("抽一张牌", translated)

    def test_patch_card(self):
        name, text, cn, translated = self.cards["JAIL_509"]
        self.assertEqual((name, cn), ("Godfrey the Betrayer", "背叛者高弗雷"))
        self.assertIn("Overdrawn", text)
        self.assertIn("过量抽取", translated)

    def test_default_mirror_available(self):
        pool = ROOT / "exp/decks/ladder-3722/mix-20261228b/decks.json"
        decks = json.loads(pool.read_text("utf-8"))
        self.assertIn("Harold C'Thun Warlock #1", decks)
