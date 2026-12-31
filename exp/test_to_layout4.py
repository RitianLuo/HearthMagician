import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import torch

import to_layout4
import to_layout5
import to_layout6
import to_layout7
import train_autostone as ta


class Layout4Test(unittest.TestCase):
    def config(self, layout, width):
        return ta.AutoConfig(sem_dim=16, emb_dim=16, d_model=32, n_heads=4, ffn_dim=32, history_layers=1, state_layers=1,
                             policy_hidden=16, value_hidden=16, feature_layout=layout, tok_attr_dim=width)

    def test_widths_go_with_layouts(self):
        for layout, width in ((1, 44), (3, 48), (4, 56)):
            self.config(layout, width)
        for layout, width in ((3, 56), (4, 48), (4, 44)):
            with self.assertRaises(ValueError):
                self.config(layout, width)

    def test_converted_model_starts_equal_and_can_learn(self):
        torch.manual_seed(3)
        old = ta.AutoStoneNet(12, self.config(3, 48)).eval()
        stored = dict(config=ta.asdict(old.config), vocab={}, state_dict=old.state_dict())
        made = to_layout4.convert(stored)
        self.assertEqual((made["config"]["feature_layout"], made["config"]["tok_attr_dim"]), (4, 56))
        new = ta.AutoStoneNet(12, ta.model_config(made["config"])).eval()
        new.load_state_dict(made["state_dict"])
        attrs = torch.randn(2, 5, 56)
        torch.testing.assert_close(new.zone_attr_proj(attrs), old.zone_attr_proj(attrs[..., :48]), rtol=0, atol=1e-6)
        new.zone_attr_proj(attrs).pow(2).sum().backward()
        self.assertTrue((new.zone_attr_proj.weight.grad[:, 48:] != 0).any())
        with self.assertRaises(ValueError):
            to_layout4.convert(made)

    def test_optimizer_state(self):
        def step(model):
            optimizer = ta.online_optimizer(model, 1e-3)
            for p in model.parameters():
                p.grad = torch.ones_like(p)
            optimizer.step()
            return optimizer
        old = ta.AutoStoneNet(12, self.config(3, 48))
        saved = dict(version=1, optimizer=step(old).state_dict(), iteration=5)
        made = to_layout4.convert(saved)
        new = ta.AutoStoneNet(12, self.config(4, 56))
        optimizer = ta.online_optimizer(new, 1e-3)
        ta.restore_online_optimizer(optimizer, made["optimizer"], new)
        entry = optimizer.state[new.zone_attr_proj.weight]
        self.assertEqual(tuple(entry["exp_avg"].shape), (16, 56))
        self.assertTrue((entry["exp_avg"][:, 48:] == 0).all() and (entry["exp_avg"][:, :48] != 0).all())
        optimizer.step()

    def test_files(self):
        with TemporaryDirectory() as tmp:
            old = ta.AutoStoneNet(12, self.config(3, 48))
            path = Path(tmp, "old.pt")
            ta.save_checkpoint(path, old, {str(i): i for i in range(1, 12)}, iteration=7)
            torch.save(to_layout4.convert(torch.load(path, weights_only=False)), Path(tmp, "new.pt"))
            model, vocab = ta.load_checkpoint(Path(tmp, "new.pt"), "cpu")
            self.assertEqual((model.config.feature_layout, len(vocab)), (4, 11))
            self.assertEqual(ta.checkpoint_feature_layout(Path(tmp, "new.pt")), 4)

    def test_layout5_changes_only_the_label_and_the_rules(self):
        with TemporaryDirectory() as tmp:
            old, new = Path(tmp, "old.pt"), Path(tmp, "new.pt")
            net = ta.AutoStoneNet(12, self.config(4, 56))
            ta.save_checkpoint(old, net, {str(i): i for i in range(1, 12)}, iteration=7, feature_vocab={"x": 1})
            made = to_layout5.convert(torch.load(old, weights_only=False))
            torch.save(made, new)
            model, _ = ta.load_checkpoint(new, "cpu")
            self.assertEqual((model.config.feature_layout, model.config.tok_attr_dim), (5, 56))
            for name, value in net.state_dict().items():
                torch.testing.assert_close(model.state_dict()[name], value, rtol=0, atol=0)
            self.assertEqual((ta.checkpoint_rules(str(old))["placement_rule"], ta.checkpoint_rules(str(new))["placement_rule"]), (1, 4))
            with self.assertRaises(ValueError):
                to_layout5.convert(made)
            last = to_layout6.convert(made)
            torch.save(last, Path(tmp, "six.pt"))
            six, _ = ta.load_checkpoint(Path(tmp, "six.pt"), "cpu")
            self.assertEqual((six.config.feature_layout, six.config.tok_attr_dim), (6, 56))
            for name, value in net.state_dict().items():
                torch.testing.assert_close(six.state_dict()[name], value, rtol=0, atol=0)
            self.assertEqual(ta.checkpoint_rules(str(Path(tmp, "six.pt")))["placement_rule"], 4)
            for wrong in (last, torch.load(old, weights_only=False)):
                with self.assertRaises(ValueError):
                    to_layout6.convert(wrong)
            seven = to_layout7.convert(last)
            torch.save(seven, Path(tmp, "seven.pt"))
            loaded, _ = ta.load_checkpoint(Path(tmp, "seven.pt"), "cpu")
            self.assertEqual((loaded.config.feature_layout, loaded.config.tok_attr_dim), (7, 56))
            for name, value in net.state_dict().items():
                torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)
            self.assertEqual(ta.checkpoint_rules(str(Path(tmp, "seven.pt")))["placement_rule"], 4)
            for wrong in (made, seven):
                with self.assertRaises(ValueError):
                    to_layout7.convert(wrong)


if __name__ == "__main__":
    unittest.main()
