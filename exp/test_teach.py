"""The teaching loss (--teach-share) and its worker options."""

import types
import unittest

import torch

from train_autostone import teach_loss, teach_options


class TeachTests(unittest.TestCase):
    def setUp(self):
        self.mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0], [1, 1, 1, 1]], dtype=torch.bool)
        self.logits = torch.tensor([[1., 0, -1, 9], [.5, 0, 9, 9], [0, 0, 0, 1.]], requires_grad=True)
        self.search_q = torch.tensor([[1., 3, -1, 0], [0, 0, 0, 0], [0, 0, 0, 0]])
        self.targets = dict(has_search_q=torch.tensor([True, False, False]), search_q=self.search_q)

    def logp(self):
        return self.logits.masked_fill(~self.mask, -torch.inf).log_softmax(-1).masked_fill(~self.mask, 0)

    def test_value(self):
        loss, share = teach_loss(self.logp(), self.mask, self.targets, torch.arange(3))
        target, policy = torch.tensor([1., 3, -1]).softmax(0), torch.tensor([1., 0, -1]).softmax(0)
        self.assertAlmostEqual(loss.item(), (target * (target / policy).log()).sum().item() / 3, places=6)
        self.assertAlmostEqual(share, 1 / 3)

    def test_gradient_moves_towards_target_and_only_labelled_rows(self):
        teach_loss(self.logp(), self.mask, self.targets, torch.arange(3))[0].backward()
        grad = self.logits.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertLess(grad[0, 1].item(), 0)  # the searched move gets more likely
        self.assertGreater(grad[0, 0].item(), 0)
        self.assertEqual(grad[0, 3].item(), 0)
        self.assertEqual(grad[1:].abs().sum().item(), 0)

    def test_zero_at_the_target_and_without_labels(self):
        self.targets["search_q"] = self.logp().detach()
        self.assertAlmostEqual(teach_loss(self.logp(), self.mask, self.targets, torch.arange(3))[0].item(), 0, places=6)
        self.targets["has_search_q"][:] = False
        self.assertEqual(teach_loss(self.logp(), self.mask, self.targets, torch.arange(3)), (0, 0.0))

    def test_parts_add_up(self):
        whole, _ = teach_loss(self.logp(), self.mask, self.targets, torch.arange(3))
        logp = self.logp()
        parts = [teach_loss(logp[rows], self.mask[rows], self.targets, rows)[0] * len(rows) / 3
                 for rows in (torch.tensor([0]), torch.tensor([1, 2]))]
        self.assertAlmostEqual(whole.item(), sum(parts).item(), places=6)

    def test_options(self):
        self.assertEqual(teach_options(types.SimpleNamespace()), {})
        args = types.SimpleNamespace(teach_share=.05, teach_tau=.02, teach_max_prob=.99, teach_min_gain=.03, teach_opt=["turn_search=32"])
        self.assertEqual(teach_options(args), {"teach_share": .05, "teach_tau": .02, "teach_max_prob": .99, "teach_min_gain": .03,
                                               "teach.turn_search": "32"})


if __name__ == "__main__":
    unittest.main()
