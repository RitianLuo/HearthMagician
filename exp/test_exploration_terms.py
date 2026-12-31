"""Entropy coefficients per kind of decision and the zero-avoiding term KL(uniform || policy) of the PPO loss."""
import math
import sys
import unittest
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import test_ppo_ddp as helpers
import train_autostone as ta


def decisions():
    """act_info [N, A, 5] = (type, source, target, position, Choose One) and mask of five decisions."""
    rows = [
        # a spell with three targets, an attack with two, a minion, End Turn
        [(0, 4, 7, -1, 0), (0, 4, 8, -1, 0), (0, 4, 9, -1, 0), (1, 5, 8, -1, 0), (1, 5, 9, -1, 0), (0, 6, -1, 2, 0), (5, -1, -1, -1, 0)],
        # a Choose One card: mode 1 without a target, mode 2 with two; another card; End Turn
        [(0, 3, -1, 1, 1), (0, 3, 8, 1, 2), (0, 3, 9, 1, 2), (0, 6, -1, 1, 0), (5, -1, -1, -1, 0)],
        [(4, -1, 13, -1, -1), (4, -1, 14, -1, -1), (4, -1, 15, -1, -1)],
        [(11, 4, -1, -1, 0), (11, 4, -1, -1, 1)],
        [(5, -1, -1, -1, 0), (0, 0, -1, 0, 0)],
    ]
    width = max(map(len, rows))
    info = torch.zeros(len(rows), width, 5, dtype=torch.long)
    mask = torch.zeros(len(rows), width, dtype=torch.bool)
    for i, row in enumerate(rows):
        info[i, :len(row)], mask[i, :len(row)] = torch.tensor(row), True
    return info, mask


def by_hand(info, mask, probs):
    """The same quantities one decision at a time."""
    out = []
    for row, legal, p in zip(info.tolist(), mask.tolist(), probs.tolist()):
        row = [tuple(a) for a, ok in zip(row, legal) if ok]
        groups, cards = defaultdict(list), defaultdict(lambda: defaultdict(float))
        for i, (kind, source, target, _, mode) in enumerate(row):
            groups[(kind, source, mode, i if kind == 4 else None)].append(i)
            if kind == 0:
                cards[source][mode] += p[i]
        reference = [0.] * len(row)
        for members in groups.values():
            for i in members:
                reference[i] = 1 / len(groups) / len(members)
        entropy = -sum(q * math.log(q) for q in p[:len(row)])
        kl = sum(u * math.log(u / q) for u, q in zip(reference, p))
        mode_entropy = mode_kl = share = 0.
        for modes in cards.values():
            if len(modes) > 1:
                card = sum(modes.values())
                share += card
                mode_entropy -= sum(q * math.log(q / card) for q in modes.values())
                mode_kl += card * sum(math.log(card / q / len(modes)) for q in modes.values()) / len(modes)
        out.append((reference, entropy, kl, mode_entropy, mode_kl, share))
    return out


class ExplorationTermsTest(unittest.TestCase):
    def setUp(self):
        self.info, self.mask = decisions()
        self.logits = (torch.randn(self.mask.shape, generator=torch.Generator().manual_seed(2)) * 3).requires_grad_()

    def logp(self, logits=None):
        logits = self.logits if logits is None else logits
        return ta.policy_log_probs(logits.masked_fill(~self.mask, -torch.inf), self.mask)

    def test_terms_match_a_plain_computation(self):
        logp = self.logp()
        reference = ta.choice_uniform(self.info, self.mask)
        kl = ta.uniform_kl(logp, self.info, self.mask)
        mode_entropy, mode_kl, share = ta.choose_one_terms(logp, self.info, self.mask)
        coefs = [[.01, .03, .05, .07], [.0005, .003, .004, .006]]
        gain, parts = ta.exploration_terms(logp, self.info, self.mask, coefs)
        expected = by_hand(self.info, self.mask, logp.exp())
        for i, (ref, entropy, kl_, mode_h, mode_k, card) in enumerate(expected):
            torch.testing.assert_close(reference[i, :len(ref)], torch.tensor(ref))
            self.assertEqual(reference[i, len(ref):].abs().sum().item(), 0)
            self.assertAlmostEqual(kl[i].item(), kl_, places=4)
            self.assertAlmostEqual(mode_entropy[i].item(), mode_h, places=4)
            self.assertAlmostEqual(mode_kl[i].item(), mode_k, places=4)
            self.assertAlmostEqual(share[i].item(), card, places=5)
            kind = {2: 1, 3: 2}.get(i, 0)
            want = coefs[0][kind] * entropy - coefs[1][kind] * kl_ + (kind == 0) * (.06 * mode_h - .0055 * mode_k)
            self.assertAlmostEqual(gain[i].item(), want, places=5)
        self.assertGreater(share[1].item(), 0)
        metrics = dict(zip(ta.EXPLORATION_PARTS, parts.tolist()))
        ta.finish_exploration_metrics(metrics)
        self.assertAlmostEqual(metrics["entropy_mull"], expected[3][1], places=4)
        self.assertAlmostEqual(metrics["entropy_choice"], expected[2][1], places=4)
        self.assertAlmostEqual(metrics["entropy_play"], sum(expected[i][1] for i in (0, 1, 4)) / 3, places=4)
        self.assertAlmostEqual(metrics["entropy_mode"], expected[1][3] / expected[1][5], places=4)
        self.assertAlmostEqual(metrics["uniform_kl_mull"], expected[3][2], places=4)

    def test_the_term_lifts_an_action_that_is_practically_impossible(self):
        with torch.no_grad():
            self.logits[3, 0] = 60.
            self.logits[3, 1] = 0.
        logp = self.logp()
        grad, = torch.autograd.grad(ta.uniform_kl(logp, self.info, self.mask).sum(), self.logits, retain_graph=True)
        torch.testing.assert_close(grad, (logp.exp() * self.mask - ta.choice_uniform(self.info, self.mask)).detach(),
                                   atol=1e-6, rtol=1e-5)
        self.assertAlmostEqual(grad[3, 1].item(), -.5, places=5)
        entropy, = torch.autograd.grad(-(logp.exp() * self.mask * logp).sum(), self.logits)
        self.assertLess(abs(entropy[3, 1].item()), 1e-20)

    def test_mode_terms_leave_the_choice_of_the_card_alone(self):
        for term in ta.choose_one_terms(self.logp(), self.info, self.mask)[:2]:
            grad, = torch.autograd.grad(term.sum(), self.logits, retain_graph=True)
            self.assertGreater(grad[1, :3].abs().max().item(), 1e-4)
            self.assertAlmostEqual(grad[1, :3].sum().item(), 0, places=6)
            self.assertEqual(grad[[0, 2, 3, 4]].abs().max().item(), 0)
            self.assertAlmostEqual(grad[1, 3:].abs().max().item(), 0, places=6)

    def test_certain_policies_stay_finite(self):
        logits = (self.logits.detach() * 60).requires_grad_()
        gain, parts = ta.exploration_terms(self.logp(logits), self.info, self.mask, [[.01, .03, .03, .03], [.0005, .003, .003, .003]])
        gain.sum().backward()
        self.assertTrue(torch.isfinite(gain).all() and torch.isfinite(parts).all() and torch.isfinite(logits.grad).all())
        self.assertLess(logits.grad.abs().max().item(), .1)

    def test_coefficients(self):
        args = helpers.ppo_args()
        self.assertIsNone(ta.exploration_coefs(args))
        args.entropy_coef_mull = args.entropy_coef
        self.assertIsNone(ta.exploration_coefs(args))
        args.uniform_kl_coef, args.uniform_kl_coef_mull, args.entropy_coef_choice = .0005, .003, .03
        self.assertEqual(ta.exploration_coefs(args), [[.01, .03, .01, .03], [.0005, .0005, .003, .0005]])
        args.entropy_coef_mode, args.uniform_kl_coef_mode = .02, .01
        self.assertEqual(ta.exploration_coefs(args), [[.01, .03, .01, .02], [.0005, .0005, .003, .01]])
        args.uniform_kl_boost = (4., 281, 291)
        for iteration, factor in ((None, 1), (270, 4), (281, 4), (286, 2), (291, 1), (300, 1)):
            entropy, kl = ta.exploration_coefs(args, iteration)
            self.assertEqual(entropy, [.01, .03, .01, .02])
            for got, base in zip(kl, (.0005, .0005, .003, .01)):
                self.assertAlmostEqual(got, factor * base)

    def update(self, pieces=1, **options):
        args = helpers.ppo_args()
        for key, value in options.items():
            setattr(args, key, value)
        games = helpers.synthetic_games()
        for step in games[0]["Steps"][:2]:  # two mulligan answers, two open choices, one Choose One card
            step["Actions"] = [dict(a, ActionType=11, ChooseOne=i) for i, a in enumerate(step["Actions"])]
        for step in games[1]["Steps"][:2]:
            step["Actions"] = [dict(a, ActionType=4) for a in step["Actions"]]
        games[1]["Steps"][3]["Actions"] = [dict(a, ActionType=0, SourceTokenIdx=0, ChooseOne=i + 1)
                                           for i, a in enumerate(games[1]["Steps"][3]["Actions"])]
        def spread(*config, build=ta.AutoStoneNet):  # a fresh policy is uniform, where all these terms are flat
            model = build(*config)
            with torch.no_grad():
                for name, value in model.named_parameters():
                    if name.startswith("pol_head"):
                        value.add_(torch.randn_like(value))
            return model

        with patch.object(ta, "AutoStoneNet", spread):
            return helpers.accumulated_gradients(args, games, pieces)

    def test_neutral_options_change_nothing(self):
        plain, before, _ = self.update()
        same, after, _ = self.update(uniform_kl_coef=1e-30)  # takes the new path with the old coefficients
        self.assertEqual(plain.keys(), same.keys())
        for key, value in plain.items():
            torch.testing.assert_close(same[key], value, rtol=1e-5, atol=1e-8, msg=key)
        self.assertNotIn("_n_mull", before)
        self.assertAlmostEqual(before["entropy"], after["entropy"], places=6)

    def test_boost_reaches_the_update_and_ends(self):
        terms = dict(uniform_kl_coef_mull=.3, uniform_kl_boost=(4., 281, 291))
        plain, _, _ = self.update(uniform_kl_coef_mull=.3)
        strong, _, _ = self.update(uniform_kl_coef_mull=1.2)
        first, _, _ = self.update(_iteration=281, **terms)
        last, _, _ = self.update(_iteration=291, **terms)
        self.assertTrue(any((plain[k] - v).abs().max() > 1e-4 for k, v in strong.items()))
        for key, value in plain.items():
            torch.testing.assert_close(first[key], strong[key], rtol=1e-4, atol=1e-7, msg=key)
            torch.testing.assert_close(last[key], value, rtol=1e-4, atol=1e-7, msg=key)

    def test_step_in_parts_matches_the_whole_step(self):
        options = dict(entropy_coef_mull=.3, entropy_coef_choice=.2, uniform_kl_coef=.05, uniform_kl_coef_mull=.3,
                       uniform_kl_coef_choice=.1)
        plain, _, _ = self.update()
        expected, whole, _ = self.update(**options)
        self.assertTrue(any((plain[k] - v).abs().max() > 1e-4 for k, v in expected.items()))
        grads, metrics, _ = self.update(3, **options)
        for key, value in expected.items():
            torch.testing.assert_close(grads[key], value, rtol=1e-4, atol=1e-6, msg=key)
        for result in (whole, metrics):
            ta.finish_exploration_metrics(result)
        for key in ("entropy", "entropy_mull", "entropy_choice", "entropy_play", "entropy_mode", "uniform_kl_play"):
            self.assertAlmostEqual(metrics[key], whole[key], places=4, msg=key)
            self.assertGreater(whole[key], 0 if key != "uniform_kl_play" else -1)


if __name__ == "__main__":
    unittest.main()
