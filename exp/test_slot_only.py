"""ppo --slot-only on made-up decisions: the head learns the slot that wins, and equal shares give the full entropy."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from slot_only import next_rate, resumed_rate, slot_only_update, slot_own_update, slot_shares  # noqa: E402
from train_autostone import SlotHead  # noqa: E402


class SlotOnly(unittest.TestCase):
    def test_learns_the_better_slot(self):
        torch.manual_seed(0)
        n, d, h = 4096, 32, 16
        head = SlotHead(d, h)
        model = SimpleNamespace(slot_head=head)
        valid = torch.arange(7)[None] < torch.randint(1, 5, (n, 1))
        bodies = torch.randn(n, 7, d)
        offered = torch.arange(8)[None] <= valid.sum(1)[:, None]
        data = dict(card=torch.randn(n, d), context=torch.randn(n, h), bodies=bodies, places=torch.arange(7).repeat(n, 1),
                    valid=valid, offered=offered, rule=valid.sum(1))
        everything = torch.arange(n)
        optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)
        args = SimpleNamespace(seed=1, slot_batch=512, slot_epochs=20, slot_kl=.05, slot_entropy_coef=.01, slot_kl_coef=.003,
                               slot_clip_grad=1., clip=.2)
        for _ in range(12):  # slot 0 wins, everything else loses
            with torch.no_grad():
                data["share"] = slot_shares(head, data, everything)
            self.assertTrue(torch.allclose(data["share"].exp().sum(1), torch.ones(n), atol=1e-4))
            data["taken"] = torch.multinomial(data["share"].exp(), 1).squeeze(1)
            data["advantage"] = (data["taken"] == 0).float() + .5 * torch.randn(n)
            before = data["share"][:, 0].exp().mean().item()
            log = slot_only_update(model, optimizer, data, args)
        self.assertLess(before, 1)
        self.assertGreater(slot_shares(head, data, everything)[:, 0].exp().mean().item(), .85)
        self.assertGreater(log[-1]["slot_uniform_kl"], 0)

    def test_own_update_beside_ppo(self):
        """Training the rest in between changes neither the result nor the head's Adam moments."""
        threads = torch.get_num_threads()
        torch.set_num_threads(1)  # several threads add up in changing order
        self.addCleanup(torch.set_num_threads, threads)
        torch.manual_seed(0)
        n, d, h = 512, 32, 16
        valid = torch.arange(7)[None] < torch.randint(1, 5, (n, 1))
        data = dict(card=torch.randn(n, d), context=torch.randn(n, h), bodies=torch.randn(n, 7, d), places=torch.arange(7).repeat(n, 1),
                    valid=valid, offered=torch.arange(8)[None] <= valid.sum(1)[:, None], rule=valid.sum(1),
                    advantage=torch.randn(n))
        args = SimpleNamespace(seed=1, slot_batch=128, slot_epochs=3, slot_kl=1., slot_entropy_coef=.01, slot_kl_coef=0.,
                               slot_clip_grad=1., clip=.2)
        results = []
        for beside in (False, False, True):
            torch.manual_seed(5)
            model = torch.nn.Module()
            model.slot_head, model.rest = SlotHead(d, h, rule_bonus=0.), torch.nn.Linear(3, 1)
            optimizer = torch.optim.AdamW([dict(params=list(model.rest.parameters())), dict(params=list(model.slot_head.parameters()), slots=True)], lr=1e-3)
            for _ in range(2):
                with torch.no_grad():
                    data["share"] = slot_shares(model.slot_head, data, torch.arange(n))
                data["taken"] = torch.zeros(n, dtype=torch.long)
                if not beside:
                    slot_only_update(model, optimizer, data, args)
                    continue
                played = [p.clone() for p in model.slot_head.parameters()]
                log, finish = slot_own_update(model, optimizer, data, args)
                rest = model.rest.weight.clone()
                loss = model.rest(torch.ones(2, 3)).sum() + slot_shares(model.slot_head, data, torch.arange(n))[:, 0].sum()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(played, model.slot_head.parameters())))
                self.assertFalse(torch.equal(rest, model.rest.weight))
                finish()
                self.assertIn("own_slot_entropy", log)
                self.assertEqual({group["lr"] for group in optimizer.param_groups}, {1e-3})
            results.append([p.clone() for p in model.slot_head.parameters()] +
                           [optimizer.state[p]["exp_avg"] for p in model.slot_head.parameters()])
        for other in results[1:]:
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(results[0], other)))

    def test_halves_the_rate(self):
        self.assertEqual([next_rate(10., 5., 5), next_rate(10., 4., 5), next_rate(1.5, 2., 5), next_rate(1., 2., 5)], [10., 5., 1., 1.])
        log = Path(tempfile.mkdtemp()) / "ppo-log.jsonl"
        self.assertEqual(resumed_rate(10., log, 5), 10.)
        log.write_text('{"iteration": 1}\n')
        self.assertEqual(resumed_rate(10., log, 5), 10.)
        log.write_text('{"iteration": 1, "slot_next_lr_mult": 5.0}\n')
        self.assertEqual([resumed_rate(10., log, 5), resumed_rate(4., log, 5), resumed_rate(10., log, 0)], [5., 4., 10.])


if __name__ == "__main__":
    unittest.main()
