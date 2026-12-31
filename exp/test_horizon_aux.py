"""Small CPU-only PPO checks, no engine or rollout services."""
from pathlib import Path
import random
import socket
import tempfile
import unittest

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

import train_autostone as ta
from test_ppo_ddp import FLAT, gradient_worker, ppo_args, synthetic_games, update_gradients


G = (0.6, 0.8, 0.95)
CFG = dict(FLAT, value_menu=True, horizon_gammas=G)


class HorizonTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(5)
        self.args = ppo_args()
        self.games = synthetic_games()

    def test_targets(self):
        games = [dict(Turns=5, Winner=w) for w in (1, 0, None)]
        targets = dict(row_offsets=[0, 3, 4, 5], state_turns=torch.tensor([3, 3, 5, 4, 5]),
                       outcome=torch.tensor([1., 0., 0., .5, 0.]))
        actual = ta.horizon_targets(games, targets, G)
        g = torch.tensor(G)
        torch.testing.assert_close(actual, torch.stack([g*g, -g*g, -torch.ones_like(g), g*0, g*0]))
        self.assertEqual(ta.parse_horizon_gammas("0.7,1"), (.7, 1.))

    def test_value_menu_bias_without_action_columns(self):
        # An end-of-turn state (no actions) must get the same value alone (search batch, zero action columns) as next
        # to a decision state (training batch, where its empty menu gives value_menu(0) = bias).
        cfg = ta.AutoConfig(**FLAT, value_menu=True)
        model = ta.AutoStoneNet(1, cfg).eval()
        with torch.no_grad():
            model.value_menu.weight.normal_(0, .5)
            model.value_menu.bias.normal_(0, .5)
        game = self.games[0]
        eot = ta.encode_state(game["EotSamples"][0], {}, actions=False, config=cfg)
        step = ta.encode_state(game["Steps"][0], {}, actions=True, config=cfg)
        alone = ta.pack_states([eot], "cpu", config=cfg)
        mixed = ta.pack_states([eot, step], "cpu", config=cfg)
        self.assertEqual(alone["act_info"].shape[1], 0)
        with torch.no_grad():
            torch.testing.assert_close(model(alone)["value_logit"][0], model(mixed)["value_logit"][0])
            biasless = model.value_head(model(alone, return_rep=True)["state_rep"])[0, 0]
            self.assertGreater(abs(float(biasless - model(alone)["value_logit"][0])), 1e-4)

    def test_online_ema(self):
        # Bias-corrected per-round EMA equals the d^(t-i) weighted average of the round weights; resume continues it.
        from types import SimpleNamespace
        cfg = ta.AutoConfig(**FLAT)
        model = ta.AutoStoneNet(1, cfg)
        with tempfile.TemporaryDirectory() as folder:
            args = SimpleNamespace(ema_decay=.8, ema_keep_every=2, out=Path(folder), start_iter=1)
            ema, rounds = ta.OnlineEma(model, args, False), []
            for t in range(1, 4):
                with torch.no_grad():
                    for p in model.parameters():
                        p.add_(torch.randn_like(p))
                rounds.append({k: v.clone() for k, v in model.state_dict().items()})
                if t == 3:  # resume after round 2
                    ema = ta.OnlineEma(model, SimpleNamespace(**{**vars(args), "start_iter": 3}), True)
                ema.update(model, t, {}, {}, [])
            w = [.8 ** 2, .8, 1.]
            name = next(k for k, v in rounds[0].items() if v.is_floating_point())
            expected = sum(wi * r[name] for wi, r in zip(w, rounds)) / sum(w)
            saved = torch.load(Path(folder) / "ema.pt", weights_only=False)
            torch.testing.assert_close(saved["state_dict"][name], expected)
            self.assertEqual(saved["ema"]["iteration"], 3)
            self.assertTrue((Path(folder) / "ema-0002.pt").exists())
            loaded, _ = ta.load_checkpoint(Path(folder) / "ema.pt", "cpu")
            torch.testing.assert_close(loaded.state_dict()[name], expected)

    def test_legacy_and_off(self):
        self.assertEqual(self.args.horizon_aux_weight, 0)
        self.assertEqual(self.args.horizon_gammas, G)
        legacy = ta.AutoStoneNet(1, ta.AutoConfig(**FLAT, value_menu=True)).eval()
        self.assertIsNone(legacy.horizon_head)
        inputs, _ = ta.trajectory_batch(self.games, {}, "cpu", self.args, config=legacy.config)
        expected = legacy.forward_game_trajectory(*inputs)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder) / "old.pt"
            ta.save_checkpoint(p, legacy, {})
            self.assertNotIn("horizon_gammas", torch.load(p, weights_only=True)["config"])
            off, _ = ta.load_checkpoint(p, "cpu")
            on, _ = ta.load_checkpoint(p, "cpu", horizon_gammas=G)
            ta.restore_online_optimizer(ta.online_optimizer(on, .001),
                                        ta.online_optimizer(legacy, .001).state_dict())
            ta.save_checkpoint(p, on, {})
            again, _ = ta.load_checkpoint(p, "cpu")
            torch.testing.assert_close(on.horizon_head.state_dict(), again.horizon_head.state_dict())
            with self.assertRaises(ValueError):
                ta.load_checkpoint(p, "cpu", horizon_gammas=G[::-1])
        for model in (off, on, again):
            torch.testing.assert_close(expected, model.eval().forward_game_trajectory(*inputs), atol=0, rtol=0)
        actual = on.forward_game_trajectory(*inputs, horizon=True)
        self.assertEqual(actual.pop("horizon").shape, (len(expected["value_logit"]), 3))
        torch.testing.assert_close(expected, actual, atol=0, rtol=0)

    def test_advantages_and_decision_update(self):
        model = ta.AutoStoneNet(1, ta.AutoConfig(**CFG))
        args = self.args
        enc = ta.encode_games(self.games, {}, args, config=model.config)
        off = ta.ppo_row_targets(self.games, enc, args)
        args.horizon_aux_weight = .1
        on = ta.ppo_row_targets(self.games, enc, args)
        for a, b in zip(off, on):
            for left, right in zip(a, b):
                np.testing.assert_array_equal(left, right)
        packed = ta.PackedRound.from_encoded(enc, torch.device("cpu"), "cpu", False, model.config)
        optimizer = ta.online_optimizer(model, .001)
        before = model.horizon_head.weight.detach().clone()
        updates = []
        for parts in ta.decision_minibatches(self.games, enc, 4, random.Random(3), None):
            fixed = tuple(np.concatenate([on[g][k][rows] for g, rows in parts]) for k in range(2))
            updates.extend(ta.online_update(model, model, None, optimizer, [self.games[g] for g, _ in parts],
                                           {}, args, np.zeros(len(parts)), 0., 0., None, epochs=1,
                                           packed=packed.subset(parts), fixed_targets=fixed))
        metrics = {k: np.mean([u[k] for u in updates]) for k in updates[0]}
        ta.finish_horizon_metrics(metrics, G)
        for g in G:
            self.assertGreater(metrics[f"horizon_loss_g{g}"], 0)
            self.assertLessEqual(abs(metrics[f"horizon_corr_g{g}"]), 1)
        self.assertFalse(torch.equal(before, model.horizon_head.weight))

    def test_fit_and_gradient_isolation(self):
        model = ta.AutoStoneNet(1, ta.AutoConfig(**CFG)).eval()
        inputs, targets = ta.trajectory_batch(self.games, {}, "cpu", self.args, config=model.config)
        y = ta.horizon_targets(self.games, targets, G)
        opt = torch.optim.Adam(model.parameters(), lr=.004)
        losses = []
        for _ in range(25):
            opt.zero_grad(set_to_none=True)
            pred = model.forward_game_trajectory(*inputs, horizon=True)["horizon"]
            loss, _ = ta.horizon_loss(pred, y, targets["weights"])
            losses.append(loss.item())
            loss.backward()
            opt.step()
        self.assertLess(losses[-1], losses[0])
        self.assertTrue(all(p.grad is None for p in model.value_head.parameters()))
        self.assertTrue(all(p.grad is None for k, p in model.named_parameters() if k.startswith("pol_")))
        self.assertTrue(any(p.grad is not None for k, p in model.named_parameters()
                            if not k.startswith(("value_menu.", "horizon_head."))))

    @unittest.skipUnless(dist.is_gloo_available(), "Requires Gloo")
    def test_ddp_gradients(self):
        self.args.horizon_aux_weight = .1
        expected = update_gradients(self.args, self.games, config=CFG)
        self.assertIn("horizon_head.weight", expected)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "grads.pt"
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            mp.spawn(gradient_worker, args=(port, self.args, str(path), CFG), nprocs=2)
            actual = torch.load(path, weights_only=True)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-6)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
