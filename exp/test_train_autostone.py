import argparse
import os
import time
import contextlib
import dataclasses
import io
import json
from pathlib import Path
import sys
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

import train_autostone as trainer


def write_games(path, games):
    path.write_text("".join(json.dumps(game) + "\n" for game in games), encoding="utf-8")


class DeltaFineTuningTest(unittest.TestCase):
    @staticmethod
    def game(seed=1, *, trajectory=False):
        def state(value):
            return dict(OwnDeck=[], OppPlayed=[], Tokens=[], Dense108=[value], Turn=1)

        event = dict(EventType=0, IsOwn=1, TargetSide=0, TurnStep=0, Turn=1, Delta6=[0] * 6)
        teacher = "TeacherV63Static" if trajectory else "TeacherV5Rollout"
        candidates = [dict(EotState=state(value), DeltaEvents=[event], IsTerminal=False, **{teacher: score})
                      for value, score in ((0.2, 0.75), (0.5, 0.25), (0.9, 0.5))]
        group = dict(Seat=1, Turn=1, RootEventCursor=1, RootState=state(0.0), Candidates=candidates)
        game = dict(Seed=seed, Winner=1, Turns=1, EventsSeat1=[event], EventsSeat2=[],
                    SiblingGroups=[group], EotSamples=[], Steps=[], Turn0Samples=[])
        if trajectory:
            sample = dict(Seat=1, State=state(0.3), Turn=1, EventCursor=1)
            actions = [dict(ActionType=action, SourceTokenIdx=-1, TargetTokenIdx=-1, Position=0, ChooseOne=0,
                            **dict.fromkeys(trainer.ACTION_FLAGS, 0)) for action in (trainer.END_TURN, 0)]
            game.update(EotSamples=[sample], Steps=[dict(sample, Actions=actions, ChosenIdx=0)])
        return game

    def test_v5_rollout_teacher_and_listwise_loss(self):
        game = self.game()
        candidates = game["SiblingGroups"][0]["Candidates"]
        candidates.extend([dict(candidates[0], IsTerminal=True), dict(candidates[0], TeacherV5Rollout=None),
                           dict(candidates[0], TeacherV5Rollout=float("nan"))])
        args = SimpleNamespace(delta_teacher="v5_rollout", delta_teacher_lambda=0.0)
        groups = list(trainer.delta_groups(game, args))
        _, offsets, _, teacher = trainer.pack_delta_groups(groups, {}, "cpu", trainer.AutoConfig())
        self.assertEqual(offsets, [0, 3])
        torch.testing.assert_close(teacher, torch.tensor([0.75, 0.25, 0.5]))
        student = torch.tensor([2.0, -1.0, 0.0], requires_grad=True)
        loss, top, hits, pairs = trainer.delta_listwise(student, teacher, offsets, 0.25, 1.0, metrics=True)
        expected = -(torch.tensor([3.0, 1.0, 2.0]).softmax(0) * student.log_softmax(0)).sum()
        torch.testing.assert_close(loss, expected)
        self.assertEqual((top, hits, pairs), (1, 3, 3))
        loss.backward()
        self.assertTrue(torch.isfinite(student.grad).all())

    def test_blend_v5_v63_scale_matching(self):
        game = self.game()
        group = game["SiblingGroups"][0]
        for cand, score in zip(group["Candidates"], (100, 300, 200)):
            cand["TeacherV63Static"] = score
        group["Candidates"].append(dict(group["Candidates"][0], TeacherV63Static=None))
        args = SimpleNamespace(delta_teacher="blend_v5_v63", delta_teacher_lambda=0.25)
        [blended] = trainer.delta_groups(game, args)
        self.assertEqual([candidate[2] for candidate in blended.candidates], [0.625, 0.375, 0.5])

    def test_group_weight_and_turn_normalization(self):
        game = self.game()
        [group] = game["SiblingGroups"]
        game["SiblingGroups"] = [dict(group, GroupWeight=3), dict(group, GroupWeight=None), dict(group, Turn=2)]
        args = SimpleNamespace(delta_teacher="v5_rollout", delta_teacher_lambda=0.0)
        self.assertEqual([g.weight for g in trainer.delta_groups(game, args)], [3.0, 1.0, 1.0])
        args.delta_turn_normalize = True
        self.assertEqual([g.weight for g in trainer.delta_groups(game, args)], [1.5, 0.5, 1.0])
        for invalid in (0.0, -1.0, float("nan"), float("inf")):
            game["SiblingGroups"][0]["GroupWeight"] = invalid
            with self.subTest(weight=invalid), self.assertRaisesRegex(ValueError, "Invalid GroupWeight"):
                list(trainer.delta_groups(game, args))

    def run_delta_ft(self, mixed):
        config = trainer.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32,
                                    history_layers=1, state_layers=1, policy_hidden=16, value_hidden=16,
                                    dropout=0, value_dropout=0, use_delta_head=True)
        torch.manual_seed(17)
        initial = trainer.AutoStoneNet(1, config)
        trajectory_calls = []
        trajectory_losses = trainer.delta_trajectory_losses
        shuffle = trainer.random.Random.shuffle

        def record_trajectory(model, init_policy, games, vocab, args, *, measure_anchor=False):
            trajectory_calls.append((measure_anchor, [game["Seed"] for game in games]))
            self.assertTrue(all(trainer.has_trajectory(game) for game in games))
            result = trajectory_losses(model, init_policy, games, vocab, args, measure_anchor=measure_anchor)
            self.assertGreater(len(result[2]), 0)
            self.assertIsNotNone(result[3])
            return result

        def shuffle_groups(rng, items):
            # Preserve the source order so the 32-game training chunk contains only primary groups.
            if items and not isinstance(items[0], trainer.DeltaGame):
                shuffle(rng, items)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ckpt, data, real, out = (root / name for name in ("init.pt", "srb.jsonl", "real", "out"))
            n_train = 32 if mixed else 1
            train_seeds = [seed for seed in range(1, 100) if seed % 10][:n_train]
            write_games(data, [self.game(seed) for seed in train_seeds + [100]])
            trainer.save_checkpoint(ckpt, initial, {})
            argv = ["train_autostone.py", "delta-ft", "--init", str(ckpt), "--out", str(out),
                    "--device", "cpu", "--epochs", "1", "--batch-games", "1", "--batch-groups", "32",
                    "--delta-teacher", "v5_rollout", "--delta-w-vf", "0", "--data", str(data)]
            if mixed:
                real.mkdir()
                write_games(real / "games.jsonl", [self.game(seed, trajectory=True) for seed in (91, 110)])
                argv += [str(real), "--delta-aux-teacher", "v63_static", "--delta-aux-weight", "0.5",
                         "--policy-kl-weight", "0.2", "--value-anchor-weight", "0.3"]
            else:
                argv += ["--policy-kl-weight", "0", "--value-anchor-weight", "0"]
            with (patch.object(sys, "argv", argv),
                  patch.object(trainer, "delta_trajectory_losses", side_effect=record_trajectory),
                  patch.object(trainer.random.Random, "shuffle", shuffle_groups)):
                trainer.main()

            metrics = json.loads((out / "delta-ft-log.jsonl").read_text(encoding="utf-8"))
            self.assertTrue((out / "best.pt").is_file())
            self.assertEqual((metrics["train_groups"], metrics["val_groups"]), (n_train, 1))
            self.assertGreater(metrics["train_list_loss"], 0.0)
            self.assertGreater(metrics["val_list_loss"], 0.0)
            self.assertEqual(trajectory_calls, [(False, [91]), (True, [110])] if mixed else [])
            if mixed:
                self.assertGreater(metrics["train_aux_list_loss"], 0.0)
                self.assertGreater(metrics["val_aux_list_loss"], 0.0)
                self.assertGreater(metrics["val_eot_vf"], 0.0)
                self.assertIsNotNone(metrics["val_policy_kl"])
                self.assertIsNotNone(metrics["val_value_anchor_mse"])
            else:
                self.assertIsNone(metrics["val_eot_vf"])
                self.assertIsNone(metrics["val_policy_kl"])
                self.assertIsNone(metrics["val_value_anchor_mse"])

    def test_delta_ft_rollout_only(self):
        self.run_delta_ft(mixed=False)

    def test_delta_ft_rollout_and_aux_trajectory(self):
        self.run_delta_ft(mixed=True)


class ValueFineTuningTest(unittest.TestCase):
    def test_flag_validation(self):
        argv = ["train_autostone.py", "value-ft", "--init", "init.pt", "--data-dirs", "data",
                "--out", "unused"]
        for flags, message in (
            (["--freeze-policy-delta", "--freeze-trunk"], "cannot be combined with --freeze-trunk"),
            (["--freeze-policy-delta", "--policy-bc-weight", "0.1"], "zero with --freeze-policy-delta"),
            (["--td-weight", "1.1"], "--td-weight must be in"),
            (["--td-weight", "nan"], "--td-weight must be in"),
            (["--lam-turn=-0.1"], "--lam-turn must be in"),
            (["--value-anchor-weight=-0.01"], "--value-anchor-weight must be finite and nonnegative"),
            (["--value-anchor-weight", "inf"], "--value-anchor-weight must be finite and nonnegative"),
        ):
            with self.subTest(flags=flags), patch.object(sys, "argv", argv + flags):
                with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exc:
                    trainer.main()
                self.assertEqual(exc.exception.code, 2)
                self.assertIn(message, stderr.getvalue())

        flags = ["--freeze-policy-delta", "--policy-kl-weight", "0"]
        with tempfile.TemporaryDirectory() as out, patch.object(trainer, "train_value_ft") as run:
            with patch.object(sys, "argv", argv[:-1] + [out] + flags):
                trainer.main()
            args = run.call_args.args[0]
            self.assertTrue(args.freeze_policy_delta)
            self.assertEqual((args.policy_kl_weight, args.td_weight, args.lam_turn, args.value_anchor_weight),
                             (0.0, 0.0, 0.8, 0.0))
            self.assertIsNone(args.val_dirs)

    def test_td_targets_with_unsorted_eot_and_missing_step_values(self):
        eot = [dict(Seat=seat, Turn=turn, EventCursor=cursor)
               for seat, turn, cursor in ((1, 2, 1), (1, 1, 3), (1, 2, 3), (2, 2, 3))]
        steps = [dict(Seat=1, ChosenIdx=0, Actions=[dict(ActionType=action)])
                 for action in (0, trainer.END_TURN, trainer.END_TURN, 0)]
        steps[2]["OldValueProb"] = 0.0
        steps[3]["OldValueProb"] = None
        games = [dict(Winner=1, Steps=steps, EotSamples=eot), dict(Winner=0, EotSamples=[eot[0]])]
        terminal = torch.tensor([1., 1., 1., 0., .5, 1., 1., 1., 1., .5])
        targets = dict(outcome=terminal, eot_rows=[(i, 0, i) for i in range(4)] + [(4, 1, 0)],
                       step_rows=[(5 + i, 0, i) for i in range(4)])
        logits = torch.logit(torch.tensor([.4, .9, .25, .4, .9, .1, .2, .25, .6, .3]))
        args = SimpleNamespace(td_weight=0.0, lam_turn=0.8)
        pure_terminal = trainer.value_ft_targets(games, targets, None, args)
        torch.testing.assert_close(pure_terminal, terminal)

        args.td_weight = 0.5
        # The final winning EOT return is 1, then .85 and .76 in reverse order.
        # Step returns are 1, .92 (fallback .6), .736 (recorded 0), and .736 (same turn).
        expected = torch.tensor([.925, .88, 1., 0., .5, .868, .868, .96, 1., .5])
        torch.testing.assert_close(trainer.value_ft_targets(games, targets, logits, args), expected)
        torch.testing.assert_close(targets["outcome"], pure_terminal)

    def test_explicit_validation_sources_use_disjoint_seed_buckets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "data"
            data.mkdir()
            train_path, val_path = data / "games.jsonl", root / "val.jsonl"
            for path, seeds in ((train_path, (1, 2, 10)), (val_path, (1, 3, 20))):
                write_games(path, [dict(Seed=seed, Winner=1, EotSamples=[{}]) for seed in seeds])

            train, default_val = trainer.index_value_games([data], 10)
            explicit_train, val = trainer.index_value_games([data], 10, val_paths=[val_path])
            self.assertEqual(train, explicit_train)
            self.assertEqual([entry.seed for entry in train], [1, 2])
            self.assertEqual([entry.seed for entry in default_val], [10])
            self.assertEqual([entry.seed for entry in val], [20])
            _, overlapping_val = trainer.index_value_games([data], 10, val_paths=[data, train_path, val_path])
            self.assertEqual([entry.seed for entry in overlapping_val], [10, 20])
            split_train, split_val = trainer.index_value_games([val_path], 20, val_paths=[train_path, val_path])
            self.assertEqual([entry.seed for entry in split_train], [1, 3])
            self.assertEqual([entry.seed for entry in split_val], [20])

    def test_cached_features_train_the_same_value_head(self):
        """--freeze-trunk with the kept features equals running the trunk every epoch, also from the saved file."""
        config = trainer.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32, history_layers=1,
                                    state_layers=1, policy_hidden=12, value_hidden=16, dropout=0.1, value_dropout=0.3,
                                    value_menu=True, use_omniscient_critic=False)
        torch.manual_seed(17)
        initial = trainer.AutoStoneNet(1, config).eval()
        with torch.no_grad():
            initial.value_menu.weight.normal_(std=0.1)  # a menu that matters
            initial.value_menu.bias.normal_(std=0.1)

        def game(seed):
            def sample(step):
                state = dict(OwnDeck=[], OppPlayed=[], Tokens=[], Dense108=[seed / 20, step / 5], Turn=1 + step // 2)
                return dict(Seat=1, State=state, Turn=1 + step // 2, EventCursor=0)
            actions = [dict(ActionType=action, SourceTokenIdx=-1, TargetTokenIdx=-1, Position=seed % 5, ChooseOne=0,
                            **dict.fromkeys(trainer.ACTION_FLAGS, 0)) for action in (trainer.END_TURN, 0, 1)]
            steps = [dict(sample(i), Actions=actions[:2 + (seed + i) % 2], ChosenIdx=i % 2, OppHandIds=[],
                          OppDeckCounts={}) for i in range(1 + seed % 4)]
            return dict(Seed=seed, Winner=1 + seed % 2, EventsSeat1=[], EventsSeat2=[], Turns=3, Steps=steps,
                        EotSamples=[sample(1), sample(3)][:1 + seed % 2], Turn0Samples=[sample(0)])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer.save_checkpoint(root / "init.pt", initial, {}, feature_vocab={"Cost=0": 1})
            write_games(root / "games.jsonl", [game(seed) for seed in range(1, 41)])
            logs, weights = {}, {}
            for name, options in (("trunk", ["--no-cache-features"]), ("cache", ["--feature-cache", str(root / "f.pt")]),
                                  ("file", ["--feature-cache", str(root / "f.pt")])):
                argv = ["train_autostone.py", "value-ft", "--init", str(root / "init.pt"), "--data-dirs",
                        str(root / "games.jsonl"), "--out", str(root / name), "--device", "cpu", "--epochs", "3",
                        "--batch-games", "5", "--lr", "0.01", "--freeze-trunk", "--td-weight", "0.3",
                        "--value-anchor-weight", "0.1", "--aux-weight", "0.1", "--loader-workers", "0", *options]
                passes = []
                forward = trainer.AutoStoneNet.forward_game_trajectory
                torch.manual_seed(3)
                with (patch.object(sys, "argv", argv),
                      patch.object(trainer.AutoStoneNet, "forward_game_trajectory", autospec=True,
                                   side_effect=lambda model, *a, **k: passes.append(1) or forward(model, *a, **k))):
                    trainer.main()
                # 8 training and 1 validation batches: the cache needs one pass, the file none.
                self.assertEqual(len(passes), dict(trunk=3 * 8 * 2 + 4 * 2, cache=9, file=0)[name])
                logs[name] = [json.loads(line) for line in (root / name / "value-ft-log.jsonl").read_text().splitlines()]
                weights[name] = trainer.load_checkpoint(root / name / "final.pt", "cpu")[0].state_dict()
            for file in ("best.pt", "final.pt"):  # without its feature vocabulary it would play by r12a's rules
                self.assertEqual(trainer.checkpoint_rules(root / "cache" / file), trainer.V2_RULES)
            before = initial.state_dict()
            self.assertFalse(torch.equal(weights["trunk"]["value_menu.weight"], before["value_menu.weight"]))
            self.assertTrue(torch.equal(weights["cache"]["pol_head1.weight"], before["pol_head1.weight"]))
            for name in ("cache", "file"):
                for key, value in weights["trunk"].items():
                    torch.testing.assert_close(weights[name][key], value, rtol=1e-4, atol=1e-5, msg=key)
                for ours, theirs in zip(logs[name], logs["trunk"], strict=True):
                    self.assertEqual(set(ours), set(theirs))
                    for key in set(ours) - {"time", "elapsed"}:
                        self.assertAlmostEqual(ours[key], theirs[key], places=4, msg=key)
            stale = SimpleNamespace(**{**vars(SimpleNamespace(init=root / "init.pt")), "td_weight": 0.0})
            self.assertIsNone(trainer.ValueFeatures.load(root / "f.pt", trainer.ValueFeatures.key(initial, [], [], stale)))

    def test_frozen_heads_anchor_and_terminal_validation(self):
        config = trainer.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32,
                                    history_layers=1, state_layers=1, policy_hidden=16, value_hidden=16,
                                    dropout=0, value_dropout=0, use_delta_head=True, delta_arch=2)
        torch.manual_seed(17)
        initial = trainer.AutoStoneNet(1, config).eval()

        def game(seed, winner):
            state = dict(OwnDeck=[], OppPlayed=[], Tokens=[], Dense108=[seed / 20], Turn=1)
            sample = dict(Seat=1, State=state, Turn=1, EventCursor=0)
            actions = [dict(ActionType=action, SourceTokenIdx=-1, TargetTokenIdx=-1, Position=0, ChooseOne=0,
                            **dict.fromkeys(trainer.ACTION_FLAGS, 0)) for action in (trainer.END_TURN, 0)]
            return dict(Seed=seed, Winner=winner, EventsSeat1=[], EventsSeat2=[], Turns=2,
                        Steps=[dict(sample, Actions=actions, ChosenIdx=0, OppHandIds=[], OppDeckCounts={})],
                        EotSamples=[sample, dict(sample, Turn=2)], Turn0Samples=[sample])

        frozen = ("pol_act.", "pol_head1.", "pol_head2.", "delta_head.", "delta_adv_head.", "delta_xattn.")
        losses, reference_calls = [], []
        optimize = trainer.optimize
        forward = trainer.AutoStoneNet.forward_game_trajectory

        def record_update(model, optimizer, loss):
            for name, param in model.named_parameters():
                self.assertEqual(param.requires_grad, not name.startswith(frozen), name)
            losses.append(loss.item())
            return optimize(model, optimizer, loss)

        def record_forward(model, *args, **kwargs):
            if not model.value_head[-1].bias.requires_grad:
                self.assertFalse(torch.is_grad_enabled())
                reference_calls.append(model.training)
            return forward(model, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ckpt, data, val, out = (root / name for name in ("init.pt", "train.jsonl", "val.jsonl", "out"))
            val_games = [game(10, 1), game(20, 2)]
            write_games(data, [game(1, 1), game(2, 1)])
            write_games(val, val_games)
            trainer.save_checkpoint(ckpt, initial, {})
            argv = ["train_autostone.py", "value-ft", "--init", str(ckpt), "--data-dirs", str(data),
                    "--val-dirs", str(val), "--out", str(out), "--device", "cpu", "--epochs", "1",
                    "--batch-games", "1", "--lr", "0.01", "--freeze-policy-delta", "--td-weight", "0.5",
                    "--lam-turn", "0.8", "--value-anchor-weight", "0.1333", "--aux-weight", "0.1"]
            with (patch.object(sys, "argv", argv), patch.object(trainer, "optimize", side_effect=record_update),
                  patch.object(trainer.AutoStoneNet, "forward_game_trajectory", record_forward)):
                trainer.main()

            metrics = json.loads((out / "value-ft-log.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((metrics["train_games"], metrics["val_games"]), (2, 2))
            self.assertEqual(reference_calls, [False] * 6)  # Two train and four pre/post validation batches.
            self.assertEqual(metrics["pre_val_value_anchor_mse"], 0.0)
            self.assertGreater(metrics["post_val_value_anchor_mse"], 0.0)
            self.assertGreater(metrics["train_value_anchor_mse"], 0.0)
            self.assertGreater(metrics["train_priv_loss"], 0.0)
            expected = (metrics["train_vf_loss"] + 0.1 * metrics["train_aux_loss"]
                        + 0.5 * (metrics["train_priv_loss"] + metrics["train_policy_kl"])
                        + 0.1333 * metrics["train_value_anchor_mse"])
            self.assertAlmostEqual(sum(losses) / len(losses), expected, places=6)

            trained, _ = trainer.load_checkpoint(out / "best.pt", "cpu")
            before, after = initial.state_dict(), trained.state_dict()
            for prefix in (*frozen, "state_blocks.", "value_head.", "priv_critic."):
                keys = [key for key in before if key.startswith(prefix)]
                self.assertTrue(keys, prefix)
                self.assertEqual(any(not torch.equal(before[key], after[key]) for key in keys),
                                 prefix not in frozen, prefix)

            args = SimpleNamespace(in_turn_vf_weight=0.25, eot_vf_weight=2.5, turn0_weight=1.5)
            inputs, targets = trainer.trajectory_batch(val_games, {}, "cpu", args, config=config)
            with torch.no_grad():
                logits = trained.eval().forward_game_trajectory(*inputs)["value_logit"]
                init_logits = initial.forward_game_trajectory(*inputs)["value_logit"]
            for kind, name in enumerate(("step", "eot", "turn0")):
                select = targets["kind"] == kind
                loss = F.binary_cross_entropy_with_logits(logits[select], targets["outcome"][select])
                self.assertAlmostEqual(metrics[f"post_val_{name}_vf"], loss.item(), places=6)
            eot = targets["kind"] == 1
            terminal = targets["outcome"][eot]
            self.assertEqual(metrics["post_val_eot_auc"], trainer.binary_auc(terminal.tolist(), logits[eot].tolist()))
            self.assertAlmostEqual(metrics["post_val_eot_brier"],
                                   F.mse_loss(logits[eot].sigmoid(), terminal).item(), places=6)
            self.assertAlmostEqual(metrics["post_val_value_anchor_mse"],
                                   F.mse_loss(logits[eot], init_logits[eot]).item(), places=6)


class HistoryModeTest(unittest.TestCase):
    @staticmethod
    def config(mode="full"):
        return trainer.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32,
                                  history_layers=1, state_layers=1, policy_hidden=16, value_hidden=16,
                                  dropout=0, value_dropout=0, max_events=4, history_mode=mode)

    @staticmethod
    def state():
        return dict(deck=torch.tensor([1]).numpy(), deck_counts=torch.tensor([1.]).numpy(),
                    played=torch.tensor([1]).numpy(), played_counts=torch.tensor([1.]).numpy(),
                    tok_ids=torch.tensor([1]).numpy(), tok_zone=torch.tensor([0]).numpy(),
                    tok_slot=torch.tensor([0]).numpy(), tok_attrs=torch.zeros((1, trainer.AutoConfig.tok_attr_dim)).numpy(),
                    tok_comp_ids=torch.zeros((1, 6), dtype=torch.int32).numpy(),
                    tok_comp_roles=torch.zeros((1, 6), dtype=torch.int32).numpy(),
                    act_info=torch.zeros((0, 5), dtype=torch.int32).numpy(),
                    act_ids=torch.zeros((0, 2), dtype=torch.int32).numpy(),
                    act_flags=torch.zeros((0, 4)).numpy(), dense=torch.zeros(128).numpy())

    @staticmethod
    def history(length=8):
        meta = [[0 if i % 2 else 1, 0 if i % 3 else 1, 0, 0, i // 2] for i in range(length)]
        return dict(ev_src=torch.arange(1, length + 1, dtype=torch.int32).numpy(),
                    ev_tgt=torch.arange(1, length + 1, dtype=torch.int32).numpy(),
                    ev_meta=torch.tensor(meta, dtype=torch.int32).numpy(),
                    ev_delta=torch.zeros((length, 6)).numpy())

    def test_checkpoint_modes_and_override(self):
        with tempfile.TemporaryDirectory() as directory:
            for mode in trainer.HISTORY_MODES:
                model = trainer.AutoStoneNet(2, self.config(mode))
                path = Path(directory) / f"{mode}.pt"
                trainer.save_checkpoint(path, model, {"CARD": 1})
                raw = torch.load(path, weights_only=True)
                self.assertEqual("history_mode" in raw["config"], mode != "full")
                loaded, _ = trainer.load_checkpoint(path, "cpu")
                self.assertEqual(loaded.config.history_mode, mode)
                overridden, _ = trainer.load_checkpoint(path, "cpu", history_mode="none")
                self.assertEqual(overridden.config.history_mode, "none")
                self.assertEqual(set(model.state_dict()), set(overridden.state_dict()))

    def test_prev_turns_forward_trajectory_parity_with_late_window(self):
        config = self.config("prev_turns")
        model = trainer.AutoStoneNet(20, config).eval()
        state = self.state()
        history = self.history()
        batch = trainer.pack_states([state], "cpu", config=config) | trainer.pack_history([history], "cpu")
        trajectory_state = trainer.pack_states([state], "cpu", config=config)
        trajectory_history = trainer.pack_history([history], "cpu")
        with torch.no_grad():
            direct = model(batch)
            trajectory = model.forward_game_trajectory(trajectory_state, trajectory_history,
                                                       torch.tensor([0]), torch.tensor([len(history["ev_src"])]))
        torch.testing.assert_close(direct["value_logit"], trajectory["value_logit"], atol=0, rtol=0)

    def test_none_skips_history_and_has_finite_gradients(self):
        config = self.config("none")
        model = trainer.AutoStoneNet(20, config)
        state = self.state()
        batch = trainer.pack_states([state], "cpu", config=config) | trainer.pack_history([self.history(3)], "cpu")
        with patch.object(model, "encode_history", side_effect=AssertionError("history should be skipped")):
            output = model(batch)
        output["value_logit"].sum().backward()
        grads = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        self.assertTrue(grads)
        self.assertTrue(all(torch.isfinite(grad).all() for grad in grads))
        changed = dict(batch)
        changed["ev_src"] = changed["ev_src"] + 7
        with torch.no_grad():
            other = model(changed)
        torch.testing.assert_close(output["value_logit"], other["value_logit"], atol=0, rtol=0)

    def test_prev_turns_length_vectorized_rules(self):
        meta = torch.tensor([[[0, 0, 0, 0, 0], [13, 0, 0, 0, 1],
                              [1, 1, 0, 0, 1], [0, 0, 0, 0, 2]]])
        lengths = torch.tensor([4])
        self.assertEqual(trainer.prev_turns_lengths(meta, lengths).item(), 4)
        empty = torch.zeros((1, 0, 5), dtype=torch.long)
        self.assertEqual(trainer.prev_turns_lengths(empty, torch.tensor([0])).item(), 0)

    def test_offline_history_override_keeps_native_init_policy(self):
        native = trainer.AutoStoneNet(2, self.config("full"))
        learner = trainer.AutoStoneNet(2, self.config("prev_turns"))
        with tempfile.TemporaryDirectory() as directory:
            init = Path(directory) / "init.pt"
            pair_dir = Path(directory) / "rollouts"
            pair_dir.mkdir()
            args = SimpleNamespace(
                offline_pairs=[(pair_dir, init)], offline_dirs=[], init=init, device="cpu",
                delta_arch=None, mask_eot_dead_features=False, history_mode="prev_turns",
                dry_run_target_kl=True, seed=17, delta_w_adv=0.0,
            )
            calls = []

            def fake_load(path, device, **kwargs):
                calls.append(kwargs)
                return (learner if kwargs.get("history_mode") == "prev_turns" else native), {"CARD": 1}

            with (patch.object(trainer, "index_offline_games", return_value=([], [object()])),
                  patch.object(trainer, "load_checkpoint", side_effect=fake_load),
                  patch.object(trainer, "require_exit_delta_head"),
                  patch.object(trainer, "sample_offline_games", return_value=[]),
                  patch.object(trainer, "dry_run_target_kl", return_value={}) as dry_run):
                trainer.train_exit_offline(args)
            self.assertEqual(calls[0].get("history_mode"), "prev_turns")
            self.assertNotIn("history_mode", calls[1])
            self.assertIs(dry_run.call_args.args[1][init.resolve()], native)


class VocabExpansionTest(unittest.TestCase):
    vocab = {"SECOND": 2, "FIRST": 1}
    new_embeddings = {"Z_NEW": [0.] * 255 + [1.], "BE_EVENT_106": [1.] + [0.] * 255,
                      "FIRST": [0.] * 256}

    @staticmethod
    def model(arch_version=3):
        config = trainer.model_config(dict(arch_version=arch_version, emb_dim=8, d_model=16,
                                           n_heads=2, ffn_dim=32, history_layers=1, state_layers=1,
                                           policy_hidden=16, value_hidden=16, max_events=4))
        model = trainer.AutoStoneNet(3, config, semantic=torch.randn(3, config.sem_dim)).eval()
        if arch_version == 3:
            with torch.no_grad():
                model.card_delta.weight[1:].normal_()
        return model

    @staticmethod
    def batch(config, card_id):
        state = HistoryModeTest.state()
        ids = torch.tensor([1, card_id], dtype=torch.int32).numpy()
        state.update(deck=ids, deck_counts=[1., 3.], played=ids, played_counts=[2., 4.],
                     tok_ids=[card_id], tok_attrs=torch.zeros((1, config.tok_attr_dim)).numpy(),
                     tok_comp_ids=[[1, card_id, 0, 0, 0, 0]], tok_comp_roles=[[1, 2, 0, 0, 0, 0]],
                     act_info=[[1, 0, 0, 0, 0]], act_ids=[[card_id, 1]], act_flags=[[0., 0., 0., 0.]],
                     dense=torch.zeros(config.dense_dim).numpy())
        history = HistoryModeTest.history(2) | {"ev_src": ids, "ev_tgt": ids[::-1].copy()}
        return trainer.pack_states([state], "cpu", config=config) | trainer.pack_history([history], "cpu")

    def assert_predictions_equal(self, expected, actual):
        for field in ("policy_logits", "value_logit", "aux_hp_diff", "aux_turns_left"):
            self.assertTrue(torch.equal(expected[field].view(torch.int32), actual[field].view(torch.int32)), field)

    def test_expand_learner_preserves_old_ids_and_trains_new_rows(self):
        model = self.model()
        old_sem = model.sem_emb.clone()
        old_delta = model.card_delta.weight.detach().clone()
        batch = self.batch(model.config, 2)
        with torch.no_grad():
            before = model(batch)
        expanded, vocab = trainer.expand_model_vocab(model, self.vocab, self.new_embeddings)
        self.assertIs(expanded, model)
        self.assertEqual(vocab, self.vocab | {"BE_EVENT_106": 3, "Z_NEW": 4})
        self.assertIs(trainer.expand_model_vocab(model, vocab, self.new_embeddings)[1], vocab)
        new_id = vocab["BE_EVENT_106"]
        self.assertTrue(torch.equal(old_sem, model.sem_emb[:3]))
        self.assertTrue(torch.equal(old_delta, model.card_delta.weight[:3]))
        self.assertTrue(torch.equal(model.sem_emb[new_id], torch.tensor(self.new_embeddings["BE_EVENT_106"])))
        self.assertEqual(torch.count_nonzero(model.card_delta.weight[3:]).item(), 0)
        with torch.no_grad():
            self.assert_predictions_equal(before, model(batch))
        new_batch = self.batch(model.config, new_id)
        output = model(new_batch)
        (output["policy_logits"].sum() + output["value_logit"].sum()).backward()
        gradient = model.card_delta.weight.grad[new_id]
        self.assertTrue(torch.isfinite(gradient).all())
        self.assertGreater(torch.count_nonzero(gradient).item(), 0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "expanded.pt"
            trainer.save_checkpoint(path, model, vocab)
            loaded, loaded_vocab = trainer.load_checkpoint(path, "cpu")
            self.assertEqual(loaded_vocab, vocab)
            with torch.no_grad():
                self.assert_predictions_equal(output, loaded.eval()(new_batch))

    def test_zero_new_reference_matches_padding_in_both_architectures(self):
        for arch in (2, 3):
            with self.subTest(arch=arch), torch.no_grad():
                model = self.model(arch).requires_grad_(False)
                before = model(self.batch(model.config, 0))
                model, vocab = trainer.expand_model_vocab(model, self.vocab, self.new_embeddings, zero_new=True)
                new_batch = self.batch(model.config, vocab["BE_EVENT_106"])
                embedding = model.card_delta if arch == 3 else model.card_emb
                self.assertFalse(embedding.weight.requires_grad)
                self.assertEqual(torch.count_nonzero(embedding.weight[3:]).item(), 0)
                if arch == 3:
                    self.assertEqual(torch.count_nonzero(model.sem_emb[3:]).item(), 0)
                self.assert_predictions_equal(before, model(new_batch))
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "reference.pt"
                    trainer.save_checkpoint(path, model, vocab)
                    loaded, _ = trainer.load_checkpoint(path, "cpu")
                    self.assert_predictions_equal(before, loaded.eval()(new_batch))

    def test_align_reference_vocab_preserves_predictions_across_expansions(self):
        target_vocab = self.vocab | {"Z_NEW": 3, "BE_EVENT_106": 4}
        for arch in (2, 3):
            with self.subTest(arch=arch), torch.no_grad():
                reference = self.model(arch).requires_grad_(False)
                before = [reference(self.batch(reference.config, idx)) for idx in range(3)]
                embedding_attr = "card_delta" if arch == 3 else "card_emb"
                original_embedding = getattr(reference, embedding_attr)

                self.assertIs(trainer.align_reference_vocab(reference, self.vocab, dict(self.vocab)), reference)
                self.assertIs(getattr(reference, embedding_attr), original_embedding)
                self.assertIsNone(reference.unknown_card_id_start)

                self.assertIs(trainer.align_reference_vocab(reference, self.vocab, target_vocab), reference)
                self.assertEqual(reference.unknown_card_id_start, 3)
                embedding = getattr(reference, embedding_attr)
                self.assertEqual(embedding.num_embeddings, 5)
                self.assertFalse(embedding.weight.requires_grad)
                self.assertEqual(torch.count_nonzero(embedding.weight[3:]).item(), 0)
                if arch == 3:
                    self.assertEqual(reference.sem_emb.shape[0], 5)
                    self.assertEqual(torch.count_nonzero(reference.sem_emb[3:]).item(), 0)
                for idx in range(5):
                    expected = before[idx] if idx < 3 else before[0]
                    self.assert_predictions_equal(expected, reference(self.batch(reference.config, idx)))

                learner = trainer.AutoStoneNet(len(target_vocab) + 1, reference.config)
                extra = {"NEXT": [1.] * 256}
                _, expanded_vocab = trainer.expand_vocab_from_embeddings(learner, target_vocab, extra, reference)
                self.assertEqual(expanded_vocab, target_vocab | {"NEXT": 5})
                self.assertEqual(reference.unknown_card_id_start, 3)
                self.assertEqual(getattr(reference, embedding_attr).num_embeddings, 6)
                for idx in (3, 4, 5):
                    self.assert_predictions_equal(before[0], reference(self.batch(reference.config, idx)))

    def test_align_reference_vocab_rejects_non_prefix(self):
        reference = self.model()
        for target_vocab in ({"FIRST": 1}, {"FIRST": 2, "SECOND": 1},
                             {"FIRST": 1, "REPLACEMENT": 2, "NEW": 3},
                             self.vocab | {"NEW": 4}, self.vocab | {"NEW": 3, "OTHER": 3}):
            with self.subTest(target_vocab=target_vocab):
                with self.assertRaisesRegex(ValueError, "exact prefix"):
                    trainer.align_reference_vocab(reference, self.vocab, target_vocab)
                self.assertEqual(reference.card_delta.num_embeddings, 3)
                self.assertIsNone(reference.unknown_card_id_start)

    def test_online_starts_both_rollout_slots_with_expanded_vocab(self):
        model = self.model()
        expanded_vocab = self.vocab | {"BE_EVENT_106": 3, "Z_NEW": 4}
        older_opponent = trainer.AutoStoneNet(2, model.config).eval()
        trainer.align_reference_vocab(older_opponent, {"FIRST": 1}, self.vocab)
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            init = out / "init.pt"
            trainer.save_checkpoint(init, model, self.vocab)
            pool_checkpoint = out / "pool.pt"
            trainer.save_checkpoint(pool_checkpoint, older_opponent, self.vocab)
            embeddings = out / "embeddings.json"
            embeddings.write_text(json.dumps({"embeddings": self.new_embeddings}), encoding="utf-8")
            args = SimpleNamespace(init=init, device="cpu", mode="grpo", anchor=None, omniscient_critic=None,
                                   expand_vocab_embeddings=embeddings, lr=1e-4, seed=1, pool_ckpts=[pool_checkpoint],
                                   pool_size=1, replay_rounds=0, out=out, start_iter=1, iterations=0,
                                   # Recorded as provenance only; no rollout runs with zero iterations.
                                   decks_info=None, worker=out / "missing-worker.dll")

            @contextlib.contextmanager
            def check_server(args, learner_path, opponent_path):
                learner, learner_vocab = trainer.load_checkpoint(learner_path, args.device)
                opponent, opponent_vocab = trainer.load_checkpoint(opponent_path, args.device)
                self.assertEqual(learner_vocab, expanded_vocab)
                self.assertEqual(opponent_vocab, expanded_vocab)
                self.assertGreater(torch.count_nonzero(learner.sem_emb[3:]).item(), 0)
                [pool_path] = set(opponent_path.parent.glob("opponent-*.pt")) - {opponent_path}
                pool_opponent, pool_vocab = trainer.load_checkpoint(pool_path, args.device)
                self.assertEqual(pool_vocab, expanded_vocab)
                self.assertEqual(pool_opponent.unknown_card_id_start, 2)
                with torch.no_grad():
                    self.assert_predictions_equal(model(self.batch(model.config, 0)),
                                                  opponent.eval()(self.batch(opponent.config, 3)))
                    expected = older_opponent(self.batch(older_opponent.config, 0))
                    for idx in (2, 3, 4):
                        self.assert_predictions_equal(expected, pool_opponent.eval()(self.batch(pool_opponent.config, idx)))
                yield 1234

            with (patch.object(trainer, "load_online_expert", return_value=[]),
                  patch.object(trainer, "gpu_server", side_effect=check_server) as server):
                trainer.train_online(args)
            self.assertFalse(server.call_args.args[1].exists())
            self.assertEqual(trainer.load_checkpoint(init, "cpu")[1], self.vocab)

    def test_offline_expands_initial_and_separate_collector_policies(self):
        model = self.model()
        prior = self.model()
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            init, collector = out / "init.pt", out / "collector.pt"
            trainer.save_checkpoint(init, model, self.vocab)
            trainer.save_checkpoint(collector, prior, self.vocab)
            embeddings = out / "embeddings.json"
            embeddings.write_text(json.dumps({"embeddings": self.new_embeddings}), encoding="utf-8")
            args = SimpleNamespace(init=init, device="cpu", delta_arch=None, delta_w_adv=0.0, seed=1,
                                   expand_vocab_embeddings=embeddings, dry_run_target_kl=True,
                                   offline_pairs=[(out, init), (out, collector)])
            with (patch.object(trainer, "index_offline_games", return_value=([], [object()])),
                  patch.object(trainer, "sample_offline_games", return_value=[]),
                  patch.object(trainer, "dry_run_target_kl", return_value={}) as dry_run):
                trainer.train_exit_offline(args)
                _, references, vocab, _, _ = dry_run.call_args.args
                self.assertEqual(vocab, self.vocab | {"BE_EVENT_106": 3, "Z_NEW": 4})
                with torch.no_grad():
                    for path, original in ((init, model), (collector, prior)):
                        reference = references[path.resolve()]
                        self.assert_predictions_equal(original(self.batch(original.config, 0)),
                                                      reference(self.batch(reference.config, 3)))

                trainer.save_checkpoint(collector, prior, {"FIRST": 2, "SECOND": 1})
                with self.assertRaisesRegex(ValueError, "collector checkpoints must share their vocabulary"):
                    trainer.train_exit_offline(args)

    def test_offline_cli_trains_with_older_prefix_collector_and_anchor(self):
        learner, base_vocab = trainer.expand_model_vocab(self.model(), self.vocab, self.new_embeddings)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out, init, collector = root / "run", root / "init.pt", root / "collector.pt"
            trainer.save_checkpoint(init, learner, base_vocab)
            trainer.save_checkpoint(collector, self.model(), self.vocab)
            embeddings = root / "embeddings.json"
            embeddings.write_text(json.dumps({"embeddings": {"NEXT": [1.] * 256}}), encoding="utf-8")
            games = [DeltaFineTuningTest.game(seed, trajectory=True) for seed in (1, 10)]
            for game in games:
                [step] = game["Steps"]
                step["State"]["OwnDeck"] = [{"Id": "FIRST", "Count": 1}, {"Id": "Z_NEW", "Count": 1},
                                            {"Id": "NEXT", "Count": 1}]
                step.update(SearchQ=[0.7, 0.3], SearchVisits=[4, 2], RootValueLogit=0.0)
            (root / "rollout-mini.jsonl").write_text("".join(json.dumps(game) + "\n" for game in games), encoding="utf-8")
            argv = ["train_autostone.py", "exit", "--device", "cpu", "--out", str(out), "--init", str(init),
                    "--offline-pairs", f"{root}={collector}", "--anchor", str(collector), "--update-epochs", "1",
                    "--expand-vocab-embeddings", str(embeddings)]
            with patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
                trainer.main()

            metrics = json.loads((out / "exit-log.jsonl").read_text(encoding="utf-8"))
            self.assertEqual((metrics["train_games"], metrics["val_games"], metrics["search_policy_steps"]), (1, 1, 1))
            self.assertIsNotNone(metrics["target_kl"])
            _, trained_vocab = trainer.load_checkpoint(out / "best.pt", "cpu")
            self.assertEqual(trained_vocab, base_vocab | {"NEXT": 5})


class ValueMenuTest(unittest.TestCase):
    """ModelConfig.value_menu: zero-initialized legal-action branch of the value head."""

    @staticmethod
    def batches(config):
        with_actions = HistoryModeTest.state()
        with_actions.update(act_info=[[1, 1, 0, 0, 0], [2, 0, 0, 3, 1]], act_ids=[[1, 0], [0, 1]],
                            act_flags=[[0., 0., 0., 0.], [1., 0., 0., 0.]])
        no_actions = HistoryModeTest.state()
        return [trainer.pack_states(states, "cpu", config=config) for states in ([with_actions], [no_actions])]

    def test_attach_is_exact_and_menu_only_moves_value(self):
        config = HistoryModeTest.config("none")
        torch.manual_seed(3)
        base = trainer.AutoStoneNet(20, config).eval()
        vocab = {f"C{i}": i for i in range(1, 20)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            trainer.save_checkpoint(path, base, vocab)
            self.assertNotIn("value_menu", torch.load(path, weights_only=True)["config"])
            model, _ = trainer.load_checkpoint(path, "cpu", attach_value_menu=True)
            model.eval()
            self.assertTrue(model.config.value_menu)
            self.assertEqual(set(model.state_dict()) - set(base.state_dict()), {"value_menu.weight", "value_menu.bias"})
            batches = self.batches(config)
            with torch.no_grad():
                for batch in batches:
                    expected, actual = base(batch), model(batch)
                    for field in ("value_logit", "policy_logits", "aux_hp_diff", "aux_turns_left"):
                        self.assertTrue(torch.equal(expected[field], actual[field]), field)
                model.value_menu.weight.normal_()
                model.value_menu.bias.normal_()
                moved, still = model(batches[0]), model(batches[1])
                self.assertFalse(torch.equal(moved["value_logit"], base(batches[0])["value_logit"]))
                self.assertTrue(torch.equal(moved["policy_logits"], base(batches[0])["policy_logits"]))
                # A batch without action columns gets only value_menu(0) = bias, as its empty-menu rows do in
                # training: it moves with the bias but not with the weight.
                self.assertFalse(torch.equal(still["value_logit"], base(batches[1])["value_logit"]))
                model.value_menu.weight.normal_()
                self.assertTrue(torch.equal(model(batches[1])["value_logit"], still["value_logit"]))
                model.value_menu.bias.zero_()
                self.assertTrue(torch.equal(model(batches[1])["value_logit"], base(batches[1])["value_logit"]))
            # The value loss reaches the menu projection but not the policy's action features.
            model.zero_grad()
            model(batches[0])["value_logit"].sum().backward()
            self.assertTrue(model.value_menu.weight.grad.abs().sum() > 0)
            self.assertTrue(model.pol_act.weight.grad is None or not model.pol_act.weight.grad.any())
            # A checkpoint with the branch loads as stored, with or without the attach flag.
            trainer.save_checkpoint(Path(directory) / "menu.pt", model, vocab)
            for attach in (False, True):
                loaded, _ = trainer.load_checkpoint(Path(directory) / "menu.pt", "cpu", attach_value_menu=attach)
                for key, value in model.state_dict().items():
                    self.assertTrue(torch.equal(value, loaded.state_dict()[key]), key)


class OnlineAuxTargetTest(unittest.TestCase):
    def test_final_hp_and_weights(self):
        game = dict(Winner=1, Steps=[dict(Seat=1, OwnHp=20, OppHp=9), dict(Seat=2, OwnHp=3, OppHp=14)])
        self.assertEqual(trainer.final_hp(game), {1: 14, 2: 0})
        self.assertEqual(trainer.final_hp(dict(game, Winner=0)), {1: 14, 2: 3})
        args = SimpleNamespace(aux_weight=0.1, hp_aux_weight=None, turns_aux_weight=0.01)
        self.assertEqual(trainer.online_aux_weights(args), (0.1, 0.01))
        self.assertEqual(trainer.online_aux_weights(SimpleNamespace(aux_weight=0.2)), (0.2, 0.2))


class ReplyHeadTest(unittest.TestCase):
    def test_reply_turn_deltas_and_loss(self):
        events = [dict(Turn=1, IsOwn=True, Delta6=[1, 0, 0, 0, 0, 0]),
                  dict(Turn=2, IsOwn=False, Delta6=[0, -0.2, 0, 0, 0, 0.1]),
                  dict(Turn=2, IsOwn=False, Delta6=[0, -0.1, 0, 0.3, 0, 0]),
                  dict(Turn=3, IsOwn=True, Delta6=[0, 0, 1, 0, 0, 0])]
        totals = trainer.reply_turn_deltas(events)
        self.assertEqual(set(totals), {2})
        self.assertTrue(np.allclose(totals[2], [0, -0.3, 0, 0.3, 0, 0.1]))
        pred = torch.zeros((3, 12))
        targets = {"reply_rows": torch.tensor([0, 2]), "reply6": torch.tensor([[1.] * 6, [0.] * 6])}
        # mean half: smooth L1 of (1, 0) -> 0.25; pinball 0.9 on errors (1, 0) -> 0.45.
        self.assertAlmostEqual(trainer.reply_aux_loss({"reply6": pred}, targets).item(), 0.25, places=5)
        self.assertAlmostEqual(trainer.reply_aux_loss({"reply6": pred}, targets, 0.9).item(), 0.25 + 0.45, places=5)

    def test_effect_labels(self):
        # 12 recorded values: own mana left, ten changes, the opponent's mana left. Burn events carry none.
        event = lambda own, *values: dict(Turn=2, IsOwn=own, EventType=1, Delta6=[0] * 6, Effects=list(values))
        events = [event(False, .3, 0, -.3, .2, 0, .4, 0, 0, 0, 0, -.2, .7), dict(event(False), EventType=13, Effects=None),
                  event(False, 1, 0, -.1, .1, 0, 0, 0, .2, 0, .5, -.2, .1), event(True, .7, *[1] * 10, .9)]
        self.assertTrue(np.allclose(trainer.reply_turn_deltas(events, 11)[2], [.1, 0, -.4, .3, 0, .4, 0, .2, 0, .5, -.4]))
        self.assertTrue(np.allclose(trainer.event_effect(events[3], 11), [.7] + [1] * 10))
        # Several capped changes in one turn stay within the cap; the 6 old labels keep their sums.
        many = [dict(event(False, 0, 0, -6, 0, 0, 0, 0, 10, 0, 0, 0, .3), Delta6=[7] * 6) for _ in range(3)]
        self.assertTrue(np.allclose(trainer.reply_turn_deltas(many, 11)[2], [.3, 0, -10, 0, 0, 0, 0, 10, 0, 0, 0]))
        self.assertTrue(np.allclose(trainer.reply_turn_deltas(many)[2], [21] * 6))
        with self.assertRaises(ValueError):
            trainer.event_effect(dict(EventType=1, Delta6=[0] * 6), 11)
        torch.manual_seed(5)
        config = dataclasses.replace(HistoryModeTest.config("none"), reply_head=True)
        base = trainer.AutoStoneNet(20, config).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            trainer.save_checkpoint(path, base, {f"C{i}": i for i in range(1, 20)})
            self.assertNotIn("effect_labels", torch.load(path, weights_only=False)["config"])
            model, vocab = trainer.load_checkpoint(path, "cpu", effect_labels=11)
            model.eval()
            batch = trainer.pack_states([HistoryModeTest.state()], "cpu", config=config)
            with torch.no_grad():
                a, b = base(batch), model(batch)
            for field in ("value_logit", "policy_logits"):
                self.assertTrue(torch.equal(a[field], b[field]), field)
            # Rows 1-4 of both halves keep their place; mana, own hand and the new rows start at zero.
            torch.testing.assert_close(b["reply6"][0, [1, 2, 3, 4, 12, 13, 14, 15]], a["reply6"][0, [1, 2, 3, 4, 7, 8, 9, 10]])
            self.assertEqual(b["reply6"][0, [0, *range(5, 12), *range(16, 22)]].abs().max().item(), 0)
            trainer.save_checkpoint(Path(directory) / "new.pt", model, vocab)
            loaded, _ = trainer.load_checkpoint(Path(directory) / "new.pt", "cpu")
            self.assertEqual(loaded.config.effect_labels, 11)
        self.assertEqual(trainer.convert_effect_rows(torch.arange(1., 7), "delta_head.bias").tolist(), [0, 2, 3, 4, 5, 6] + [0] * 5)
        # A resumed optimizer: every other moment as saved, the two heads row by row.
        for net in (base, model):
            net.train()
        old, new = trainer.online_optimizer(base, 1e-4), trainer.online_optimizer(model, 1e-4)
        sum((p * torch.randn_like(p)).sum() for p in base.parameters()).backward()
        old.step()
        trainer.restore_online_optimizer(new, old.state_dict(), model)
        before, after = dict(base.named_parameters()), dict(model.named_parameters())
        for name, param in after.items():
            for key in ("exp_avg", "exp_avg_sq", "step"):
                x, y = old.state[before[name]][key], new.state[param][key]
                torch.testing.assert_close(y, x if x.shape == y.shape else trainer.convert_effect_rows(x, name), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            trainer.convert_effect_rows(torch.zeros(6), "value_head.5.bias")

    def test_card_options(self):
        """Choose-one / either-side options and the halves of assembled cards: nothing changes when attached, and both
        can be told apart once the new layers move."""
        cards = ["EDR_872", "EDR_872A", "EDR_872B", "CAP_004", "CAP_004a", "CAP_004b", "EDR_820", "EDR_820a", "EDR_820b",
                 "CORE_EX1_160", "EX1_160a", "EX1_160b", "HALF_1", "HALF_2", "CORE_ONY_018", "ONY_018t"]
        vocab = {card: i for i, card in enumerate(cards, 1)}
        table = trainer.option_card_ids(vocab)
        self.assertEqual({card: table[i].tolist() for card, i in vocab.items() if table[i].any()},
                         {"EDR_872": [2, 3], "CAP_004": [5, 6], "EDR_820": [8, 9], "CORE_EX1_160": [11, 12]})
        config = trainer.AutoConfig(v2_shape=(6, 2, 3, 2, 1), d_model=16, n_heads=2, ffn_dim=32, state_layers=1,
                                    history_mode="none", history_layers=0, policy_hidden=8, value_hidden=8, sem_dim=16,
                                    emb_dim=16, use_omniscient_critic=False, mask_eot_dead_features=True,
                                    eot_mask_version=3, feature_layout=2, value_menu=True)
        torch.manual_seed(5)
        base = trainer.AutoStoneNet(len(vocab) + 1, config).eval()
        branch = trainer.NUMBERS.index("branch")
        with torch.no_grad():  # EDR_872: one row for the first option, two for the second; EDR_820a has a row of its own
            base.effects.ids.copy_(torch.tensor([1, 8]))
            base.effects.fields.copy_(torch.tensor([[[1, 2], [3, 0], [4, 0]], [[5, 0], [0, 0], [0, 0]]]))
            base.effects.numeric[0, :, branch] = torch.tensor([1., 2., 2.]).log1p()
            torch.nn.init.normal_(base.value_menu.weight, std=.1)
            torch.nn.init.normal_(base.pol_head2.weight, std=1.)
        token = lambda card, comps=(), slot=0: dict(CardId=card, Zone=3, Slot=slot, Attrs=[.4], CompIds=list(comps),
                                                    CompRoles=[2] * len(comps))
        action = lambda src, choice, kind=0, card=None: dict(
            ActionType=kind, SourceTokenIdx=src, TargetTokenIdx=-1, Position=0, ChooseOne=choice, SourceCardId=card,
            **dict.fromkeys(trainer.ACTION_FLAGS, 0))
        sample = dict(State=dict(OwnDeck=[], OppPlayed=[], Dense108=[.3], Turn=3, Tokens=[
            token("EDR_872"), token("CAP_004", slot=1), token("HALF_1", ("HALF_1", "HALF_2"), 2),
            token("HALF_1", ("HALF_2", "HALF_1"), 2)]), Seat=1, Turn=3,
            Actions=[action(1, 1), action(1, 2), action(2, 1), action(2, 2), action(-1, 1, card="EDR_820"),
                     action(-1, 2, card="EDR_820"), action(3, -1), action(4, -1),  # tokens count from 1
                     action(1, 0, trainer.MULLIGAN_ACTION), action(1, 1, trainer.MULLIGAN_ACTION)])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer.save_checkpoint(root / "base.pt", base, vocab, ema=dict(decay=.9, weight=2., iteration=4))
            self.assertNotIn("card_options", torch.load(root / "base.pt", weights_only=False)["config"])
            model, _ = trainer.load_checkpoint(root / "base.pt", "cpu", card_options=True)
            model.eval()
            batch = trainer.pack_states([trainer.encode_state(sample, vocab, config=config)], "cpu", config=config)
            source = batch["act_info"][0, :, 1].tolist()
            self.assertEqual(batch["tok_ids"][0, [source[0] - 1, source[2] - 1]].tolist(), [1, 4])
            with torch.no_grad():
                a, b = base(batch), model(batch)
                for field in ("value_logit", "policy_logits"):
                    torch.testing.assert_close(b[field], a[field], rtol=0, atol=1e-6)
                # The rows of EDR_872's branches became the rows of its two options.
                self.assertEqual(model.effects.ids.tolist(), [1, 8, 2, 3])
                self.assertEqual(model.effects.fields[2:].tolist(), [[[1, 2], [0, 0], [0, 0]], [[3, 0], [4, 0], [0, 0]]])
                old, new = base.card_table(), model.card_table()
                same = [i for i in range(len(old)) if i not in (2, 3)]
                torch.testing.assert_close(new[same], old[same], rtol=0, atol=1e-6)
                self.assertGreater((new[2:4] - old[2:4]).abs().amax(1).min(), 1e-3)
                # Halves in the other order are the same until half_proj moves.
                torch.testing.assert_close(b["policy_logits"][0, 6], b["policy_logits"][0, 7], rtol=0, atol=1e-6)
                torch.nn.init.normal_(model.half_proj.weight, std=5.)
                c = model(batch)["policy_logits"][0]
                self.assertGreater((c[6] - c[7]).abs(), 1e-4)
                model.half_proj.weight.zero_()
                torch.nn.init.normal_(model.option_proj.weight, std=.5)
                moved = (model(batch)["policy_logits"][0] - b["policy_logits"][0]).abs().gt(1e-6).tolist()
            self.assertEqual(moved[6:], [False] * 4)  # no option, and keep / replace of the mulligan
            self.assertGreaterEqual(sum(moved[:6]), 4)
            # An old EMA and an old optimizer go on in the new model.
            args = SimpleNamespace(ema_decay=.9, ema_keep_every=5, out=root, start_iter=5)
            (root / "base.pt").rename(root / "ema.pt")
            ema = trainer.OnlineEma(model, args, True, vocab=vocab)
            self.assertEqual((ema.weight, ema.model.option_proj.weight.abs().max().item()), (2., 0.))
            self.assertTrue(torch.equal(ema.model.pol_act.weight, base.pol_act.weight))
            trainer.save_checkpoint(root / "new.pt", model, vocab)
            loaded, _ = trainer.load_checkpoint(root / "new.pt", "cpu", card_options=True)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.state_dict()[key]), key)
        base.train(), model.train()
        old, new = trainer.online_optimizer(base, 1e-4), trainer.online_optimizer(model, 1e-4)
        sum((p * torch.randn_like(p)).sum() for p in base.parameters()).backward()
        old.step()
        trainer.restore_online_optimizer(new, old.state_dict(), model)
        before, added = dict(base.named_parameters()), []
        for name, param in model.named_parameters():
            if name in before:
                self.assertTrue(torch.equal(new.state[param]["exp_avg"], old.state[before[name]]["exp_avg"]), name)
            else:
                added.append(name)
                self.assertNotIn(param, new.state)
        self.assertEqual(sorted(added), ["half_proj.weight", "option_proj.weight"])
        # A later resume of the new run has their moments.
        sum((p * torch.randn_like(p)).sum() for p in model.parameters()).backward()
        new.step()
        again = trainer.online_optimizer(model, 1e-4)
        trainer.restore_online_optimizer(again, new.state_dict(), model)
        self.assertTrue(torch.equal(again.state[model.option_proj.weight]["exp_avg"], new.state[model.option_proj.weight]["exp_avg"]))

    def test_attach_keeps_other_outputs(self):
        config = HistoryModeTest.config("none")
        torch.manual_seed(5)
        base = trainer.AutoStoneNet(20, config).eval()
        vocab = {f"C{i}": i for i in range(1, 20)}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            trainer.save_checkpoint(path, base, vocab)
            model, _ = trainer.load_checkpoint(path, "cpu", attach_reply_head=True)
            model.eval()
            self.assertEqual(set(model.state_dict()) - set(base.state_dict()),
                             {f"reply_head.{n}" for n in model.reply_head.state_dict()})
            batch = trainer.pack_states([HistoryModeTest.state()], "cpu", config=config)
            with torch.no_grad():
                a, b = base(batch), model(batch)
            for field in ("value_logit", "policy_logits", "aux_hp_diff", "aux_turns_left"):
                self.assertTrue(torch.equal(a[field], b[field]), field)
            self.assertEqual(tuple(b["reply6"].shape), (1, 12))
            trainer.save_checkpoint(Path(directory) / "reply.pt", model, vocab)
            loaded, _ = trainer.load_checkpoint(Path(directory) / "reply.pt", "cpu")
            self.assertTrue(loaded.config.reply_head)

    def test_mulligan_head_zero_start_and_replace_only(self):
        config = HistoryModeTest.config("none")
        torch.manual_seed(6)
        base = trainer.AutoStoneNet(20, config).eval()
        vocab = {f"C{i}": i for i in range(1, 20)}
        state = HistoryModeTest.state()
        # keep / replace for the hand card at token 1, and an ordinary action from the same card.
        state["act_info"] = np.array([[trainer.MULLIGAN_ACTION, 1, -1, -1, 0], [trainer.MULLIGAN_ACTION, 1, -1, -1, 1],
                                      [0, 1, -1, 0, 0]], dtype=np.int32)
        state["act_ids"] = np.zeros((3, 2), dtype=np.int32)
        state["act_flags"] = np.zeros((3, len(trainer.ACTION_FLAGS)), dtype=np.float32)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            trainer.save_checkpoint(path, base, vocab)
            model, _ = trainer.load_checkpoint(path, "cpu", attach_mull_head=True)
            model.eval()
            self.assertEqual(set(model.state_dict()) - set(base.state_dict()),
                             {f"mull_head.{n}" for n in model.mull_head.state_dict()})
            batch = trainer.pack_states([state], "cpu", config=config)
            with torch.no_grad():
                a, b = base(batch), model(batch)
            for field in ("value_logit", "policy_logits"):
                self.assertTrue(torch.equal(a[field], b[field]), field)
            b = model(batch)["policy_logits"]
            b[0, 1].backward()
            self.assertGreater(model.mull_head[-1].weight.grad.abs().sum().item(), 0)
            with torch.no_grad():
                model.mull_head[-1].bias.fill_(2.0)
                c = model(batch)["policy_logits"]
            start = a["policy_logits"]
            self.assertTrue(torch.allclose(c[0, 1] - start[0, 1], torch.tensor(2.0)))
            self.assertTrue(torch.equal(c[0, [0, 2]], start[0, [0, 2]]))
            trainer.save_checkpoint(Path(directory) / "mull.pt", model, vocab)
            loaded, _ = trainer.load_checkpoint(Path(directory) / "mull.pt", "cpu")
            self.assertTrue(loaded.config.mull_head)
            groups = trainer.online_optimizer(loaded, 1e-4).param_groups
            self.assertEqual([len(g["params"]) for g in groups if g.get("mull")], [len(list(loaded.mull_head.parameters()))])
            args = SimpleNamespace(mull_head_lr_mult=5.0, mull_head_lr_decay_iters=0)
            self.assertEqual([trainer.mull_head_lr_scale(args, i) for i in (1, 50)], [5.0, 5.0])
            args.mull_head_lr_decay_iters = 4
            self.assertEqual([trainer.mull_head_lr_scale(args, i) for i in (1, 3, 5, 9)], [5.0, 3.0, 1.0, 1.0])

    def test_enemy_archetype_reaches_the_mulligan_head_only(self):
        from make_archetypes import build
        from to_mull_decks import convert
        config = trainer.replace(HistoryModeTest.config("none"), mull_head=True, value_menu=True)
        torch.manual_seed(7)
        base = trainer.AutoStoneNet(20, config).eval()
        torch.nn.init.normal_(base.mull_head[-1].weight)
        torch.nn.init.normal_(base.value_menu.weight, std=.1)
        vocab = {f"C{i}": i for i in range(1, 20)}

        def batch(enemy):
            state = HistoryModeTest.state()
            state["act_info"] = np.array([[trainer.MULLIGAN_ACTION, 1, -1, -1 - enemy, 0],
                                          [trainer.MULLIGAN_ACTION, 1, -1, -1 - enemy, 1], [0, 1, -1, 0, 0]], dtype=np.int32)
            state["act_ids"] = np.zeros((3, 2), dtype=np.int32)
            state["act_flags"] = np.zeros((3, len(trainer.ACTION_FLAGS)), dtype=np.float32)
            return trainer.pack_states([state], "cpu", config=config)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            trainer.save_checkpoint(root / "base.pt", base, vocab)
            stored = torch.load(root / "base.pt", weights_only=False)
            self.assertNotIn("mull_decks", stored["config"])
            torch.save(convert(stored, 8), root / "new.pt")
            model, _ = trainer.load_checkpoint(root / "new.pt", "cpu")
            model.eval()
            same = lambda a, b: all(torch.equal(a[k], b[k]) for k in ("value_logit", "policy_logits"))
            with torch.no_grad():
                old = base(batch(0))
                self.assertTrue(same(old, model(batch(0))) and same(old, model(batch(5))))  # table still zero
                model.mull_deck.weight[5] = 1.
                self.assertTrue(same(old, model(batch(0))) and same(old, model(batch(4))))
                told = model(batch(5))
                self.assertTrue(torch.equal(told["value_logit"], old["value_logit"]))  # the value does not see it
                moved = told["policy_logits"][0] != old["policy_logits"][0]
                self.assertEqual(moved.tolist(), [False, True, False])
                for ops in (("actions",), ("actions", "split")):  # the forms the trainer uses
                    model.ppo_fast_ops = ops
                    torch.testing.assert_close(model(batch(5))["policy_logits"], told["policy_logits"])
                model.ppo_fast_ops = ()
            model(batch(5))["policy_logits"][0, 1].backward()
            self.assertEqual(model.mull_deck.weight.grad.abs().sum(1).gt(0).nonzero().flatten().tolist(), [5])
            # The optimizer of a run without the table goes on, and so does a later one with it.
            first, second = trainer.online_optimizer(base, 1e-4), trainer.online_optimizer(model, 1e-4)
            sum((p * torch.randn_like(p)).sum() for p in base.parameters()).backward()
            first.step()
            trainer.restore_online_optimizer(second, first.state_dict(), model)
            before = dict(base.named_parameters())
            for name, param in model.named_parameters():
                if name == "mull_deck.weight":
                    self.assertNotIn(param, second.state)
                else:
                    self.assertTrue(torch.equal(second.state[param]["exp_avg"], first.state[before[name]]["exp_avg"]), name)
            second.zero_grad()
            sum((p * torch.randn_like(p)).sum() for p in model.parameters()).backward()
            second.step()
            again = trainer.online_optimizer(model, 1e-4)
            trainer.restore_online_optimizer(again, second.state_dict(), model)
            weight = model.mull_deck.weight
            self.assertTrue(torch.equal(again.state[weight]["exp_avg"], second.state[weight]["exp_avg"]))
        # Ids stay when decks and shares change.
        one = build({}, ["Zee Shaman #1", "Zee Shaman #2", "Blood DK"], {"Zee Shaman": 6., "Big Shaman": 2.})
        two = build(one, ["New Mage #1", "Zee Shaman #1"], {"New Mage": 1.})
        self.assertEqual({k: (v["id"], v["share"]) for k, v in two["archetypes"].items()},
                         {"Zee Shaman": (1, 0.), "Blood DK": (2, 0.), "New Mage": (3, 1.)})
        self.assertEqual(one["other"], {"SHAMAN": 2.})


class OpponentPoolMulliganTest(unittest.TestCase):
    def test_empty_pool_and_mulligan_groups(self):
        args = SimpleNamespace(self_weight=0.8, pool_weight=0.2, v6fast_weight=0, v5_weight=0, rollout_seeds=200)
        plan = list(trainer.opponent_shards(args, [], random.Random(1)))
        self.assertEqual([(name, count) for name, count, _ in plan], [("self", 200)])
        with tempfile.TemporaryDirectory() as directory:
            old, new = Path(directory) / "iter-0002.pt", Path(directory) / "iter-0010.pt"
            torch.save({"config": {}}, old)
            torch.save({"config": {"mull_policy": True}}, new)
            pool = [[old, 0.0, 0], [new, 0.0, 0]]
            plan = list(trainer.opponent_shards(args, pool, random.Random(1)))
            self.assertEqual(sum(count for _, count, _ in plan), 200)
            for name, count, history in plan:
                if name == "pool":
                    self.assertEqual(len(history), count)
                    self.assertEqual(len({trainer.checkpoint_mull_policy(str(e[0])) for e in history}), 1)
            self.assertEqual(sorted(trainer.checkpoint_mull_policy(str(e[0])) for e in pool), [False, True])


if __name__ == "__main__":
    unittest.main()


class ValueCalibrationTest(unittest.TestCase):
    """value_calibration_sums / value_calibration_metrics: per-round temperature of the sampling model's values."""

    @staticmethod
    def games(true_logits, temperature, seed=0):
        rng = np.random.default_rng(seed)
        games = []
        for z in true_logits:
            won = rng.random() < 1 / (1 + np.exp(-z))
            # One step per game; the recorded value is the true logit sharpened by `temperature`.
            games.append(dict(Winner=1 if won else 2,
                              Steps=[dict(Seat=1, OldValueProb=float(1 / (1 + np.exp(-z * temperature)))),
                                     dict(Seat=2)]))
        return games

    def test_recovers_overconfidence(self):
        z = np.random.default_rng(1).normal(0, 1.5, 20000)
        calibrated = trainer.value_calibration_metrics(trainer.value_calibration_sums(self.games(z, 1.0)))
        sharp = trainer.value_calibration_metrics(trainer.value_calibration_sums(self.games(z, 2.0)))
        self.assertAlmostEqual(calibrated["sampling_value_T"], 1.0, delta=0.1)
        self.assertAlmostEqual(sharp["sampling_value_T"], 2.0, delta=0.15)
        self.assertLess(sharp["sampling_value_bce_T"], sharp["sampling_value_bce"])
        self.assertEqual(sharp["sampling_value_rows"], 20000)  # steps without a value are skipped

    def test_rank_sums_add_up(self):
        z = np.random.default_rng(2).normal(0, 1.5, 4000)
        games = self.games(z, 1.7)
        whole = trainer.value_calibration_sums(games)
        parts = trainer.value_calibration_sums(games[:1500]) + trainer.value_calibration_sums(games[1500:])
        self.assertTrue(np.allclose(whole, parts))
        self.assertEqual(trainer.value_calibration_metrics(trainer.value_calibration_sums([])), {})


class BatchLoaderFailureTest(unittest.TestCase):
    def test_dead_worker_raises_instead_of_hanging(self):
        from concurrent.futures.process import BrokenProcessPool
        loader = trainer.BatchLoader({}, argparse.Namespace(), trainer.AutoConfig(), 2)
        processes = []
        started = time.monotonic()
        with self.assertRaises(BrokenProcessPool):
            with loader:
                for _ in loader.map(os._exit, [(1,), (1,), (1,)]):
                    pass
                processes = list(loader.pool._processes.values())
        self.assertLess(time.monotonic() - started, 60)
        self.assertIsNone(loader.pool)
        self.assertFalse(any(process.is_alive() for process in processes))
