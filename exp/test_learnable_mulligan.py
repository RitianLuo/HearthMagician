"""Learnable mulligan: per-card keep / replace steps (action type 11), their recording, and their use in PPO."""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

EXP = Path(__file__).resolve().parent
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

import autostone_gpu_server as server  # noqa: E402
import train_autostone as ta  # noqa: E402

KEPT, REPLACED, HAND_ZONE = 36, 37, 3


def mulligan_steps(game):
    return [step for step in game["Steps"] if ta.is_mulligan_step(step)]


class LearnableMulliganTests(unittest.TestCase):
    def test_policy_and_recorded_value_mulligan(self):
        worker = EXP / "bin/Release/net10.0/Experiment.dll"
        local_dotnet = Path.home() / ".dotnet" / ("dotnet.exe" if os.name == "nt" else "dotnet")
        dotnet = str(local_dotnet) if local_dotnet.is_file() else shutil.which("dotnet")
        if not worker.is_file() or not dotnet:
            self.skipTest("Build Experiment.csproj with the .NET 10 SDK first")
        torch.manual_seed(561)
        config = ta.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32, history_layers=1,
                               state_layers=1, policy_hidden=16, value_hidden=24, n_plan_tokens=1,
                               dropout=0.0, value_dropout=0.0, use_omniscient_critic=False)
        model = ta.AutoStoneNet(4, config).eval()
        vocab = {"GAME_005": 1, "UNKNOWN_SECRET": 2, "CS2_102": 3}
        options = ("first=6942100", "seeds=2", "workers=1", "temp=1", "rollout_k=1", "lethal_k=0", "lethal_ms=0",
                   "mull_draws=2", "include_privileged=0")

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1"}):
            tmp = Path(directory)
            ckpt = tmp / "tiny.pt"
            ta.save_checkpoint(ckpt, model, vocab)

            def rollout(name, *switches):
                out = tmp / f"{name}.jsonl"
                result = subprocess.run([dotnet, str(worker), "autostone-rollout", *options, f"model={spec}",
                                         f"out={out}", *switches], cwd=EXP.parent, text=True, capture_output=True,
                                        encoding="utf-8", errors="replace", timeout=300)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertEqual(json.loads(result.stdout.splitlines()[-1])["errors"], 0, result.stderr)
                games = [json.loads(line) for line in out.read_text(encoding="utf-8-sig").splitlines()]
                return sorted(games, key=lambda game: (game["Seed"], game["Seat"]))

            with ta.gpu_server(SimpleNamespace(port=0, device="cpu", bf16=False, compile=False), ckpt) as port:
                spec = server.gpu_spec(port, 0)
                policy = rollout("policy", "mull_mode=policy")
                plain = rollout("plain", "mull_mode=value")
                recorded = rollout("recorded", "mull_mode=value", "mull_record=1")

        # Policy mulligan: both recorded seats decide card by card before any other step, with sampling statistics,
        # and each step's hand marks the seat's earlier decisions.
        for game in policy:
            steps = mulligan_steps(game)
            self.assertEqual(game["Steps"][:len(steps)], steps)
            self.assertEqual({step["Seat"] for step in steps}, {1, 2})
            decided = {1: [], 2: []}
            for step in steps:
                self.assertEqual([a["ChooseOne"] for a in step["Actions"]], [0, 1])
                self.assertIsNotNone(step["OldLogProb"])
                self.assertIsNotNone(step["OldValueProb"])
                tokens = step["State"]["Tokens"]
                source = step["Actions"][0]["SourceTokenIdx"]
                self.assertEqual(tokens[source - 1]["Zone"], HAND_ZONE)
                self.assertEqual(tokens[source - 1]["CardId"], step["Actions"][0]["SourceCardId"])
                self.assertEqual(tokens[source - 1]["Attrs"][KEPT] + tokens[source - 1]["Attrs"][REPLACED], 0)
                marks = sorted(round(t["Attrs"][KEPT] + 2 * t["Attrs"][REPLACED])
                               for t in tokens if t["Zone"] == HAND_ZONE)
                own = decided[step["Seat"]]
                # Forced keeps (Quests) are marked kept from the start, so a seat may show extra kept marks.
                self.assertGreaterEqual(marks.count(1), own.count(0))
                self.assertEqual(marks.count(2), own.count(1))
                own.append(step["ChosenIdx"])
            for step in game["Steps"][len(steps):]:
                for token in step["State"]["Tokens"]:
                    if token["Zone"] == HAND_ZONE:
                        self.assertEqual(token["Attrs"][KEPT] + token["Attrs"][REPLACED], 0)

        # Recording the value mulligan changes nothing in the game and adds teacher steps without OldLogProb.
        self.assertFalse(any(mulligan_steps(game) for game in plain))
        for with_steps, without in zip(recorded, plain):
            steps = mulligan_steps(with_steps)
            self.assertTrue(steps)
            self.assertTrue(all(step.get("OldLogProb") is None for step in steps))
            self.assertEqual({**with_steps, "Steps": with_steps["Steps"][len(steps):]}, without)

        # Training: mulligan steps get no Delta6 target, take part in PPO, and teacher steps are distilled.
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(sys, "argv", ["train_autostone.py", "ppo", "--init", "i.pt", "--out", directory,
                                           "--device", "cpu"]), \
                patch.object(ta, "train_online", side_effect=lambda parsed: captured.setdefault("args", parsed)):
            captured = {}
            ta.main()
        args = captured["args"]
        self.assertEqual((args.mull_mode, args.mull_teacher_iters, args.mull_distill_weight), ("policy", 0, 1.0))
        _, rows = ta.encode_trajectory(policy[0], vocab, args, config=config)
        for row in rows:
            if row[9] == 0 and ta.is_mulligan_step(policy[0]["Steps"][row[10]]):
                self.assertIsNone(row[13])
        for games, teacher in ((policy, False), (recorded, True)):
            learner = ta.AutoStoneNet(4, config)
            learner.load_state_dict(model.state_dict())
            optimizer = ta.online_optimizer(learner, 0.01)
            adv, _ = ta.grouped_advantages(games, 1)
            metrics = ta.online_update(learner, learner, None, optimizer, games, vocab, args, adv, 0.0, 0.0, None,
                                       epochs=1)
            steps = sum(len(mulligan_steps(game)) for game in games)
            self.assertEqual(metrics[0]["mull_distill_steps"], steps if teacher else 0)
            self.assertTrue(np.isfinite(metrics[0]["mull_distill_loss"]))
            if teacher:
                self.assertGreater(metrics[0]["mull_distill_loss"], 0)


if __name__ == "__main__":
    unittest.main()
