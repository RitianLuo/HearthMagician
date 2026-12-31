"""Two Gloo ranks, real AutoStone worker and inference, warmup, PPO and resume."""
import subprocess
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import random
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))
import train_autostone as ta
from ppo_ddp import Team


def worker(rank, port, path, dotnet, resume, world=2):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world), LOCAL_WORLD_SIZE=str(world),
                      MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), USE_LIBUV="0")
    root = Path(path)
    common = ["train_autostone.py", "ppo", "--ddp", "--device", "cpu", "--dotnet", dotnet,
              "--decks", "pool", "--out", path, "--total-iters", "4" if world > 2 else "3", "--workers", "2",
              "--rollout-seeds", "4", "--batch-games", "4", "--update-epochs", "2",
              "--mull-draws", "1", "--value-warmup-iters", "1", "--mull-mode", "policy",
              "--mull-teacher-iters", "2", "--pool-weight", "0.5", "--self-weight", "0.5",
              "--delta6-aux-weight", "0.1", "--reply-aux-weight", "0.05", "--rules-aux-weight", "0.1",
              "--ema-decay", "0.9", "--ema-keep-every", "2"]
    original_step = ta.finish_optimizer_step
    calls = []

    def checked_step(model, optimizer, device):
        original_step(model, optimizer, device)
        params = torch.nn.utils.parameters_to_vector(model.parameters()).detach()
        reference = params.clone()
        dist.broadcast(reference, 0)
        torch.testing.assert_close(params, reference, rtol=0, atol=0)
        calls.append(1)

    # The resumed round uses decision-level minibatches (the planned formal setting).
    extra = (["--iterations", "1", "--resume", str(root/f"iter-{resume:04d}.pt"), "--batch-mode", "decisions",
              "--batch-decisions", "16", "--accumulate", "2", "--effect-labels", "11"] if resume else
             ["--iterations", "2", "--init", str(root/"tiny.pt")])
    with patch.object(sys, "argv", common + extra), patch.object(
            ta, "finish_optimizer_step", checked_step):
        ta.main()
    assert calls


CONFIG = dict(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32, history_layers=1, state_layers=1,
              policy_hidden=16, value_hidden=16, dropout=0, value_dropout=0, use_omniscient_critic=False)


def synthetic_games():
    """Games of different lengths, so in-turn value weights (1/sqrt(steps)) differ between the two ranks."""
    def state(value, turn):
        return dict(OwnDeck=[], OppPlayed=[], Tokens=[], Dense108=[value], Turn=turn)

    def game(seed, winner, n):
        event = dict(EventType=1, IsOwn=1, TargetSide=0, TurnStep=0, Turn=1, Delta6=[1, 0, 0, 0, 0, 0])
        actions = [dict(ActionType=action, SourceTokenIdx=-1, TargetTokenIdx=-1, Position=0, ChooseOne=0,
                        **dict.fromkeys(ta.ACTION_FLAGS, 0)) for action in (ta.END_TURN, 0)]
        steps = [dict(Seat=1 + turn % 2, Turn=turn, State=state(seed / 20 + turn / 10, turn), EventCursor=0,
                      Actions=actions, ChosenIdx=(seed + turn) % 2, OldLogProb=-0.6 - turn / 10,
                      OldValueProb=0.4 + turn / 20) for turn in range(1, n + 1)]
        eots = [dict(Seat=1, Turn=1, State=state(seed / 30, 1), EventCursor=1)]
        turn0 = [dict(Seat=seat, Turn=0, State=state(0.0, 0), EventCursor=0) for seat in (1, 2)]
        return dict(Seed=seed, Seat=1, Winner=winner, Turns=n, EventsSeat1=[event], EventsSeat2=[], Steps=steps,
                    EotSamples=eots, Turn0Samples=turn0)

    return [game(1, 1, 6), game(2, 2, 5), game(3, 2, 1), game(4, 1, 2)]


def ppo_args():
    captured = {}
    with tempfile.TemporaryDirectory() as directory, \
            patch.object(sys, "argv", ["train_autostone.py", "ppo", "--init", "i.pt", "--out", directory,
                                       "--device", "cpu"]), \
            patch.object(ta, "train_online", side_effect=lambda args: captured.setdefault("args", args)):
        ta.main()
    return captured["args"]


def update_gradients(args, games, team=None, config=CONFIG):
    """One PPO minibatch on these games; returns the (synchronized) gradients instead of stepping."""
    torch.manual_seed(5)
    model = ta.AutoStoneNet(1, ta.AutoConfig(**config))
    learner = team.wrap(model) if team else None
    grads = {}

    def capture(model_, optimizer, loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grads.update({k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None})

    encoded = ta.encode_games(games, {}, args, config=model.config)
    adv, _ = ta.grouped_advantages(games, 1)
    with patch.object(ta, "optimize", capture):
        ta.online_update(model, model, None, ta.online_optimizer(model, 0.01), games, {}, args, adv, 0.0, 0.0, None,
                         epochs=1, encoded=encoded, team=team, learner=learner)
    return grads


FLAT = dict(CONFIG, history_mode="none")  # decision-level minibatches need a model that reads no history


def decision_gradients(args, games, steps_target, team=None):
    """The same update with decision-level minibatches (one optimizer step per minibatch; gradients summed)."""
    torch.manual_seed(5)
    model = ta.AutoStoneNet(1, ta.AutoConfig(**FLAT))
    learner = team.wrap(model) if team else None
    grads = {}

    def capture(model_, optimizer, loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        for k, p in model.named_parameters():
            if p.grad is not None:
                grads[k] = grads.get(k, 0) + p.grad.clone()

    encoded = ta.encode_games(games, {}, args, config=model.config)
    targets = ta.ppo_row_targets(games, encoded, args)
    plan = ta.decision_minibatches(games, encoded, steps_target, random.Random(3), team)
    with patch.object(ta, "optimize", capture):
        for parts in plan:
            fixed = tuple(np.concatenate([targets[g][k][rows] for g, rows in parts]) for k in range(2))
            ta.online_update(model, model, None, ta.online_optimizer(model, 0.01), [games[g] for g, _ in parts], {},
                             args, np.zeros(len(parts)), 0.0, 0.0, None, epochs=1,
                             encoded=[ta.slice_encoded(encoded[g], rows, True) for g, rows in parts],
                             team=team, learner=learner, fixed_targets=fixed)
    return grads, plan, encoded


def accumulated_gradients(args, games, pieces, team=None, config=None, separate=False, prepack=False):
    """One decision-level step on every row, computed in `pieces` parts: (gradients at the step, metrics, plan)."""
    torch.manual_seed(5)
    model = ta.AutoStoneNet(1 if config is None else len(CARDS) + 1, ta.AutoConfig(**(config or FLAT)))
    if team:
        team.wrap(model)
    grads, steps = {}, []

    def capture(model_, optimizer, device):
        steps.append(1)
        grads.update({k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None})

    encoded = ta.encode_games(games, CARDS if config else {}, args, privileged=model.config.use_omniscient_critic,
                              config=model.config)
    targets = ta.ppo_row_targets(games, encoded, args)
    everything = [(g, list(range(len(rows)))) for g, (_, rows) in enumerate(encoded)]
    split, only = ta.split_rows(everything, pieces), [{}] * pieces
    if separate:
        (value, policy), = ta.split_minibatches(games, encoded, 10**6, random.Random(3), team)
        split = [p for own in (value, policy) for p in ta.split_rows(own, pieces)]
        only = [dict(only=kind) for kind in ("value", "policy") for _ in range(pieces)]
    calls = []
    if prepack:
        packed_round = ta.PackedRound.from_encoded(encoded, args.device, "cpu", False, model.config)
        flat = tuple(np.concatenate(column) for column in zip(*targets))
    for piece, own in zip(split, only):
        fixed = tuple(np.concatenate([targets[g][k][rows] for g, rows in piece]) for k in range(2))
        if prepack:
            index = packed_round.row_indices(piece)
            for column, expected in zip(flat, fixed):
                np.testing.assert_array_equal(column[index], expected)
            own = dict(own, packed=packed_round.subset(piece, index=index, policy_only=own.get("only") == "policy"))
        calls.append(lambda part, parts, piece=piece, fixed=fixed, own=own: ta._online_update_steps(
            model, model, None, None, [games[g] for g, _ in piece], {}, args, np.zeros(len(piece)), 0.0, 0.0, None,
            epochs=1, encoded=[ta.slice_encoded(encoded[g], rows, True) for g, rows in piece],
            team=team, fixed_targets=fixed, piece=part, pieces=parts, **own))
    with patch.object(ta, "finish_optimizer_step", capture), \
            patch.object(ta, "optimize", lambda m, o, *rest, real=ta.optimize: real(m, SimpleNamespace(
                zero_grad=lambda set_to_none: m.zero_grad(set_to_none=set_to_none)), *rest)):
        metrics = ta.accumulated_update(calls, args.adv_norm, team)
    assert len(steps) == 1, "one optimizer step per minibatch"
    return grads, metrics, split


def accumulate_worker(rank, port, args, path):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), USE_LIBUV="0")
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        games = synthetic_games()
        team = Team(rank, "cpu")
        grads, metrics, _ = accumulated_gradients(args, games[:2] if rank == 0 else games[2:], 2, team)
        updates = [metrics]
        team.reduce_epoch(updates)
        gathered = [None, None]
        dist.all_gather_object(gathered, grads)
        assert all(torch.equal(gathered[0][k], gathered[1][k]) for k in grads), "ranks hold different gradients"
        if rank == 0:
            torch.save((grads, updates[0]), path)
    finally:
        dist.destroy_process_group()


CENTRAL = dict(FLAT, use_omniscient_critic=True, priv_residual=True)
CENTRAL_ATTN = dict(CENTRAL, priv_attn=True)


def priv_last(model):
    """The central critic's zero-initialized last layer."""
    return model.priv_critic.mlp[-1] if model.config.priv_attn else model.priv_critic[-1]
CARDS = {"A": 1, "B": 2}


def privileged_games():
    """synthetic_games with the opponent's hand and deck on every decision (include_privileged)."""
    games = synthetic_games()
    for game in games:
        for step in game["Steps"]:
            step["OppHandIds"] = ["A", "B"][:1 + step["Turn"] % 2]
            step["OppDeckCounts"] = [dict(Id="A", Count=1 + step["Turn"] % 3), dict(Id="B", Count=1)]
    return games


def central_args():
    args = ppo_args()
    args.omniscient_critic, args.batch_mode = True, "decisions"
    return args


def central_gradients(args, games, team=None, config=CENTRAL):
    """One decision-level minibatch holding every row, central critic on: summed (synchronized) gradients."""
    torch.manual_seed(5)
    model = ta.AutoStoneNet(len(CARDS) + 1, ta.AutoConfig(**config))
    if config.get("priv_attn"):
        with torch.no_grad():
            priv_last(model).weight.normal_(std=0.5)  # a correction that is not zero, so the baseline matters
    learner = team.wrap(model) if team else None
    grads = {}

    def capture(model_, optimizer, loss):
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grads.update({k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None})

    encoded = ta.encode_games(games, CARDS, args, privileged=True, config=model.config)
    private = ta.private_row_values(model, encoded, args)
    targets = ta.ppo_row_targets(games, encoded, args, private=private)
    parts = [(g, list(range(len(rows)))) for g, (_, rows) in enumerate(encoded)]
    fixed = tuple(np.concatenate([targets[g][k][rows] for g, rows in parts]) for k in range(2))
    with patch.object(ta, "optimize", capture):
        ta.online_update(model, model, None, ta.online_optimizer(model, 0.01), games, CARDS, args,
                         np.zeros(len(games)), 0.0, 0.0, None, epochs=1,
                         encoded=[ta.slice_encoded(encoded[g], rows, True) for g, rows in parts],
                         team=team, learner=learner, fixed_targets=fixed)
    return grads


def central_worker(rank, port, args, path, config=CENTRAL):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), USE_LIBUV="0")
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        games = privileged_games()
        grads = central_gradients(args, games[:2] if rank == 0 else games[2:], Team(rank, "cpu"), config)
        if rank == 0:
            torch.save(grads, path)
    finally:
        dist.destroy_process_group()


def gradient_worker4(rank, port, args, path):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), USE_LIBUV="0")
    dist.init_process_group("gloo", rank=rank, world_size=4)
    try:
        team = Team(rank, "cpu", 4)
        grads = update_gradients(args, synthetic_games()[rank:rank + 1], team, FLAT)
        actual, plan, _ = decision_gradients(args, synthetic_games()[rank:rank + 1], 10**6, team)
        assert len(plan) == 1
        if rank == 0:
            torch.save((grads, actual), path)
    finally:
        dist.destroy_process_group()


def gradient_worker(rank, port, args, path, config=CONFIG):
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), USE_LIBUV="0")
    dist.init_process_group("gloo", rank=rank, world_size=2)
    try:
        games = synthetic_games()
        grads = update_gradients(args, games[:2] if rank == 0 else games[2:], Team(rank, "cpu"), config)
        if rank == 0:
            torch.save(grads, path)
    finally:
        dist.destroy_process_group()


class DistributedPPO(unittest.TestCase):
    def test_no_history_ppo_keeps_supervision_without_encoding_events(self):
        games = synthetic_games()
        events = games[0]["EventsSeat1"]
        games[0]["EventsSeat2"] = [dict(events[0])]  # seat 2 acts first on turn 1
        events.append(dict(events[0], IsOwn=0, Delta6=[0, 2, 0, 0, 0, 0]))
        args = ppo_args()
        cfg = ta.AutoConfig(**FLAT)
        full, expected = ta.trajectory_batch(games, {}, "cpu", args, config=ta.AutoConfig(**CONFIG))
        with patch.object(ta, "encode_events", side_effect=AssertionError), \
                patch.object(ta, "pack_history", side_effect=AssertionError):
            inputs, targets = ta.trajectory_batch(games, {}, "cpu", args, config=cfg)
        self.assertEqual(inputs[1:], (None, None, None))
        self.assertEqual(targets["delta6"][0, 0].item(), 1)
        self.assertEqual(targets["reply6"][0, 1].item(), 2)
        for key in ("delta6", "delta_rows", "reply6", "reply_rows", "chosen", "policy_rows", "weights"):
            torch.testing.assert_close(targets[key], expected[key], atol=0, rtol=0)
        model = ta.AutoStoneNet(1, cfg).eval()
        with torch.no_grad():
            torch.testing.assert_close(model.forward_game_trajectory(*inputs),
                                       model.forward_game_trajectory(*full), atol=0, rtol=0)
        games[0]["Steps"][0]["EventCursor"] = 100
        with self.assertRaisesRegex(ValueError, "Invalid EventCursor"):
            ta.trajectory_batch(games, {}, "cpu", args, config=cfg)

    def test_shard(self):
        plan = [("self", 3, None), ("pool", 1, ["a"]), ("v5", 2, None)]
        shards = [list(Team(i, "cpu").shard(plan)) for i in range(2)]
        for group in shards:
            self.assertEqual(sum(n for _, _, n, _ in group), 3)
        self.assertEqual(sorted(i for group in shards for start, _, n, _ in group
                                for i in range(start, start+n)), list(range(6)))

    def test_shard_any_number_of_ranks(self):
        plan = [("self", 23, None), ("pool", 14, list(range(14))), ("v5", 3, None)]
        for size in (2, 4, 5, 8):
            shards = [list(Team(i, "cpu", size).shard(plan)) for i in range(size)]
            self.assertEqual({sum(n for _, _, n, _ in group) for group in shards}, {40 // size})
            seeds = sorted(i for group in shards for start, _, n, _ in group for i in range(start, start + n))
            self.assertEqual(seeds, list(range(40)))
            for group in shards:
                for start, name, n, history in group:
                    if name == "pool":
                        self.assertEqual(history, list(range(start - 23, start - 23 + n)))

    def test_group_opponents_keeps_the_draw(self):
        pool = [[f"iter-{i:04d}.pt", 0, 0] for i in range(8)]
        args = SimpleNamespace(self_weight=.6, pool_weight=.2, v6fast_weight=0, v5_weight=0, ema_weight=.1,
                               r12a_weight=.1, r12a_ckpt="r12a.pt", _ema_path="ema.pt", rollout_seeds=1024)
        plans = []
        for grouped in (False, True):
            args.group_opponents, rng = grouped, random.Random(5)
            plans.append((dict((name, history) for name, _, history in ta.opponent_shards(args, pool, rng)),
                          rng.random()))
        (mixed, after), (grouped, after_grouped) = plans
        self.assertEqual(after, after_grouped)
        names = [[entry[0] for entry in plan["pool"]] for plan in (mixed, grouped)]
        self.assertEqual(ta.Counter(names[0]), ta.Counter(names[1]))
        changes = [sum(a != b for a, b in zip(order, order[1:])) for order in names]
        self.assertGreater(changes[0], 100)
        self.assertEqual(changes[1], 9)  # ten opponents, one block each
        def models(plan, rank):
            return {entry[0] for _, _, _, h in Team(rank, "cpu", 8).shard([("pool", len(plan), plan)]) for entry in h}
        self.assertLessEqual(max(len(models(grouped["pool"], r)) for r in range(8)), 4)
        # Historical entries stay the pool's own objects: their win counts are updated in place.
        self.assertTrue(all(any(e is p for p in pool) for e in grouped["pool"] if len(e) == 3))

    def test_error_on_one_rank_ends_it_at_once(self):
        # A failed rank must report the error before its peer can hang in a collective.
        code = ("import sys, torch; from types import SimpleNamespace; import torch.distributed as dist; from ppo_ddp import launch\n"
                "args = SimpleNamespace(rollout_seeds=2, batch_games=2, expand_vocab_embeddings=None, omniscient_critic=False,\n"
                "                       batch_mode='games', port=0, device='cpu', mode='ppo', ddp=True)\n"
                "with launch(args) as team:\n"
                "    dist.barrier()\n"
                "    if team.rank == 0: raise RuntimeError('card is full')\n"
                "    dist.all_reduce(torch.zeros(1))\n")
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            port = probe.getsockname()[1]
        ranks = [subprocess.Popen([sys.executable, "-c", code], cwd=Path(__file__).parent, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, encoding="utf-8", errors="replace",
                                  env=dict(os.environ, RANK=str(r), LOCAL_RANK=str(r), WORLD_SIZE="2", LOCAL_WORLD_SIZE="2",
                                           MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), USE_LIBUV="0")) for r in range(2)]
        try:
            text = ranks[0].communicate(timeout=60)[0]
            self.assertEqual(ranks[0].returncode, 1, text)
            self.assertIn("RuntimeError: card is full", text)
        finally:
            for process in ranks:
                process.kill()
                process.wait()

    def test_server_share(self):
        from autostone_gpu_server import ServerPorts, server_share
        def shares(servers, procs):
            return [server_share(ServerPorts(range(1, servers + 1)), i, procs).all for i in range(procs)]
        self.assertEqual(shares(2, 4), [(1,), (1,), (2,), (2,)])
        self.assertEqual(shares(4, 2), [(1, 2), (3, 4)])
        self.assertEqual(shares(1, 3), [(1,)] * 3)
        self.assertEqual({p for share in shares(3, 4) for p in share}, {1, 2, 3})
        self.assertEqual({p for share in shares(5, 4) for p in share}, {1, 2, 3, 4, 5})

    @unittest.skipUnless(dist.is_gloo_available(), "Requires Gloo")
    def test_four_ranks_match_one_process(self):
        # One game per rank, with unequal rows: whole-game and decision-level minibatches equal one process.
        args = ppo_args()
        expected = update_gradients(args, synthetic_games(), config=FLAT)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "grads.pt"
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            mp.spawn(gradient_worker4, args=(port, args, str(path)), nprocs=4)
            for actual in torch.load(path):
                self.assertEqual(actual.keys(), expected.keys())
                for key, value in expected.items():
                    torch.testing.assert_close(actual[key], value, rtol=1e-4, atol=1e-6, msg=key)

    def test_global_weights(self):
        # Two uneven shards: policy, value and distillation each have different denominators.
        advantages = torch.tensor([2., 3., -1., 4., 5.])
        totals = torch.tensor([5, 7, 2, 0, advantages.sum(), advantages.square().sum()], dtype=torch.float64)
        w = torch.tensor(0.7, requires_grad=True)
        loss = 0.
        for rank, (a, n, t) in enumerate(((advantages[:2], 4, 0), (advantages[2:], 3, 2))):
            with patch.object(dist, "all_reduce", side_effect=lambda x: x.copy_(totals)):
                norm, scale, mean, std = Team(rank, "cpu").batch(a, n, t, True)
            loss = loss + (scale[0] * (norm * a * w).mean() +
                           scale[1] * (rank + w)**2 + scale[2] * (w - 1)**2) / 2
        ref = ((advantages - advantages.mean()) / advantages.std() * advantages * w).mean()
        ref = ref + (4*w*w + 3*(1+w)**2)/7 + (w-1)**2
        torch.testing.assert_close(torch.autograd.grad(loss, w)[0], torch.autograd.grad(ref, w)[0])

    @unittest.skipUnless(dist.is_gloo_available(), "Requires Gloo")
    def test_two_ranks_match_one_process(self):
        # The same four games in one process, or split 2 + 2 over two ranks: identical gradients.
        args = ppo_args()
        expected = update_gradients(args, synthetic_games())
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "grads.pt"
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            mp.spawn(gradient_worker, args=(port, args, str(path)), nprocs=2)
            actual = torch.load(path)
        self.assertEqual(actual.keys(), expected.keys())
        for key, value in expected.items():
            torch.testing.assert_close(actual[key], value, rtol=1e-4, atol=1e-6, msg=key)

    def test_accumulated_step_matches_the_whole_step(self):
        """--accumulate: N parts, on one process or on two ranks, give the unsplit step's gradients and metrics."""
        args = ppo_args()
        args.batch_mode = "decisions"
        games = synthetic_games()
        expected, whole, _ = accumulated_gradients(args, games, 1)
        reference, _, _ = decision_gradients(args, games, 10**6)
        results = {pieces: accumulated_gradients(args, games, pieces) for pieces in (2, 3)}
        self.assertEqual([len(split) for _, _, split in results.values()], [2, 3])
        results = {k: v[:2] for k, v in results.items()}
        if dist.is_gloo_available():
            with tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "grads.pt"
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                mp.spawn(accumulate_worker, args=(port, args, str(path)), nprocs=2)
                results["ddp"] = torch.load(path, weights_only=False)
        results["whole"] = (reference, whole)
        for name, (grads, metrics) in results.items():
            with self.subTest(name):
                self.assertEqual(grads.keys(), expected.keys())
                for key, value in expected.items():
                    torch.testing.assert_close(grads[key], value, rtol=1e-4, atol=1e-6, msg=key)
                for key in ("pg_loss", "vf_loss", "entropy", "approx_kl", "clip_frac", "policy_steps",
                            "adv_raw_mean", "adv_raw_std"):
                    self.assertAlmostEqual(metrics[key], whole[key], places=5, msg=key)
        # The multi-horizon head and the central critic, each in one and in three parts.
        args.horizon_aux_weight = 0.1
        gammas = (0.6, 0.8, 0.95)
        central = central_args()
        for name, arm_args, arm_games, config in (
                ("horizon", args, games, dict(FLAT, horizon_gammas=gammas)),
                ("central", central, privileged_games(), CENTRAL_ATTN)):
            with self.subTest(name):
                (expected, whole, _), (grads, metrics, _) = (
                    accumulated_gradients(arm_args, arm_games, pieces, config=config) for pieces in (1, 3))
                self.assertEqual(grads.keys(), expected.keys())
                self.assertTrue(any(("horizon" if name == "horizon" else "priv_critic") in key for key in grads))
                for key, value in expected.items():
                    torch.testing.assert_close(grads[key], value, rtol=1e-4, atol=1e-6, msg=key)
                for result in (whole, metrics):
                    ta.finish_horizon_metrics(result, gammas)
                for key in [k for k in whole if k.startswith("horizon_")] + ["priv_vf_loss", "vf_loss"]:
                    self.assertAlmostEqual(metrics[key], whole[key], places=2 if "corr" in key else 4, msg=key)
        rows = [(g, i) for piece in ta.split_rows([(0, [0, 1, 2]), (4, [5, 6])], 2) for g, rows in piece for i in rows]
        self.assertEqual(rows, [(0, 0), (0, 1), (0, 2), (4, 5), (4, 6)])

    def test_value_menu_two_ranks_match_one_process(self):
        # The legal-action branch of the value head under DDP: same gradients as one process, and it gets one.
        args, config = ppo_args(), dict(CONFIG, value_menu=True)
        expected = update_gradients(args, synthetic_games(), config=config)
        self.assertIn("value_menu.weight", expected)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "grads.pt"
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            mp.spawn(gradient_worker, args=(port, args, str(path), config), nprocs=2)
            actual = torch.load(path)
        self.assertEqual(actual.keys(), expected.keys())
        for key, value in expected.items():
            torch.testing.assert_close(actual[key], value, rtol=1e-4, atol=1e-6, msg=key)

    def test_central_critic_starts_at_the_value_and_trains_only_itself(self):
        for config in (CENTRAL, CENTRAL_ATTN):
            with self.subTest(attn=bool(config.get("priv_attn"))):
                self.check_central_critic_starts_at_the_value_and_trains_only_itself(config)

    def check_central_critic_starts_at_the_value_and_trains_only_itself(self, config):
        args = central_args()
        games = privileged_games()
        torch.manual_seed(2)
        model = ta.AutoStoneNet(len(CARDS) + 1, ta.AutoConfig(**config)).eval()
        encoded = ta.encode_games(games, CARDS, args, privileged=True, config=model.config)
        inputs, targets = ta.pack_trajectories(encoded, "cpu", True, model.config)
        rows = targets["private_rows"]
        self.assertEqual(len(rows), sum(len(g["Steps"]) for g in games))
        output = model.forward_game_trajectory(*inputs, privileged=True)
        torch.testing.assert_close(output["priv_value_logit"][rows], output["value_logit"][rows].float())
        # private_row_values: the privileged probability on decision rows, NaN on the others.
        values = np.concatenate(ta.private_row_values(model, encoded, args))
        expected = np.full(len(values), np.nan, dtype=np.float32)
        expected[rows.numpy()] = output["priv_value_logit"][rows].sigmoid().detach().numpy()
        np.testing.assert_allclose(values, expected, rtol=1e-5)
        # The privileged loss reaches priv_critic only (trunk, card table, value head untouched).
        with torch.no_grad():
            priv_last(model).weight.normal_()
        model.zero_grad()
        model.forward_game_trajectory(*inputs, privileged=True)["priv_value_logit"][rows].sum().backward()
        moved = {k for k, p in model.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0}
        self.assertTrue(moved)
        self.assertTrue(all(k.startswith("priv_critic.") for k in moved), moved)

    def test_central_critic_attaches_to_a_checkpoint_without_it(self):
        for config in (CENTRAL, CENTRAL_ATTN):
            with self.subTest(attn=bool(config.get("priv_attn"))):
                self.check_central_critic_attaches_to_a_checkpoint_without_it(config)

    def check_central_critic_attaches_to_a_checkpoint_without_it(self, config):
        torch.manual_seed(4)
        base = ta.AutoStoneNet(len(CARDS) + 1, ta.AutoConfig(**FLAT)).eval()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            ta.save_checkpoint(path, base, CARDS)
            self.assertNotIn("priv_residual", torch.load(path, weights_only=True)["config"])
            model, _ = ta.load_checkpoint(path, "cpu", attach_priv_critic=True, priv_attn=bool(config.get("priv_attn")))
            self.assertEqual(model.config.priv_attn, bool(config.get("priv_attn")))
            self.assertTrue(model.config.priv_residual and model.config.use_omniscient_critic)
            self.assertTrue(all(k.startswith("priv_critic.") for k in set(model.state_dict()) - set(base.state_dict())))
            model.eval()
            encoded = ta.encode_games(privileged_games(), CARDS, central_args(), privileged=True, config=model.config)
            inputs, targets = ta.pack_trajectories(encoded, "cpu", True, model.config)
            with torch.no_grad():
                expected, actual = base.forward_game_trajectory(*inputs), model.forward_game_trajectory(
                    *inputs, privileged=True)
            self.assertTrue(torch.equal(expected["value_logit"], actual["value_logit"]))
            self.assertTrue(torch.equal(expected["policy_logits"], actual["policy_logits"]))
            rows = targets["private_rows"]
            torch.testing.assert_close(actual["priv_value_logit"][rows], actual["value_logit"][rows].float())
            ta.save_checkpoint(Path(directory) / "central.pt", model, CARDS)
            loaded, _ = ta.load_checkpoint(Path(directory) / "central.pt", "cpu", attach_priv_critic=True)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, loaded.state_dict()[key]), key)

    def test_private_values_are_the_advantage_baseline(self):
        args = central_args()
        games = privileged_games()
        encoded = ta.encode_games(games, CARDS, args, privileged=True, config=ta.AutoConfig(**CENTRAL))
        plain = ta.ppo_row_targets(games, encoded, args)

        def private(value_of):
            return [np.array([value_of(game, row) if row[9] == 0 else np.nan for row in rows], dtype=np.float32)
                    for game, (_, rows) in zip(games, encoded)]

        recorded = ta.ppo_row_targets(games, encoded, args,
                                      private=private(lambda g, row: g["Steps"][row[10]]["OldValueProb"]))
        shifted = ta.ppo_row_targets(games, encoded, args, private=private(lambda g, row: 0.5))
        for (fair, adv), (fair_r, adv_r), (fair_s, adv_s) in zip(plain, recorded, shifted):
            np.testing.assert_allclose(adv_r, adv, rtol=1e-5, atol=1e-7)  # same baseline, same advantages
            np.testing.assert_allclose(fair_s, fair)  # value targets keep the sampling values
        self.assertFalse(all(np.allclose(a, s) for (_, a), (_, s) in zip(plain, shifted)))

    def test_private_values_from_the_prepacked_round_match(self):
        for config in (CENTRAL, CENTRAL_ATTN):
            with self.subTest(attn=bool(config.get("priv_attn"))):
                self.check_private_values_from_the_prepacked_round_match(config)

    def check_private_values_from_the_prepacked_round_match(self, config):
        args = central_args()
        games = privileged_games()
        torch.manual_seed(5)
        model = ta.AutoStoneNet(len(CARDS) + 1, ta.AutoConfig(**config))
        torch.nn.init.normal_(priv_last(model).weight, std=0.5)  # a correction that is not zero
        encoded = ta.encode_games(games, CARDS, args, privileged=True, config=model.config)
        expected = ta.private_row_values(model, encoded, args)
        packed = ta.PackedRound.from_encoded(encoded, args.device, "cpu", True, model.config)
        for chunk_rows in (1, 7, 10**6):  # one game per pass, a few, all at once
            actual = ta.private_row_values(model, encoded, args, packed_round=packed, chunk_rows=chunk_rows)
            self.assertEqual(len(actual), len(expected))
            for a, e in zip(actual, expected):
                np.testing.assert_allclose(a, e, rtol=1e-5, atol=1e-6)
        self.assertTrue(any(np.isfinite(e).any() for e in expected))

    def test_attention_critic_sets(self):
        torch.manual_seed(7)
        critic = ta.PrivAttnCritic(16, width=8, heads=2, hidden=4)
        torch.nn.init.normal_(critic.mlp[-1].weight)
        state, cards = torch.randn(1, 32), torch.randn(3, 16)
        hand, hand_mask = cards[:2][None], torch.ones(1, 2, dtype=torch.bool)

        def score(deck, counts, h=hand, hm=hand_mask):
            return critic(state, h, hm, deck[None], counts[None].gt(0), counts[None].float())

        # A deck entry with count 2 equals the same card listed twice (deck size feature kept equal).
        merged = score(cards[1:], torch.tensor([2, 1]))
        expanded = score(cards[[1, 1, 2]], torch.tensor([1, 1, 1]))
        torch.testing.assert_close(merged, expanded)
        # Order and padding do not matter.
        torch.testing.assert_close(score(cards[[2, 1]], torch.tensor([1, 2])), merged)
        torch.testing.assert_close(score(torch.cat((cards[1:], torch.randn(2, 16))), torch.tensor([2, 1, 0, 0])), merged)
        # Empty zones read zeros, no NaN.
        empty = score(torch.zeros(0, 16), torch.zeros(0), torch.zeros(1, 0, 16), torch.zeros(1, 0, dtype=torch.bool))
        self.assertTrue(torch.isfinite(empty).all())
        padded = score(torch.randn(2, 16), torch.zeros(2), torch.randn(1, 3, 16), torch.zeros(1, 3, dtype=torch.bool))
        torch.testing.assert_close(padded, empty)

    def test_central_critic_two_ranks_match_one_process(self):
        for config in (CENTRAL, CENTRAL_ATTN):
            with self.subTest(attn=bool(config.get("priv_attn"))):
                self.check_central_critic_two_ranks_match_one_process(config)

    def check_central_critic_two_ranks_match_one_process(self, config):
        args = central_args()
        expected = central_gradients(args, privileged_games(), config=config)
        self.assertIn("priv_critic.mlp.3.weight" if config.get("priv_attn") else "priv_critic.3.weight", expected)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "grads.pt"
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            mp.spawn(central_worker, args=(port, args, str(path), config), nprocs=2)
            actual = torch.load(path)
        self.assertEqual(actual.keys(), expected.keys())
        for key, value in expected.items():
            torch.testing.assert_close(actual[key], value, rtol=1e-4, atol=1e-6, msg=key)

    def test_value_and_policy_apart_give_the_same_step(self):
        """--decision-shuffle split: with the same rows in both halves, the step is the unsplit one."""
        args = ppo_args()
        args.batch_mode = "decisions"
        args.horizon_aux_weight = 0.1
        config = dict(FLAT, horizon_gammas=(0.6, 0.8, 0.95))
        expected, whole, _ = accumulated_gradients(args, synthetic_games(), 1, config=config)
        for pieces, prepack in ((1, False), (2, False), (2, True)):
            grads, metrics, _ = accumulated_gradients(args, synthetic_games(), pieces, config=config,
                                                      separate=True, prepack=prepack)
            self.assertEqual(grads.keys(), expected.keys())
            for key, value in expected.items():
                torch.testing.assert_close(grads[key], value, rtol=1e-4, atol=1e-6, msg=key)
            for key in ("pg_loss", "vf_loss", "aux_loss", "entropy", "approx_kl", "clip_frac", "policy_steps", "adv_raw_mean",
                        "adv_raw_std", *(k for k in whole if k.startswith("_hz"))):
                self.assertAlmostEqual(metrics[key], whole[key], places=5, msg=key)

    def test_value_phase_trains_the_value_head_alone(self):
        args, games = ppo_args(), synthetic_games()
        args.batch_mode, args.batch_decisions, args.accumulate, args.value_phase = "decisions", 4, 2, 15
        torch.manual_seed(5)
        model = ta.AutoStoneNet(1, ta.AutoConfig(**FLAT))
        optimizer = ta.online_optimizer(model, 0.003)
        encoded = ta.encode_games(games, {}, args, config=model.config)
        targets = ta.ppo_row_targets(games, encoded, args)
        before = {k: v.clone() for k, v in model.state_dict().items()}
        flags = [p.requires_grad for p in model.parameters()]

        def call(piece):
            fixed = tuple(np.concatenate([targets[g][k][rows] for g, rows in piece]) for k in range(2))
            return lambda piece, pieces, own=piece: ta._online_update_steps(
                model, model, None, optimizer, [games[g] for g, _ in own], {}, args, np.zeros(len(own)), 0.0, 0.0, None,
                epochs=1, encoded=[ta.slice_encoded(encoded[g], rows, True) for g, rows in own], fixed_targets=fixed,
                piece=piece, pieces=pieces, value_only=True)

        log = ta.value_phase(model, args, None, optimizer, 1, random.Random(1), games, encoded, call)
        changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
        self.assertTrue(changed)
        self.assertTrue(all(k.startswith(("value_head.", "value_menu.")) for k in changed), changed)
        self.assertLess(log["value_phase_loss15"], log["value_phase_loss1"])
        self.assertEqual(flags, [p.requires_grad for p in model.parameters()])

    def test_split_minibatches(self):
        games = synthetic_games()
        encoded = ta.encode_games(games, {}, ppo_args(), config=ta.AutoConfig(**FLAT))
        want = sorted((g, i) for g, (_, rows) in enumerate(encoded) for i, row in enumerate(rows)
                      if ta.ppo_policy_row(games[g], row))
        plan = ta.split_minibatches(games, encoded, 3, random.Random(1))
        self.assertGreater(len(plan), 1)
        self.assertEqual(sorted((g, i) for _, policy in plan for g, rows in policy for i in rows), want)
        self.assertEqual(sorted((g, rows) for value, _ in plan for g, rows in value),
                         [(g, list(range(len(rows)))) for g, (_, rows) in enumerate(encoded)])

    def test_decision_shuffle_single_batch_matches_games(self):
        # All rows in one decision-level minibatch (shuffled across games, histories dropped): same gradients as
        # one minibatch of whole games.
        args = ppo_args()
        games = synthetic_games()
        expected = update_gradients(args, games, config=FLAT)
        actual, plan, _ = decision_gradients(args, games, 10**6)
        self.assertEqual(len(plan), 1)
        self.assertEqual(actual.keys(), expected.keys())
        for key, value in expected.items():
            torch.testing.assert_close(actual[key], value, rtol=1e-4, atol=1e-6, msg=key)

    def test_decision_minibatches_cover_every_row_once(self):
        args = ppo_args()
        games = synthetic_games()
        encoded = ta.encode_games(games, {}, args, config=ta.AutoConfig(**FLAT))
        policy = sum(ta.ppo_policy_row(g, row) for g, (_, rows) in zip(games, encoded) for row in rows)
        plan = ta.decision_minibatches(games, encoded, 3, random.Random(1))
        self.assertEqual(len(plan), round(policy / 3))
        seen = sorted((g, i) for parts in plan for g, rows in parts for i in rows)
        self.assertEqual(seen, sorted((g, i) for g, (_, rows) in enumerate(encoded) for i in range(len(rows))))
        counts = [sum(ta.ppo_policy_row(games[g], encoded[g][1][i]) for g, rows in parts for i in rows)
                  for parts in plan]
        self.assertLessEqual(max(counts) - min(counts), 1)
        for target in (1, 3, 5, 10**6):  # whole games: every row once, each game in one step, no empty step
            whole = ta.decision_minibatches(games, encoded, target, random.Random(1), whole_games=True)
            self.assertEqual(len(whole), max(1, min(len(games), round(policy / target))))
            self.assertTrue(all(whole))
            self.assertEqual(sorted((g, list(rows)) for parts in whole for g, rows in parts),
                             [(g, list(range(len(rows)))) for g, (_, rows) in enumerate(encoded)])
        # Row targets come from whole games: identical to the targets of a whole-game minibatch.
        targets = ta.ppo_row_targets(games, encoded, args)
        _, packed = ta.pack_trajectories(encoded, "cpu", config=ta.AutoConfig(**FLAT))
        packed["weights"] = torch.ones_like(packed["weights"])
        fair, adv = ta.prepare_online_targets(games, packed, args, np.zeros(len(games)), {})
        np.testing.assert_allclose(np.concatenate([t[0] for t in targets]), fair.numpy(), rtol=1e-6)
        np.testing.assert_allclose(np.concatenate([t[1] for t in targets]), adv.numpy(), rtol=1e-6)

    def test_value_ft_validation_in_loader_processes(self):
        """value-ft validates through the BatchLoader: worker processes give the same metrics as building inline."""
        args = ppo_args()
        args.batch_games, args.bf16, args.label_smoothing, args.soft_kl_weight = 3, False, 0.0, 0.0
        torch.manual_seed(5)
        model = ta.AutoStoneNet(1, ta.AutoConfig(**FLAT))
        init = ta.AutoStoneNet(1, ta.AutoConfig(**FLAT)).eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"rollout-0001-self.jsonl"
            path.write_text("".join(json.dumps(g) + "\n" for g in synthetic_games()), encoding="utf-8")
            _, val = ta.index_value_games([path], 2)
            index = [ta.OfflineGame(path.resolve(), row[0], row[1], None) for row in ta.scan_rollout_shard(path)]
            self.assertEqual([entry.seed for entry in val], [2, 4])
            metrics = []
            for workers in (0, 1):
                with ta.BatchLoader({}, args, model.config, workers, privileged=True, keep_games=True) as loader:
                    metrics.append(ta.validate_value_ft(model, init, index, args, loader))
        self.assertEqual(*metrics)
        self.assertGreater(metrics[0]["val_eot_vf"], 0)
        self.assertGreater(metrics[0]["val_policy_kl"], 0)

    def test_ranks_keep_one_opponent_draw_after_unequal_minibatches(self):
        """The ranks' rounds have different row counts; their next global opponent plan must still be the same."""
        args = ppo_args()
        encoded = ta.encode_games(synthetic_games(), {}, args, config=ta.AutoConfig(**FLAT))
        plan_args = SimpleNamespace(self_weight=.6, pool_weight=.4, v6fast_weight=0, v5_weight=0, ema_weight=.1,
                                    r12a_weight=.1, r12a_ckpt="r12a.pt", _ema_path="ema.pt", rollout_seeds=64)
        pool = [[f"iter-{i:04d}.pt", i, 10] for i in range(5)]
        args.seed = 17

        def next_plan(separate):
            plans, orders = [], []
            for rank, games in enumerate((1, 4)):
                rng = random.Random(17)
                team = SimpleNamespace(rank=rank, decision_counts=lambda policy, total: (12, 3))
                order = ta.minibatch_rng(args, 1, 0, rng, team) if separate else rng
                orders.append(ta.decision_minibatches(synthetic_games()[:games], encoded[:games], 3, order, team))
                plans.append(list(ta.opponent_shards(plan_args, pool, rng)))
            return plans, orders

        (left, right), orders = next_plan(separate=True)
        self.assertEqual(left, right)
        self.assertEqual(orders, next_plan(separate=True)[1])  # reproducible
        (left, right), _ = next_plan(separate=False)
        self.assertNotEqual(left, right)  # what sharing the generator did
        # One process keeps drawing from the run's generator.
        rng = random.Random(3)
        self.assertIs(ta.minibatch_rng(args, 1, 0, rng), rng)

    def test_prepacked_round_matches_minibatch_packing(self):
        # A round packed once and cut per decision minibatch gives what pack_trajectories gives for that minibatch.
        args = ppo_args()
        games = synthetic_games()
        cfg = ta.AutoConfig(**FLAT)
        encoded = ta.encode_games(games, {}, args, config=cfg)
        for store in ("cpu", "gpu") if torch.cuda.is_available() else ("cpu",):
            device = torch.device("cuda" if store == "gpu" else "cpu")
            whole = ta.PackedRound.from_encoded(encoded, device, store, False, cfg)
            per_game = ta.PackedRound.from_game_packs(
                [ta.pack_round_numpy([ta.slice_encoded(e, range(len(e[1])), True)], False, cfg) for e in encoded],
                device, store, False, cfg)
            ta.same_packed(per_game.batch, whole.batch)
            ta.same_packed(per_game.targets, whole.targets)
            for packed in (whole, per_game):
                for target in (1, 3, 10**6):
                    for parts in ta.decision_minibatches(games, encoded, target, random.Random(target)):
                        sliced = [ta.slice_encoded(encoded[g], rows, True) for g, rows in parts]
                        ta.same_packed(packed.subset(parts), ta.pack_trajectories(sliced, device, False, cfg))
        with self.assertRaises(AssertionError):
            _, other = ta.pack_trajectories(encoded, "cpu", False, cfg)
            other = dict(other, chosen=other["chosen"] + 1)
            ta.same_packed(other, ta.pack_trajectories(encoded, "cpu", False, cfg)[1])

    @unittest.skipUnless(dist.is_gloo_available(), "Requires Gloo")
    def check_effects(self, games):
        """The new label values against Delta6, which history models (r12a) still read, and against the states."""
        checked = 0
        for game in games:
            for seat in (1, 2):
                events = game[f"EventsSeat{seat}"]
                for index, event in enumerate(events):
                    if not 1 <= event["EventType"] <= 11:
                        self.assertIsNone(event.get("Effects"))
                        continue
                    d, e = event["Delta6"], event["Effects"]
                    self.assertEqual((len(d), len(e)), (6, 12))
                    for i in (1, 2, 3, 4):
                        self.assertAlmostEqual(e[i], d[i], places=5)
                    # Own hand: the same, but for the automatic draw after whatever ended the turn.
                    ended = index + 1 == len(events) or events[index + 1]["Turn"] != event["Turn"]
                    draw = round(5 * (d[5] - e[5]), 4)
                    self.assertIn(draw, (0, 1) if ended else (0,), events[index - 1:index + 2])
                    self.assertGreaterEqual(min(e[0], e[11]), 0)
                    checked += 1
        self.assertGreater(checked, 50)

    def test_online(self):
        dotnet = os.environ.get("DDP_TEST_DOTNET") or shutil.which("dotnet")
        if not dotnet or not ta.DEFAULT_WORKER.is_file():
            self.skipTest("Build Experiment and supply .NET 10")
        config = ta.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32,
                               history_layers=1, state_layers=1, policy_hidden=16, value_hidden=24,
                               n_plan_tokens=1, dropout=0., value_dropout=0., use_omniscient_critic=False,
                               history_mode="none")
        torch.manual_seed(561)
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1"}):
            root = Path(folder)
            ta.save_checkpoint(root/"tiny.pt", ta.AutoStoneNet(4, config),
                               {"GAME_005": 1, "UNKNOWN_SECRET": 2, "CS2_102": 3})
            for resume in (0, 2):
                with socket.socket() as sock:
                    sock.bind(("127.0.0.1", 0))
                    port = sock.getsockname()[1]
                mp.spawn(worker, args=(port, folder, dotnet, resume), nprocs=2)
            logs = [json.loads(line) for line in (root/"ppo-log.jsonl").read_text().splitlines()]
            self.assertEqual([m["iteration"] for m in logs], [1,2,3])
            # Per-round value calibration, summed over both ranks: every recorded value counts once.
            for m in logs:
                self.assertIn(m["sampling_value_T"], ta.CALIBRATION_TEMPERATURES)
                self.assertGreater(m["sampling_value_rows"], 0)
                self.assertLessEqual(m["sampling_value_bce_T"], m["sampling_value_bce"])
            stored = torch.load(root/"iter-0003.pt", weights_only=False)["sampling_value_calibration"]
            self.assertEqual((stored["of_iteration"], stored["sampling_value_T"]), (2, logs[2]["sampling_value_T"]))
            # EMA on rank 0, continued across the resume (weight 1 -> 1.9 -> 2.71).
            ema = torch.load(root/"ema.pt", weights_only=False)["ema"]
            self.assertEqual(ema["iteration"], 3)
            self.assertAlmostEqual(ema["weight"], 2.71)
            self.assertTrue((root/"ema-0002.pt").exists())
            # The resumed round switched the two effect heads from Delta6 to 11 labels.
            self.assertEqual(ta.load_checkpoint(root/"iter-0002.pt", "cpu")[0].config.effect_labels, 6)
            self.assertEqual(ta.load_checkpoint(root/"ema.pt", "cpu")[0].config.effect_labels, 11)
            self.assertEqual([m["value_warmup"] for m in logs], [True,False,False])
            self.assertGreater(logs[1]["mull_distill_steps"], 0)
            self.assertEqual(logs[2]["mull_distill_steps"], 0)
            # Check the reply head after value warmup. This fixture has no Delta6 or hand head.
            for entry in logs[1:]:
                self.assertGreater(entry["reply_loss"], 0)
                # Rule labels are written while sampling (outcomes=1) and the rule head runs inside forward.
                self.assertGreater(entry["rules_loss"], 0)
            # Decision-level round: 16 policy rows per step over both ranks, so more steps than 4-game batches.
            self.assertIn("batch_distinct_games", logs[2])
            self.assertNotIn("batch_distinct_games", logs[1])
            self.assertGreater(logs[2]["optimizer_steps"], logs[1]["optimizer_steps"])
            for i, entry in enumerate(logs, 1):
                self.assertEqual(entry["train_games"], 8)
                self.assertEqual(entry["games_vs_pool"] + entry["games_vs_self"], 8)
                rows = [json.loads(line) for f in root.glob(f"rollout-{i:04d}-*.jsonl")
                        for line in f.read_text(encoding="utf-8-sig").splitlines()]
                if rows:
                    self.assertEqual(len(set((g["Seed"],g["Seat"]) for g in rows)), 8)
                    self.check_effects(rows)
            # The two-rank run continues on four ranks (one seed each); the new ranks have no saved generator.
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            mp.spawn(worker, args=(port, folder, dotnet, 3, 4), nprocs=4)
            entry = json.loads((root/"ppo-log.jsonl").read_text().splitlines()[-1])
            self.assertEqual([entry[k] for k in ("iteration", "world_size", "games", "train_games")], [4, 4, 8, 8])
            self.assertEqual(entry["games_vs_pool"] + entry["games_vs_self"], 8)
            self.assertEqual(len(torch.load(root/"iter-0004.state.pt", weights_only=False)["rank_rng"]), 4)


if __name__ == "__main__":
    unittest.main()
