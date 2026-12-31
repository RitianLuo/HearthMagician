"""CPU checks for --ppo-lite. No engine or GPU service needed."""
import json
import os
from pathlib import Path
import pickle
import random
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train_autostone as ta
from eval_autostone import merge_rollout_bytes, run_sharded_workers
from test_ppo_ddp import FLAT, ppo_args, synthetic_games


class LiteTest(unittest.TestCase):
    def test_separate_shards(self):
        def command(first, seeds, workers, out):
            script = ("import json,sys; from pathlib import Path; "
                      "Path(sys.argv[1]).write_text(json.dumps(dict(Seed=int(sys.argv[2]),Winner=1))+'\\n'); "
                      "print(json.dumps(dict(games=1)))")
            return [sys.executable, "-c", script, str(out), str(first)]

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rollout-0001-self-rank0.jsonl"
            tail = ta.RolloutTail(lambda g: g["Seed"])
            def run():
                return run_sharded_workers(command, path, 50, 2, 2, 2, time.perf_counter()+60,
                                           tail=tail, keep_shards=True, required_stats=("games",))
            self.assertEqual(len(run()), 2)
            self.assertFalse(path.exists())
            files = sorted(path.parent.glob("*.jsonl"))
            self.assertEqual([g["Seed"] for g in ta.read_games(files)], [50, 51])
            self.assertEqual([value for _, value in tail.pairs()], [50, 51])
            with self.assertRaises(FileExistsError):
                run()
            self.assertTrue(all(p.exists() for p in files))

    def test_compact_events(self):
        args = ppo_args()
        game = synthetic_games()[0]
        cfg = ta.AutoConfig(**FLAT)
        full = ta.trajectory_batch([game], {}, "cpu", args, config=cfg)
        game["CompactEvents"] = True
        for event in game["EventsSeat1"]:
            del event["TargetSide"], event["TurnStep"]
        compact = ta.trajectory_batch([game], {}, "cpu", args, config=cfg)
        ta.same_packed(full, compact)
        with self.assertRaisesRegex(ValueError, "CompactEvents"):
            ta.encode_trajectory(game, {}, args, config=ta.AutoConfig())

    def test_encoder_process(self):
        args = ppo_args()
        args.batch_mode, args.ppo_lite = "decisions", True
        with patch.dict(os.environ, AUTOSTONE_PREPACK="cpu", AUTOSTONE_PREPACK_WORKERS="1",
                        AUTOSTONE_PREPACK_CHECK="0"):
            encoder = ta.ParallelEncoder(1).configure({}, args, False, ta.AutoConfig(**FLAT))
            try:
                game, entry, pack = encoder.submit(json.dumps(synthetic_games()[0]).encode()).result(timeout=60)
            finally:
                encoder.close()
        self.assertIsInstance(entry[1][0], ta.PackedRowInfo)
        self.assertEqual(len(entry[1]), pack["rows"])
        self.assertNotIn("EventsSeat1", game)

    def test_merge(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            a, b, c = [root / x for x in "abc"]
            a.write_bytes(b'\xef\xbb\xbf' + '{"name":"炉石"}\n'.encode())
            b.write_bytes(b'')
            c.write_bytes(b'\xef\xbb\xbf{"n":3}')
            merge_rollout_bytes([a, b, c], root / "out")
            self.assertEqual((root / "out").read_bytes(), '{"name":"炉石"}\n{"n":3}'.encode())

    def test_prepack(self):
        args = ppo_args()
        args.batch_mode = "decisions"
        args.horizon_aux_weight = .1
        args.ppo_lite = False  # exercise the non-lite path
        cfg = ta.AutoConfig(**FLAT, horizon_gammas=(.6, .8, .95))
        games = synthetic_games()
        games[0]["Steps"][0]["Actions"] = games[0]["Steps"][0]["Actions"][:1]
        games[0]["Steps"][0]["ChosenIdx"] = 0
        teacher = games[1]["Steps"][0]
        teacher["Actions"] = [dict(a, ActionType=ta.MULLIGAN_ACTION) for a in teacher["Actions"]]
        teacher["OldLogProb"] = None
        lines = [json.dumps(g).encode() for g in games]
        with patch.dict(os.environ, AUTOSTONE_PREPACK="cpu", AUTOSTONE_PREPACK_WORKERS="1",
                        AUTOSTONE_PREPACK_CHECK="0"), patch.dict(ta._ENCODER):
            ta._encoder_init({}, args, False, cfg)
            baseline = [ta._encoder_run(line) for line in lines]
            args.ppo_lite = True
            lite = [pickle.loads(pickle.dumps(ta._encoder_run(line))) for line in lines]
            self.assertIsInstance(lite[0][1][1][0], ta.PackedRowInfo)
            self.assertTrue(ta.is_mulligan_step(lite[1][0]["Steps"][0]))
            os.environ["AUTOSTONE_PREPACK_CHECK"] = "1"
            self.assertNotIsInstance(ta._encoder_run(lines[0])[1][1][0], ta.PackedRowInfo)
        lite[-1] = (games[-1], baseline[-1][1], None)  # single-process opponent shard
        def run(results):
            gs, enc, packs = map(list, zip(*results))
            ta.complete_worker_packs(packs, enc, False, cfg)
            packed = ta.PackedRound.from_game_packs(packs, torch.device("cpu"), "cpu", False, cfg)
            targets = ta.ppo_row_targets(gs, enc, args)
            plan = ta.decision_minibatches(gs, enc, 3, random.Random(23))
            torch.manual_seed(9)
            model = ta.AutoStoneNet(1, cfg)
            opt = ta.online_optimizer(model, .001)
            updates = []
            for parts in plan:
                fixed = tuple(np.concatenate([targets[g][k][rows] for g, rows in parts]) for k in range(2))
                updates.extend(ta.online_update(model, model, None, opt, [gs[g] for g, _ in parts], {}, args,
                                                np.zeros(len(parts)), 0., 0., None, epochs=1,
                                                packed=packed.subset(parts), fixed_targets=fixed))
            return plan, targets, updates, model.state_dict()
        left, right = run(baseline), run(lite)
        self.assertEqual(left[0], right[0])
        for x, y in zip(left[1], right[1]):
            np.testing.assert_array_equal(x, y)
        self.assertEqual(left[2], right[2])
        torch.testing.assert_close(left[3], right[3], rtol=0, atol=0)

    def test_threaded_merge(self):
        """The merge in threads and into GPU memory gives what copying one game after the other gives."""
        rng = np.random.default_rng(4)
        for dtype, tail in (("int32", (5,)), ("float32", ()), ("bool", ()), ("uint8", (3,)), ("float16", (2, 2))):
            arrays = [(rng.random((int(rows), int(width), *tail)) * 9).astype(dtype)
                      for rows, width in zip(rng.integers(0, 40, 70), rng.integers(1, 30, 70))]
            starts = np.cumsum([0] + [len(a) for a in arrays])
            shape = (int(starts[-1]), max(a.shape[1] for a in arrays), *tail)
            expected = np.zeros(shape, dtype)
            for a, start in zip(arrays, starts):
                expected[start:start + len(a), :a.shape[1]] = a
            with ta.ThreadPoolExecutor(5) as pool:
                got = np.full(shape, 1, dtype)
                ta.fill_in_threads(pool, 5, got, arrays, starts[:-1], 0, shape[0])
                np.testing.assert_array_equal(got, expected)
                part = np.full((300, *shape[1:]), 1, dtype)
                ta.fill_in_threads(pool, 5, part, arrays, starts[:-1], 101, 401)
                np.testing.assert_array_equal(part, expected[101:401])
                if torch.cuda.is_available():
                    join = ta.GpuJoin(torch.device("cuda"), megabytes=1)
                    join.buffers = [b[:16384] for b in join.buffers]  # many turns
                    for _ in range(2):
                        ta.same_packed(join(pool, 5, arrays, starts[:-1], shape).cpu(), torch.from_numpy(expected))

    def play_round(self, folder, overlap, fail=False):
        """collect_online with pretended workers: self-play has one long game per process, the pool starts after it."""
        script = Path(folder) / "worker.py"
        script.write_text('''
import json, sys, time
o = dict(a.split("=", 1) for a in sys.argv[2:]); first, n = int(o["first"]), int(o["seeds"]); own = o["opp_model"] == "self"
print("AUTOSTONE_DECKS {}"); start = time.time()
if not own and FAIL: sys.exit(3)
with open(o["out"], "w") as f:
    for i in range(n):
        for seat in (1, 2):
            if i == n - 1 and seat == 2: time.sleep(WAIT if own else .1)
            f.write(json.dumps(dict(Seed=first + i, Seat=seat, Winner=1, Primary="x", Steps=[], own=own, start=start, end=time.time())) + "\\n"); f.flush()
print(json.dumps(dict(games=2 * n, errors=0, steps=0, max_distinct_search_roots=0)))
'''.replace("FAIL", str(fail)).replace("WAIT", "60" if fail else "3"), encoding="utf-8")
        args = ppo_args()
        args.__dict__.update(
            first=1000, rollout_seeds=60, search_mode="gumbel", gumbel_m=8, gumbel_scale=1, gumbel_cvisit=50, gumbel_cscale=1,
            lethal_k=0, plan_reuse=1, reply_w=0, reply_top=4, mull_draws=4, self_weight=.5, pool_weight=.5, v6fast_weight=0,
            v5_weight=0, r12a_weight=0, ema_weight=0, rollout_procs=3, workers=6, dotnet=Path(sys.executable), worker=script,
            temperature=1, rollout_k=1, placement_rule=1, quest_keep="v2", omniscient_critic=False, group_k=1, pbrs_unistone=None,
            worker_timeout=90, ppo_lite=True, ppo_keep_shards=True, out=Path(folder), decks_info=dict(sha256="x", path="y"),
            overlap_rollouts=overlap)
        args._pool_slots = {str(Path("old.pt").resolve()): 1}
        encoded, pool = [], [[Path("old.pt").resolve(), 0., 0]]
        began = time.perf_counter()
        with patch.object(ta, "verify_worker_decks"), patch.object(ta, "worker_deck_options", return_value={}), \
                patch.object(ta, "opponent_rule", return_value="1:v2:policy"), \
                patch.object(ta, "checkpoint_mull_policy", return_value=True):
            try:
                games, results, _ = ta.collect_online(args, 1, 7, pool, random.Random(3), encode=lambda g: g["Seed"], encoded=encoded)
            except BaseException as error:
                error.seconds = time.perf_counter() - began
                raise
        return games, results, encoded, pool

    def test_overlap_rollouts(self):
        out = {}
        for overlap in (0, 1):
            with tempfile.TemporaryDirectory() as folder:
                out[overlap] = self.play_round(folder, overlap)
        key = lambda games: [(g["Seed"], g["Seat"], g["own"]) for g in games]
        self.assertEqual(key(out[0][0]), key(out[1][0]))  # same games in the same order
        self.assertEqual(out[0][1:], out[1][1:])
        self.assertEqual(len(out[1][0]), 120)
        for overlap, (games, *_) in out.items():
            gap = min(g["start"] for g in games if not g["own"]) - max(g["end"] for g in games if g["own"])
            (self.assertGreater if overlap == 0 else self.assertLess)(gap, 0)

    def test_overlap_failure(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(RuntimeError, "failed checks") as caught:
                self.play_round(folder, 1, fail=True)
            self.assertLess(caught.exception.seconds, 30)  # the self-play processes are stopped, not waited for


if __name__ == "__main__":
    unittest.main()
