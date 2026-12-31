"""Parsing and encoding PPO games in a process pool gives exactly the single-thread result."""
import json
from itertools import islice
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))

import train_autostone as ta  # noqa: E402
from test_ppo_ddp import CONFIG, ppo_args, synthetic_games  # noqa: E402

REAL = EXP / "fixtures" / "rollout.jsonl"


def same(a, b):
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(a) is type(b) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b or (a != a and b != b)


class ParallelEncoding(unittest.TestCase):
    def test_matches_single_thread(self):
        args = ppo_args()
        games = synthetic_games()
        games[1]["Winner"] = -1  # unfinished games are dropped by both paths
        lines = [json.dumps(game) for game in games]
        if REAL.is_file():  # Optional local sample in addition to the synthetic games.
            with REAL.open(encoding="utf-8-sig") as stream:
                lines.extend(line.rstrip("\n") for line in islice(stream, 3))
        config = ta.AutoConfig(**CONFIG)
        vocab = {"GAME_005": 1, "UNKNOWN_SECRET": 2, "CS2_102": 3}
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rollout-0001-self.jsonl"
            path.write_text("\ufeff" + "\n".join(lines) + "\n", encoding="utf-8")
            serial = ta.RolloutTail(lambda game: ta.encode_trajectory(game, vocab, args, None, False, config))
            serial.start([path])
            serial.finish()
            encoder = ta.ParallelEncoder(2).configure(vocab, args, False, config)
            try:
                parallel = ta.RolloutTail(encoder)
                parallel.start([path])
                parallel.finish()
                got = parallel.pairs()
            finally:
                encoder.close()
        expected = serial.pairs()
        self.assertEqual(len(got), len(lines) - 1)
        self.assertEqual(len(got), len(expected))
        for (game, encoded), (full, reference) in zip(got, expected):
            self.assertEqual(game, ta._slim_game(full))
            self.assertTrue(same(encoded, reference))


if __name__ == "__main__":
    unittest.main()
