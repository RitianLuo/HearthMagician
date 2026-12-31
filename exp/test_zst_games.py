"""Compressed rollout shards: one zstd frame per game, random access, lazy rule labels, plain-zstd compatibility."""
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import zstandard

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))

import train_autostone as ta  # noqa: E402
import v2_data  # noqa: E402
import zst_games  # noqa: E402


def game(seed, seat):
    return dict(Seed=seed, Seat=seat, GroupId=0, Primary="a", Opponent="b", Winner=1 + seed % 2,
                Steps=[dict(Turn=t, Pad="x" * (100 * seed)) for t in range(seed % 4 + 1)], EotSamples=[])


def outcome(g):
    return dict(Version=ta.RULE_OUTCOME_VERSION, Seed=g["Seed"], Seat=g["Seat"], GroupId=0, Primary="a",
                Opponent="b", Steps=len(g["Steps"]), Outcomes=[None] * len(g["Steps"]))


class CompressedShards(unittest.TestCase):
    def test_round_trip(self):
        games = [game(seed, seat) for seed in range(1, 13) for seat in (1, 2)]
        with tempfile.TemporaryDirectory() as folder:
            shard = Path(folder) / "rollout-0001-self.jsonl"
            original = "\ufeff" + "".join(json.dumps(g) + "\n" for g in games)
            shard.write_text(original, encoding="utf-8")
            shard.with_suffix(".outcomes.jsonl").write_text("".join(json.dumps(outcome(g)) + "\n" for g in games),
                                                            encoding="utf-8")
            before = [(e, info) for e, info in v2_data.index_games([folder])]
            plain = ta.load_indexed_games([e for e, _ in before])
            labels = ta.load_outcomes([e for e, _ in before])

            self.assertEqual(v2_data.compress(type("A", (), dict(data=[Path(folder)], level=3, keep=False,
                                                                   allow_missing_outcomes=False))()), 0)
            self.assertEqual(sorted(p.name for p in Path(folder).iterdir() if not p.name.endswith(".json")),
                             ["rollout-0001-self.outcomes.zst", "rollout-0001-self.zst"])
            after = v2_data.index_games([folder])
            self.assertEqual([info for _, info in after], [info for _, info in before])
            entries = [e for e, _ in after]
            # Random access in any order.
            order = list(reversed(range(len(entries))))
            self.assertEqual(ta.load_indexed_games([entries[i] for i in order]), [plain[i] for i in order])
            lazy = ta.load_outcomes(entries)
            self.assertIsInstance(lazy, zst_games.LazyOutcomes)
            self.assertEqual(len(lazy), len(labels))
            for key, record in labels.items():
                self.assertIn(key, lazy)
                self.assertEqual(lazy[key], record)
            self.assertEqual(list(lazy.values_for(reversed(list(labels)))), list(labels.values()))
            attached = ta.attach_outcomes(ta.load_indexed_games(entries), lazy)
            self.assertTrue(all("_outcomes" in g for g in attached))

            # The index can be rebuilt from the frames alone.
            compressed = Path(folder) / "rollout-0001-self.zst"
            written = zst_games.read_index(compressed, None)
            os.remove(zst_games.index_path(compressed))
            self.assertEqual(zst_games.read_index(compressed, zst_games.build_game_rows), written)
            # A plain zstd decoder reading across frames gives the original JSONL (without the BOM).
            reader = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(compressed.read_bytes()),
                                                                read_across_frames=True)
            self.assertEqual(reader.read().decode("utf-8"), original.lstrip("\ufeff"))

    def test_gz_copy(self):
        """kept/*.jsonl.gz get a zst copy; an interrupted conversion leaves nothing that reads as another shard."""
        import gzip
        from unittest.mock import patch
        games = [dict(game(seed, seat), EotSamples=[dict(Turn=1)]) for seed in range(1, 9) for seat in (1, 2)]
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for name, rows in (("rollout-0001-self.jsonl.gz", games),
                               ("rollout-0001-self.outcomes.jsonl.gz", [outcome(g) for g in games])):
                with gzip.open(folder / name, "wt", encoding="utf-8") as stream:
                    stream.writelines(json.dumps(row) + "\n" for row in rows)
            before = sorted(p.name for p in folder.iterdir())
            with patch.object(zst_games, "compress_shard", side_effect=KeyboardInterrupt), \
                    self.assertRaises(KeyboardInterrupt):
                ta.value_game_shards([folder])
            self.assertEqual(sorted(p.name for p in folder.iterdir()), before)
            self.assertFalse(zst_games.zst_copy_ready(folder / "rollout-0001-self.jsonl.gz"))
            shards = list(ta.value_game_shards([folder]))
            self.assertEqual([p.name for p in shards], ["rollout-0001-self.zst"])
            self.assertEqual(sorted(p.name for p in folder.iterdir()), sorted(before + [
                name + suffix for name in ("rollout-0001-self.zst", "rollout-0001-self.outcomes.zst")
                for suffix in ("", ".index.json")]))
            # The moved index still matches its file, so nothing is rebuilt; a second call reuses the copy.
            rows = zst_games.read_index(shards[0], None)
            self.assertEqual([row[1:3] for row in rows], [(g["Seed"], g["Seat"]) for g in games])
            with patch.object(zst_games, "compress_shard", side_effect=AssertionError):
                self.assertEqual(list(ta.value_game_shards([folder])), shards)
            train, val = ta.index_value_games([folder], 4)
            self.assertEqual((len(train), len(val)), (12, 4))

    def test_refuses_without_labels(self):
        with tempfile.TemporaryDirectory() as folder:
            shard = Path(folder) / "rollout-0001-self.jsonl"
            shard.write_text(json.dumps(game(1, 1)) + "\n", encoding="utf-8")
            args = type("A", (), dict(data=[Path(folder)], level=3, keep=False, allow_missing_outcomes=False))()
            self.assertEqual(v2_data.compress(args), 1)
            self.assertTrue(shard.is_file())


if __name__ == "__main__":
    unittest.main()
