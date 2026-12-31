"""V2 P0.1-P0.3 tooling: deck provenance, leak-free splits, label audits."""
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

import train_autostone as ta
import v2_data
from train_autostone import OfflineGame



def entry(seed, seat=1, group=0, decks=("A", "B")):
    return OfflineGame(Path(f"shard-{seed}-{seat}-{group}.jsonl"), seed * 10 + seat, seed, None), \
        dict(seat=seat, group=group, decks=decks)


def hand_token(slot, known=False, kind=3):
    attrs = [0.0] * 44
    attrs[kind] = 1
    attrs[13] = float(known)
    return dict(CardId="__PUBLIC_OPP_HAND__", Zone=0, Slot=slot, Attrs=attrs)


class V2P0Test(unittest.TestCase):
    def test_split_keeps_mirrored_seats_and_groups_together(self):
        indexed = [entry(s, seat, g) for s in range(100, 140) for seat in (1, 2) for g in (0, 1)]
        splits = v2_data.split_games(indexed, val_mod=10, holdout_families=(), families={})
        seeds = {name: {e.seed for e in entries} for name, entries in splits.items()}
        assert seeds["val"] == {s for s in range(100, 140) if s % 10 == 0}
        assert not seeds["train"] & seeds["val"]
        for name, entries in splits.items():
            assert len(entries) == 4 * len(seeds[name])

    def test_holdout_family_takes_whole_seed_and_beats_val(self):
        families = {"Zee Shaman": "Zee", "Zee C'Thun Shaman": "Zee", "Burn Mage": "Burn Mage"}
        indexed = [entry(110, 1, decks=("Zee C'Thun Shaman", "Burn Mage")), entry(110, 2, decks=("Burn Mage", "X")),
                   entry(111, 1, decks=("Burn Mage", "X")), entry(111, 2, decks=("Burn Mage", "X"))]
        splits = v2_data.split_games(indexed, holdout_families=("Zee",), families=families)
        assert {e.seed for e in splits["holdout"]} == {110}
        assert len(splits["holdout"]) == 2 and {e.seed for e in splits["train"]} == {111}

    def test_unknown_holdout_family_is_rejected(self):
        with self.assertRaises(ValueError):
            v2_data.split_games([entry(1)], holdout_families=("Nope",), families={"A": "A"})

    def test_check_disjoint_detects_crossing_seed(self):
        a, _ = entry(5)
        with self.assertRaises(AssertionError):
            v2_data.check_disjoint(dict(train=[a], val=[a]))

    def test_default_family_file_covers_ladder_decks(self):
        decks = json.loads(ta.DEFAULT_DECKS.read_text(encoding="utf-8-sig"))
        families = v2_data.load_families(ta.DEFAULT_FAMILIES)
        assert set(decks) == set(families)
        assert set(v2_data.DEFAULT_HOLDOUT) <= set(families.values())

    def test_deck_weights(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "decks.json"
            path.write_text(json.dumps({"A": "code-a", "B": "code-b"}), encoding="utf-8")
            info = ta.deck_pool_info(path)
            args = SimpleNamespace(decks_info=info, infer_decks_info=None, deck_weights="sqrt")
            with self.assertRaisesRegex(ValueError, "stats.json"):
                ta.worker_deck_options(args)
            stats = {"A": {"archetype_popularity": "9.0%(9,000)"}, "B": {"archetype_popularity": "1.0%(1000)"}}
            path.with_name("stats.json").write_text(json.dumps({"decks": stats}), encoding="utf-8")
            assert json.loads(ta.worker_deck_options(args)["deck_weights"]) == {"A": .75, "B": .25}
            assert ta.deck_weights(path, "usage") == {"A": .9, "B": .1}
            boost = Path(tmp) / "boost.json"
            boost.write_text(json.dumps({"B": 3}), encoding="utf-8")
            assert ta.deck_weights(path, ta.deck_weight_mode(str(boost))) == {"A": .25, "B": .75}
            boost.write_text(json.dumps({"C": 3}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown decks"):
                ta.deck_weights(path, str(boost))
            report = dict(decks_sha256=info["sha256"], infer_decks_sha256=info["sha256"], deck_labels=["A", "B"],
                          decks_path=info["path"], skipped=[])
            with self.assertRaisesRegex(RuntimeError, "deck-weights"):  # a worker built before the option existed
                ta.verify_worker_decks(report, args)
            ta.verify_worker_decks({**report, "deck_weights": {"A": .75, "B": .25}}, args)
            args.deck_weights = "uniform"
            assert "deck_weights" not in ta.worker_deck_options(args)
            ta.verify_worker_decks(report, args)
            ours = Path(tmp) / "ours.json"
            ours.write_text(json.dumps(["B"]), encoding="utf-8")
            args.primary_decks = ta.primary_deck_list(ours)
            assert json.loads(ta.worker_deck_options(args)["primary_decks"]) == ["B"]
            with self.assertRaisesRegex(RuntimeError, "primary-decks"):
                ta.verify_worker_decks(report, args)
            ta.verify_worker_decks({**report, "primary_decks": ["B"]}, args, [dict(Primary="B", Opponent="A")])
            with self.assertRaisesRegex(RuntimeError, "primary-decks"):
                ta.verify_worker_decks({**report, "primary_decks": ["B"]}, args, [dict(Primary="A", Opponent="B")])
            args.primary_decks = None
            args.mirror_share = .1
            assert ta.worker_deck_options(args)["mirror_share"] == .1
            with self.assertRaisesRegex(RuntimeError, "mirror-share"):
                ta.verify_worker_decks(report, args)
            ta.verify_worker_decks({**report, "mirror_share": .1}, args)

    def test_deck_pool_info_and_worker_verification(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            path = tmp_path / "decks.json"
            path.write_text(json.dumps({"A": "code-a", "B": "code-b"}), encoding="utf-8")
            info = ta.deck_pool_info(path)
            args = SimpleNamespace(decks_info=info, infer_decks_info=None)
            assert ta.worker_deck_options(args) == dict(decks=info["path"], strict_decks=1)
            report = dict(decks_sha256=info["sha256"], infer_decks_sha256=info["sha256"], deck_labels=["A", "B"],
                          decks_path=info["path"], skipped=[])
            ta.verify_worker_decks(report, args, [dict(Primary="A", Opponent="B")])
            with self.assertRaisesRegex(RuntimeError, "outside"):
                ta.verify_worker_decks(report, args, [dict(Primary="A", Opponent="C")])
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                ta.verify_worker_decks(report | dict(decks_sha256="0" * 64), args)
            with self.assertRaisesRegex(RuntimeError, "mismatch"):
                ta.verify_worker_decks(report | dict(skipped=["B"]), args)
            with self.assertRaisesRegex(RuntimeError, "did not report"):
                ta.verify_worker_decks(None, args)

    def test_parse_worker_decks_takes_last_line(self):
        from eval_autostone import parse_worker_decks
        out = 'noise\nAUTOSTONE_DECKS {"decks_sha256": "a"}\nAUTOSTONE_DECKS {"decks_sha256": "b"}\n{"games": 1}'
        assert parse_worker_decks(out) == {"decks_sha256": "b"}
        assert parse_worker_decks("{}") is None

    def test_merge_hand_sources_recomputes_rates(self):
        shard = dict(record=dict(tokens=10, unknown_origin=1, unknown_origin_rate=0.1, generated_no_creator=2,
                                 generated_no_creator_rate=0.2, kinds={"3": 4}))
        merged = ta.merge_hand_sources([shard, shard, None])
        assert merged["record"]["tokens"] == 20 and merged["record"]["kind_3"] == 8
        assert merged["record"]["unknown_origin_rate"] == 0.1

    def test_audit_game_counts_alignment_and_skips_known_cards(self):
        event = dict(EventType=2, IsOwn=True, Turn=3)
        step = dict(Seat=1, Turn=3, EventCursor=0, ChosenIdx=1, Actions=[dict(ActionType=5), dict(ActionType=1)],
                    OppHandIds=["X", "Y", "Z"],
                    State=dict(Tokens=[hand_token(0), hand_token(1, known=True), hand_token(2, kind=9)]))
        game = dict(Steps=[step, dict(step, EventCursor=1, OppHandIds=["X"], State=dict(Tokens=[hand_token(1)]))],
                    EventsSeat1=[event], EventsSeat2=[])
        counts = v2_data.audit_game(game, vocab={"X": 1, "Y": 2})
        assert counts["delta6_aligned"] == 1 and counts["delta6_no_event"] == 1
        assert counts["hand_known"] == 1 and counts["hand_trainable"] == 1 and counts["hand_label_oov"] == 1
        assert counts["hand_slot_mismatch"] == 1 and counts["chosen_out_of_range"] == 0
        assert counts["delta6_type_mismatch"] == 0
        shifted = dict(game, EventsSeat1=[dict(event, EventType=3)])
        assert v2_data.audit_game(shifted)["delta6_type_mismatch"] == 1

    def test_resume_state_path_and_checkpoint_metadata(self):
        with TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            assert ta.training_state_path(tmp_path / "iter-0003.pt").name == "iter-0003.state.pt"
            import torch
            path = tmp_path / "ck.pt"
            torch.save(dict(config={}, vocab={}, state_dict={}, feature_vocab={"a": 1}, iteration=4,
                            patch_report=dict(build="37.2.2.1")), path)
            meta = ta.checkpoint_metadata(path)
            assert meta == dict(feature_vocab={"a": 1}, patch_report=dict(build="37.2.2.1"))
            assert ta.patch_build(meta) == "37.2.2.1"


    def test_rule_positive_weights_and_quiet_steps(self):
        hero = [1, 0, 0, 0, -1, -1, 0, -1, 0, 0, 0, 1]
        dead = [4, 1, 0, 1, 1, -1, -1, -1, 0, 0, 0, 0]
        alive = [5, 1, 1, 0, -1, -1, 0, 0, 0, 0, 0, 1]
        record = dict(Outcomes=[dict(Entities=[hero, dead] + [alive] * 15)])
        weights = ta.rule_positive_weights([record], cap=3.0)
        self.assertAlmostEqual(weights["died"], 3.0)
        self.assertEqual(weights["present"], 1.0 if weights["present"] < 1.0001 else weights["present"])
        import numpy as np
        state = dict(tok_zone=np.array([1, 2, 3, 4, 5]))
        quiet = dict(EndTurn=False, Counts=[0] * 8, Entities=[hero, alive])
        busy = dict(EndTurn=False, Counts=[0] * 8, Entities=[hero, dead])
        args = SimpleNamespace(rules_end_turn=True)
        self.assertTrue(ta.rule_targets(quiet, state, args)["quiet"])
        self.assertFalse(ta.rule_targets(busy, state, args)["quiet"])

    def test_named_deck_pools_resolve(self):
        import argparse
        self.assertIn("top", ta.deck_pools())
        self.assertEqual(ta.resolve_deck_pool("top"), ta.DEFAULT_DECKS.resolve())
        self.assertEqual(ta.resolve_deck_pool(str(ta.DEFAULT_DECKS)), ta.DEFAULT_DECKS.resolve())
        self.assertEqual(ta.resolve_deck_pool(str(ta.DEFAULT_DECKS.parent)), ta.DEFAULT_DECKS.resolve())
        self.assertEqual(ta.find_deck_pool(ta.file_sha256(ta.DEFAULT_DECKS)).parent.name, "top")
        with self.assertRaises(argparse.ArgumentTypeError):
            ta.resolve_deck_pool("no-such-pool")

    def test_rule_targets_masks_and_zone_check(self):
        import numpy as np
        state = dict(tok_zone=np.array([1, 2, 3, 4, 5]))
        outcome = dict(EndTurn=False, Counts=[1, 0, 0, 0, 0, 0, 0, 0], Entities=[
            [1, 0, 0, 0, -1, -1, 0, -1, 0, -2, 0, 1],    # own hero took 2
            [3, 2, 0, -1, -1, -1, -1, -1, 0, 0, -1, 1],  # own hand card got cheaper
            [4, 1, 0, 1, 1, -1, -1, -1, 0, 0, 0, 0],     # own minion died, deathrattle fired
            [5, 1, 0, 0, -1, -1, 0, 0, 0, 0, 0, 1],      # wrong zone: pointer 5 is an enemy minion
        ])
        args = SimpleNamespace(rules_end_turn=True)
        rules = ta.rule_targets(outcome, state, args)
        self.assertEqual(rules["dropped"], 1)
        hero, card, minion = rules["entities"]
        self.assertEqual(hero[2][5], 1)
        self.assertEqual(hero[3], (0, -2, None))
        self.assertEqual(card[2][0], -1)
        self.assertEqual(card[3], (None, None, -1))
        self.assertEqual(minion[2][:2], (1, 1))
        self.assertEqual(minion[3], (None, None, None))
        self.assertEqual(ta.rule_targets(dict(outcome, EndTurn=True), state, SimpleNamespace(rules_end_turn=False)),
                         "end_turn")
        self.assertEqual(ta.rule_targets(None, state, args), "missing")

    def test_rule_losses_and_metrics_run_on_packed_targets(self):
        import torch
        config = ta.AutoConfig(d_model=16, policy_hidden=8, rule_head=True)
        head = ta.RuleOutcomeHead(config)
        model = SimpleNamespace(rule_head=head)
        output = dict(state_tokens=torch.randn(2, 6, 16), action_context=torch.randn(2, 3, 8))
        targets = {
            "rule_entities": torch.tensor([[0, 1, 2, 0, 1, 0, 0], [1, 4, 0, 1, 0, 1, 1]]),
            "rule_quiet": torch.tensor([False, True]),
            "rule_binary": torch.tensor([[0, -1, -1, 0, -1, 1], [1, 1, -1, -1, -1, 0]]),
            "rule_regress": torch.tensor([[0.0, -2.0, 0.0], [0.0, 0.0, 0.0]]),
            "rule_regress_mask": torch.tensor([[True, True, False], [False, False, False]]),
            "rule_rows": torch.tensor([[0, 2], [1, 0]]),
            "rule_counts": torch.tensor([[1.0] + [0.0] * 7, [0.0] * 8]),
        }
        parts, entity, counts = ta.rule_losses(model, output, targets)
        self.assertEqual(set(parts), {"died", "deathrattle", "frozen", "present", "attack", "health", "counts"})
        weighted, *_ = ta.rule_losses(model, output, targets, ignore=("frozen",), pos_weight={"died": 5.0},
                                      quiet_weight=0.5)
        self.assertNotIn("frozen", weighted)
        self.assertNotAlmostEqual(weighted["died"].item(), parts["died"].item())
        metrics = ta.RuleMetrics()
        metrics.add(parts, entity.detach(), counts.detach(), targets)
        summary = metrics.summary()
        self.assertEqual(summary["binary"]["died/minion"]["n"], 1)
        self.assertEqual(summary["change"]["health/hero"]["changed"], 1)
        self.assertEqual(ta.signed_log(torch.tensor([-3.0])).item(), -ta.signed_log(torch.tensor([3.0])).item())


    def test_rollout_tail_matches_merged_shards(self):
        from eval_autostone import run_sharded_workers
        # Stand-in workers: write each game in two flushed pieces, a BOM on shard 0, a game without a result, a
        # blank line, and on shard 1 a last line without its newline; then print the summary line.
        child = ("import json, sys, time\n"
                 "path, first, count = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])\n"
                 "with open(path, 'wb') as f:\n"
                 "    if first == 100: f.write(b'\\xef\\xbb\\xbf')\n"
                 "    for i in range(count):\n"
                 "        line = json.dumps(dict(Seed=first + i, Winner=-1 if i == 1 else 1 + i % 2, Steps=[i]))\n"
                 "        line = line.encode() + (b'' if first > 100 and i == count - 1 else b'\\n')\n"
                 "        f.write(line[:7]); f.flush(); time.sleep(0.03)\n"
                 "        f.write(line[7:]); f.flush(); time.sleep(0.03)\n"
                 "        if i == 0: f.write(b'\\n'); f.flush()\n"
                 "print(json.dumps(dict(games=count)))\n")

        def command(first, seeds, workers, out):
            return [sys.executable, "-c", child, str(out), str(first), str(seeds)]

        with TemporaryDirectory() as directory:
            path = Path(directory, "rollout-0001-self.jsonl")
            tail = ta.RolloutTail(lambda game: game["Seed"] * 10, interval=0.01)
            run_sharded_workers(command, path, 100, 8, 2, 2, ta.time.perf_counter() + 60, required_stats=("games",),
                                tail=tail)
            merged = list(ta.read_games([path]))
        pairs = tail.pairs()
        self.assertEqual([game for game, _ in pairs], merged)
        self.assertEqual([value for _, value in pairs], [game["Seed"] * 10 for game in merged])
        self.assertEqual([game["Seed"] for game in merged], [100, 102, 103, 104, 106, 107])

    def test_token_buckets_match_padded_state_blocks(self):
        config = ta.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32, history_layers=1,
                               state_layers=2, policy_hidden=16, value_hidden=16, dropout=0, value_dropout=0)
        torch.manual_seed(3)
        model = ta.AutoStoneNet(1, config).double()
        state = torch.randn(7, 11, 16, dtype=torch.float64)
        mask = torch.rand(7, 11) < 0.5  # holes anywhere, not only a padded tail
        mask[:, 0] = True
        mask[2] = True
        weight = torch.randn(7, 11, 16, dtype=torch.float64)
        results = []
        try:
            for size in (0, 3, 100):
                ta.AutoStoneNet.token_bucket_rows = size
                x = state.clone().requires_grad_(True)
                model.zero_grad()
                out = model.state_stack(x, mask, None, None)
                (out[mask] * weight[mask]).sum().backward()
                results.append((out.detach(), x.grad, [p.grad.clone() for p in model.parameters() if p.grad is not None]))
        finally:
            ta.AutoStoneNet.token_bucket_rows = 0
        base_out, base_grad, base_params = results[0]
        for out, grad, params in results[1:]:
            torch.testing.assert_close(out[mask], base_out[mask])
            self.assertTrue(out[~mask].eq(0).all())
            torch.testing.assert_close(grad, base_grad)
            self.assertEqual(len(params), len(base_params))
            for value, expected in zip(params, base_params):
                torch.testing.assert_close(value, expected)

    def test_feature_layout_check(self):
        with TemporaryDirectory() as tmp:
            old, new = Path(tmp, "old"), Path(tmp, "new")
            old.mkdir()
            new.mkdir()
            (new / "manifest.json").write_text(json.dumps({"feature_layout": 2}), encoding="utf-8")
            self.assertEqual((ta.data_feature_layout(old), ta.data_feature_layout(new)), (1, 2))
            ta.check_feature_layout(ta.AutoConfig(feature_layout=2), [new])
            ta.check_feature_layout(ta.AutoConfig(), [old])
            with self.assertRaisesRegex(ValueError, "feature layout 1, the model uses 2"):
                ta.check_feature_layout(ta.AutoConfig(feature_layout=2), [new, old])

    def test_layout2_counterfactual_edits_enemy_hero_token_only(self):
        # Two EOT rows: enemy hero (zone 2) at 10 health + 1 armor, and one at 3 health (not eligible).
        attrs = torch.zeros(2, 3, 48)
        zone = torch.tensor([[1, 2, 4], [1, 4, 2]])
        attrs[0, 1, 0], attrs[0, 1, 1] = 1.0, 0.1
        attrs[1, 2, 0] = 0.3
        dense = torch.rand(2, 128)
        state = {"dense": dense.clone(), "tok_attrs": attrs.clone(), "tok_zone": zone}
        history = {key: torch.zeros(2, 1, dtype=torch.long) for key in ta.EVENT_FIELDS}
        history.update(ev_lengths=torch.zeros(2, dtype=torch.long), ev_mask=torch.zeros(2, 1, dtype=torch.bool))
        torch.manual_seed(0)
        cf, _, eligible, damages = ta.build_enemy_damage_counterfactuals(
            state, history, torch.ones(2, dtype=torch.long), max_events=4, include_hero_attack=False,
            dmg_values=(2,), feature_layout=2)
        self.assertEqual(eligible.tolist(), [0])
        # Only the eligible row comes back; its dense row is untouched.
        self.assertTrue(torch.equal(cf["dense"], dense[:1]))
        # Armor first: 1 armor, then 1 health; other tokens untouched.
        self.assertAlmostEqual(cf["tok_attrs"][0, 1, 1].item(), 0.0, places=6)
        self.assertAlmostEqual(cf["tok_attrs"][0, 1, 0].item(), 0.9, places=6)
        self.assertTrue(torch.equal(cf["tok_attrs"][0, [0, 2]], attrs[0, [0, 2]]))


    def test_decision_gae_matches_definition(self):
        values = [0.5, 0.6, 0.3]
        # lambda 1: every advantage is the final reward minus the state's value.
        self.assertEqual([round(float(x), 6) for x in ta.decision_gae(values, 1.0, 1.0, 1.0)], [0.5, 0.4, 0.7])
        # lambda 0: one-step TD errors; the state after the last decision is terminal.
        self.assertEqual([round(float(x), 6) for x in ta.decision_gae(values, 0.0, 1.0, 0.0)], [0.1, -0.3, -0.3])
        # gamma and lambda compound: A0 = d0 + g*l*(d1 + g*l*d2).
        g, l = 0.9, 0.5
        d = [g * 0.6 - 0.5, g * 0.3 - 0.6, 1.0 - 0.3]
        expected = d[0] + g * l * (d[1] + g * l * d[2])
        self.assertAlmostEqual(float(ta.decision_gae(values, 1.0, g, l)[0]), expected, places=6)

    def test_ppo_targets_use_gae_per_seat(self):
        def step(seat, value, logp=-1.0, action=0):
            return dict(Seat=seat, OldValueProb=value, OldLogProb=logp, ChosenIdx=0, Actions=[dict(ActionType=action)])
        # Seat 1 wins; seat 2's second step has no recorded probability (an opponent move).
        steps = [step(1, 0.5), step(2, 0.4), step(1, 0.7, action=ta.END_TURN), step(2, 0.2, logp=None)]
        games = [dict(Seat=1, Winner=1, Steps=steps)]
        targets = dict(outcome=torch.zeros(4), step_rows=[(i, 0, i) for i in range(4)], eot_rows=[])
        args = SimpleNamespace(mode="ppo", gamma=1.0, gae_lambda=0.5, td_weight=1.0, device=torch.device("cpu"))
        fair, policy = ta.prepare_online_targets(games, targets, args, np.zeros(1, dtype=np.float32), {})
        own = ta.decision_gae([0.5, 0.7], 1.0, 1.0, 0.5)
        other = ta.decision_gae([0.4, 0.2], 0.0, 1.0, 0.5)
        self.assertTrue(np.allclose(policy.numpy(), [own[0], other[0], own[1], 0.0], atol=1e-6))
        self.assertTrue(np.allclose(fair.numpy(), [own[0] + 0.5, other[0] + 0.4, own[1] + 0.7, other[1] + 0.2],
                                    atol=1e-6))


    def test_opponent_pool_keeps_start_recent_and_spread_snapshots(self):
        from types import SimpleNamespace
        args = SimpleNamespace(pool_size=8, pool_every=5, pool_recent=2)
        pool = [["init/aux-best.pt", 0.0, 0]]
        for i in range(1, 4):
            ta.update_opponent_pool(pool, f"run/iter-{i:04d}.pt", i, args)
        self.assertEqual(pool[0][0], "init/aux-best.pt")  # kept while the pool has room
        for i in range(4, 51):
            ta.update_opponent_pool(pool, f"run/iter-{i:04d}.pt", i, args)
            self.assertLessEqual(len(pool), 8)
        names = [entry[0] for entry in pool]
        self.assertNotIn("init/aux-best.pt", names)  # start only fills the pool early on
        self.assertIn("run/iter-0049.pt", names)
        self.assertIn("run/iter-0050.pt", names)
        snaps = sorted(ta.pool_iteration(n) for n in names if ta.pool_iteration(n) < 49)
        self.assertEqual(len(snaps), 6)
        self.assertTrue(all(n % 5 == 0 for n in snaps))
        self.assertLessEqual(snaps[0], 10)          # early history is still covered

    def test_pinned_opponents_stay(self):
        from pathlib import Path
        from types import SimpleNamespace
        for recent in (0, 1):
            args = SimpleNamespace(pool_ckpts=["init/old.pt", "init/b.pt"], pool_pin=["init/a.pt", "init/b.pt"], mode="ppo",
                                   pool_size=8, pool_every=5, pool_recent=recent, out="run")
            pool = ta.initial_opponent_pool(args)
            self.assertEqual([Path(e[0]).name for e in pool], ["a.pt", "b.pt", "old.pt"])
            for i in range(1, 101):
                ta.update_opponent_pool(pool, f"run/iter-{i:04d}.pt", i, args)
                names = [Path(e[0]).name for e in pool]
                self.assertEqual(names[:2], ["a.pt", "b.pt"])
                self.assertLessEqual(len(pool), 8)
            self.assertNotIn("old.pt", names)
            self.assertEqual(len(pool), 8)
            self.assertEqual("iter-0100.pt" in names, True)

    def test_continuation_inherits_pool_of_init_run(self):
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as folder:
            old, new = Path(folder) / "old", Path(folder) / "new"
            old.mkdir(); new.mkdir()
            for i in (200, 215, 220, 225, 226):
                (old / f"iter-{i:04d}.pt").write_bytes(b"x")
            torch.save(dict(pool=[[str(old / f"iter-{i:04d}.pt"), 3.0, 9] for i in (200, 215, 220, 225, 226)]),
                       old / "iter-0226.state.pt")
            args = SimpleNamespace(pool_ckpts=None, mode="ppo", init=old / "iter-0226.pt", pool_size=8, pool_every=5,
                                   pool_recent=2, out=new, pool_from_init=True)
            pool = ta.initial_opponent_pool(args)
            self.assertEqual([Path(e[0]).name for e in pool], ["iter-0200.pt", "iter-0215.pt", "iter-0220.pt",
                                                              "iter-0225.pt"])  # init itself left out, stats reset
            self.assertTrue(all(e[1:] == [0.0, 0] for e in pool))
            self.assertEqual(ta.initial_opponent_pool(SimpleNamespace(**{**vars(args), "pool_from_init": False})), [])
            for i in range(1, 31):
                ta.update_opponent_pool(pool, new / f"iter-{i:04d}.pt", i, args)
                self.assertLessEqual(len(pool), 8)
                if i == 2:  # inherited entries are not this run's iterations: 220/225 must not count as "recent"
                    self.assertEqual(len(pool), 6)
            names = [str(e[0]) for e in pool]
            self.assertIn(str(new / "iter-0030.pt"), names)
            self.assertIn(str(new / "iter-0029.pt"), names)
            # 2 recent + snapshots 5..25 leave room for one inherited opponent: the newest (oldest go first).
            self.assertEqual([Path(n).name for n in names if str(old) in n], ["iter-0225.pt"])
            for i in range(31, 36):
                ta.update_opponent_pool(pool, new / f"iter-{i:04d}.pt", i, args)
            self.assertFalse(any(str(old) in str(e[0]) for e in pool))  # gone once the run has its own history
        rng = __import__("random").Random(0)
        shards = dict((name, (count, hist)) for name, count, hist in ta.opponent_shards(
            SimpleNamespace(self_weight=0.8, pool_weight=0.2, v6fast_weight=0, v5_weight=0, rollout_seeds=200),
            pool, rng))
        count, hist = shards["pool"]
        self.assertEqual(len(hist), count)
        self.assertGreater(len({id(e) for e in hist}), 1)

    def test_pool_draw_follows_recent_results(self):
        import random
        from types import SimpleNamespace
        args = SimpleNamespace(self_weight=0, pool_weight=1, v6fast_weight=0, v5_weight=0, rollout_seeds=4000)

        def share_of_first(decay):
            # Opponent a was beaten 90% for 40 rounds and 30% in the last 10; b always 60%.
            pool = [["a", 0.0, 0], ["b", 0.0, 0]]
            for round_ in range(50):
                ta.decay_pool_results(pool, decay)
                for entry, rate in zip(pool, (0.9 if round_ < 40 else 0.3, 0.6)):
                    entry[1] += 100 * rate
                    entry[2] += 100
            (_, count, drawn), = ta.opponent_shards(args, pool, random.Random(0))
            return sum(entry[0] == "a" for entry in drawn) / count, pool

        share, pool = share_of_first(0.9)
        self.assertAlmostEqual(pool[1][1] / pool[1][2], 0.6, places=6)
        self.assertAlmostEqual(pool[0][2], 100 * (1 - 0.9 ** 50) / 0.1, places=6)  # about 10 rounds of games
        self.assertGreater(share, 0.5)                    # now the harder opponent
        self.assertLess(share_of_first(1.0)[0], 0.35)     # totals still call it easy

    def test_eval_rules_follow_each_checkpoint(self):
        import contextlib
        import io
        from pathlib import Path
        from types import SimpleNamespace
        from eval_autostone import resolve_play_rules
        with TemporaryDirectory() as directory:
            ours, legacy = Path(directory) / "ours.pt", Path(directory) / "r12a.pt"
            torch.save(dict(config={}, vocab={}, state_dict={}, feature_vocab={}), ours)
            torch.save(dict(config={}, vocab={}, state_dict={}, epoch=1), legacy)

            def rules(ckpt, opponent, **given):
                args = SimpleNamespace(**{**dict(ckpt=ckpt, opp_ckpt=opponent, placement_rule=None, quest_keep=None,
                                                 opp_placement_rule=None, opp_quest_keep=None), **given})
                with contextlib.redirect_stdout(io.StringIO()):
                    resolve_play_rules(args)
                return args.placement_rule, args.quest_keep, args.opp_placement_rule, args.opp_quest_keep

            self.assertEqual(rules(ours, legacy), (1, "v2", 0, "all"))
            self.assertEqual(rules(ours, ours), (1, "v2", 1, "v2"))
            self.assertEqual(rules(legacy, ours), (0, "all", 1, "v2"))
            self.assertEqual(rules(ours, None), (1, "v2", None, None))
            self.assertEqual(rules(ours, legacy, placement_rule=0, opp_quest_keep="v2"), (0, "v2", 0, "v2"))

    def test_rollout_archiver(self):
        import gzip
        import tempfile
        import threading
        from pathlib import Path
        from unittest import mock
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            text = {i: "".join(f'{{"i": {i}, "row": {k}}}\n' for k in range(5000)) for i in range(1, 9)}
            for i, value in text.items():
                (out / f"rollout-{i:04d}-self.jsonl").write_bytes(value.encode())
            with ta.RolloutArchiver(2) as archive:
                ta.prune_online_outputs(out, 5, 2, None, archive)
                ta.prune_online_outputs(out, 6, 2, None, archive)  # Files still waiting are not queued twice.
            for i, value in text.items():
                raw, packed = out / f"rollout-{i:04d}-self.jsonl", out / f"rollout-{i:04d}-self.jsonl.gz"
                self.assertEqual((raw.exists(), packed.exists()), (i > 4, i <= 4))
                if i <= 4:
                    self.assertEqual(gzip.decompress(packed.read_bytes()).decode(), value)
            # A failed file is reported and keeps its raw data.
            bad = out / "rollout-0005-self.jsonl"
            with mock.patch.object(ta.gzip, "open", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    with ta.RolloutArchiver(1) as archive:
                        archive(bad)
            self.assertEqual(bad.read_text(), text[5])
            # An error in training ends at once: the running file finishes, waiting ones stay raw, the error survives.
            gate, original = threading.Event(), ta.gzip_rollout
            with mock.patch.object(ta, "gzip_rollout", lambda file: (gate.wait(10), original(file))):
                with self.assertRaisesRegex(RuntimeError, "training"):
                    with ta.RolloutArchiver(1) as archive:
                        for i in (6, 7, 8):
                            archive(out / f"rollout-{i:04d}-self.jsonl")
                        threading.Timer(.3, gate.set).start()
                        raise RuntimeError("training")
            self.assertEqual((out / "rollout-0008-self.jsonl").read_text(), text[8])

    def test_round_timer(self):
        from types import SimpleNamespace
        timer = ta.RoundTimer()
        timer.mark("a")
        timer.mark("b")
        report = timer.report()
        self.assertEqual(list(report), ["a", "b", "total"])
        self.assertAlmostEqual(sum(timer.stages.values()), timer.last - timer.started, places=6)
        slow = timer.report(SimpleNamespace(max_floats=lambda values: [v + 1 for v in values]))
        self.assertGreaterEqual(slow["a"], 1)

    def test_prune_online_outputs(self):
        import gzip
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            for i in range(1, 5):
                (out / f"rollout-{i:04d}-self.jsonl").write_text(f'{{"i": {i}}}\n', encoding="utf-8")
                (out / f"iter-{i:04d}.pt").write_bytes(b"x")
                (out / f"iter-{i:04d}.state.pt").write_bytes(b"x")
            ta.prune_online_outputs(out, 4, 2, 2)
            names = sorted(p.name for p in out.iterdir())
            self.assertIn("rollout-0003-self.jsonl", names)
            self.assertIn("rollout-0004-self.jsonl", names)
            self.assertNotIn("rollout-0002-self.jsonl", names)
            with gzip.open(out / "rollout-0002-self.jsonl.gz", "rt", encoding="utf-8") as f:
                self.assertEqual(f.read(), '{"i": 2}\n')
            self.assertEqual([n for n in names if n.endswith(".state.pt")],
                             ["iter-0003.state.pt", "iter-0004.state.pt"])
            self.assertEqual(len([n for n in names if n.endswith(".pt") and ".state" not in n]), 4)
            ta.prune_online_outputs(out, 4, None, None)
            self.assertEqual(sorted(p.name for p in out.iterdir()), names)
            seen = {}
            argv = ["train_autostone.py", "ppo", "--init", "i.pt", "--out", tmp]
            with patch.object(sys, "argv", argv), patch.object(
                    ta, "train_online", side_effect=lambda a: seen.update(raw=a.keep_raw_rollouts, states=a.keep_states)):
                ta.main()
            self.assertEqual(seen, dict(raw=2, states=2))

    def test_ppo_value_rows_bootstrap_from_next_decision(self):
        def step(seat, turn, cursor, value):
            return dict(Seat=seat, Turn=turn, EventCursor=cursor, OldValueProb=value, OldLogProb=-1.0, ChosenIdx=0,
                        Actions=[dict(ActionType=0)])
        steps = [step(1, 1, 1, 0.5), step(2, 2, 2, 0.4), step(1, 3, 5, 0.7)]
        eots = [dict(Seat=1, Turn=2, EventCursor=2), dict(Seat=2, Turn=3, EventCursor=5)]
        games = [dict(Seat=1, Winner=1, Steps=steps, EotSamples=eots, Turn0Samples=[dict(Seat=1), dict(Seat=2)])]
        targets = dict(outcome=torch.zeros(7), step_rows=[(i, 0, i) for i in range(3)],
                       eot_rows=[(3, 0, 0), (4, 0, 1)], turn0_rows=[(5, 0, 0), (6, 0, 1)])
        lam = 0.5
        args = SimpleNamespace(mode="ppo", gamma=1.0, gae_lambda=lam, td_weight=1.0, device=torch.device("cpu"))
        fair, _ = ta.prepare_online_targets(games, targets, args, np.zeros(1, dtype=np.float32), {})
        own = ta.decision_gae([0.5, 0.7], 1.0, 1.0, lam) + np.array([0.5, 0.7])
        other = ta.decision_gae([0.4], 0.0, 1.0, lam) + np.array([0.4])
        expected = [own[0], other[0], own[1],
                    (1 - lam) * 0.7 + lam * own[1],   # seat 1's end of turn 1 -> its turn-3 decision
                    0.0,                              # seat 2 has no later decision: the outcome
                    (1 - lam) * 0.5 + lam * own[0],   # turn 0 -> the seat's first decision
                    (1 - lam) * 0.4 + lam * other[0]]
        self.assertTrue(np.allclose(fair.numpy(), expected, atol=1e-6))

    def test_ppo_update_from_cached_encoding_matches_reencoding(self):
        from copy import deepcopy
        captured = {}
        with TemporaryDirectory() as directory, \
                patch.object(sys, "argv", ["train_autostone.py", "ppo", "--init", "i.pt", "--out", directory,
                                           "--device", "cpu"]), \
                patch.object(ta, "train_online", side_effect=lambda args: captured.setdefault("args", args)):
            ta.main()
        args = captured["args"]

        def state(value, turn):
            return dict(OwnDeck=[], OppPlayed=[], Tokens=[], Dense108=[value], Turn=turn)

        def game(seed, winner):
            event = dict(EventType=1, IsOwn=1, TargetSide=0, TurnStep=0, Turn=1, Delta6=[1, 0, 0, 0, 0, 0])
            actions = [dict(ActionType=action, SourceTokenIdx=-1, TargetTokenIdx=-1, Position=0, ChooseOne=0,
                            **dict.fromkeys(ta.ACTION_FLAGS, 0)) for action in (ta.END_TURN, 0)]
            steps = [dict(Seat=seat, Turn=turn, State=state(seed / 20 + turn / 10, turn), EventCursor=cursor,
                          Actions=actions, ChosenIdx=turn % 2, OldLogProb=-0.6 - turn / 10,
                          OldValueProb=0.4 + turn / 20)
                     for seat, turn, cursor in ((1, 1, 0), (2, 2, 0), (1, 3, 1))]
            eots = [dict(Seat=1, Turn=1, State=state(seed / 30, 1), EventCursor=1)]
            turn0 = [dict(Seat=seat, Turn=0, State=state(0.0, 0), EventCursor=0) for seat in (1, 2)]
            return dict(Seed=seed, Seat=1, Winner=winner, Turns=3, EventsSeat1=[event], EventsSeat2=[], Steps=steps,
                        EotSamples=eots, Turn0Samples=turn0)

        games = [game(seed, 1 + seed % 2) for seed in range(1, 5)]
        config = ta.AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32, history_layers=1,
                               state_layers=1, policy_hidden=16, value_hidden=16, dropout=0, value_dropout=0)
        torch.manual_seed(5)
        model = ta.AutoStoneNet(1, config)
        encoded = ta.encode_games(games, {}, args, config=config)
        adv, _ = ta.grouped_advantages(games, 1)
        results = []
        for cached in (False, True, True):  # The second cached pass checks that packing leaves the cache intact.
            learner = deepcopy(model)
            optimizer = ta.online_optimizer(learner, 0.01)
            metrics = []
            for _ in range(2):
                for indices in ([2, 0], [3, 1]):
                    metrics += ta.online_update(learner, learner, None, optimizer, [games[i] for i in indices], {},
                                                args, adv[indices], 0.0, 0.0, None, epochs=1,
                                                encoded=[encoded[i] for i in indices] if cached else None)
            results.append((metrics, learner.state_dict()))
        (expected, weights), *others = results
        self.assertGreater(expected[0]["policy_steps"], 0)
        for metrics, state in others:
            self.assertEqual(metrics, expected)
            for key, value in weights.items():
                self.assertTrue(torch.equal(state[key], value), key)

    def test_mode_defaults_do_not_leak_between_modes(self):
        # Subparser set_defaults on shared-parent options used to change them for every mode.
        seen = {}
        def capture(args):
            seen[args.mode] = {k: getattr(args, k) for k in ("seed", "batch_games", "aux_weight", "hand_aux_weight",
                                                       "omniscient_critic")}
        runs = (("value-ft", ["--data-dirs", "d"], "train_value_ft"), ("aux", ["--data", "d"], "train_aux"),
                ("delta-ft", ["--data", "d"], "train_delta_ft"), ("ppo", [], "train_online"))
        with TemporaryDirectory() as directory:
            for mode, extra, target in runs:
                argv = ["train_autostone.py", mode, "--init", "i.pt", "--out", directory, *extra]
                with patch.object(sys, "argv", argv), patch.object(ta, target, side_effect=capture):
                    ta.main()
        self.assertEqual(seen["value-ft"], dict(seed=17, batch_games=8, aux_weight=0.0, hand_aux_weight=0.05,
                                                    omniscient_critic=None))
        self.assertEqual(seen["aux"], dict(seed=17, batch_games=4, aux_weight=0.0, hand_aux_weight=0.0,
                                              omniscient_critic=None))
        self.assertEqual(seen["delta-ft"], dict(seed=42, batch_games=8, aux_weight=0.1, hand_aux_weight=0.05,
                                                   omniscient_critic=None))
        self.assertEqual(seen["ppo"], dict(seed=17, batch_games=2, aux_weight=0.0, hand_aux_weight=0.0,
                                              omniscient_critic=False))

    def test_attach_hand_head_keeps_weights_and_round_trips(self):
        cfg = ta.AutoConfig(v2_shape=(4, 1, 2, 2, 1), d_model=16, n_heads=2, ffn_dim=32, state_layers=1,
                            history_mode="none", history_layers=0, policy_hidden=8, value_hidden=8, sem_dim=16,
                            emb_dim=16, use_omniscient_critic=False, mask_eot_dead_features=True,
                            eot_mask_version=3, feature_layout=2)
        vocab = {"A": 1, "B": 2, "__PUBLIC_OPP_HAND__": 3}
        base = ta.AutoStoneNet(len(vocab) + 1, cfg)
        with TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            # A: class 4 only and generates B into hand; B: neutral legendary.
            (tmp / "standard.json").write_text(json.dumps({"A": [4], "B": [12]}))
            (tmp / "candidate_pools.json").write_text(json.dumps({"A": [{"destination": "Hand", "targets": ["B"]}]}))
            catalog = tmp / "catalog.json"
            catalog.write_text(json.dumps([dict(Id="A", Type="SPELL", Rarity="COMMON"),
                                           dict(Id="B", Type="MINION", Rarity="LEGENDARY")]))
            ta.save_checkpoint(tmp / "base.pt", base, vocab)
            attach = dict(attach_hand_head=True, hand_catalog=catalog, hand_folder=tmp)
            rng = torch.get_rng_state()
            model, _ = ta.load_checkpoint(tmp / "base.pt", "cpu", **attach)
            assert torch.equal(rng, torch.get_rng_state())
            assert model.config.hand_prediction and not model.config.hand_face and model.config.hand_groups == 16
            stored = base.state_dict()
            for key, value in model.state_dict().items():
                if key in stored:
                    assert torch.equal(value, stored[key]), key
                else:
                    assert key.startswith(("hand_query.", "hand_candidates.")), key
            rules = model.hand_candidates
            assert rules.masks[0, 1] and rules.masks[0, 2] and not rules.masks[0, 3]
            assert rules.masks[4, 1] and not rules.masks[5, 1] and rules.masks[5, 2] and rules.masks[15, 2]
            assert rules.source_group[1] == 15 and rules.limits[1] == 2 and rules.limits[2] == 1
            # The new head's initialization is seeded.
            again, _ = ta.load_checkpoint(tmp / "base.pt", "cpu", **attach)
            for key, value in model.state_dict().items():
                assert torch.equal(value, again.state_dict()[key]), key
            # A checkpoint that already has the head is loaded as stored; hand_face=False survives the round trip.
            ta.save_checkpoint(tmp / "hand.pt", model, vocab)
            assert torch.load(tmp / "hand.pt", weights_only=True)["config"]["hand_face"] is False
            loaded, _ = ta.load_checkpoint(tmp / "hand.pt", "cpu", attach_hand_head=True)
            assert loaded.config.hand_prediction and not loaded.config.hand_face and loaded.config.hand_groups == 16
            for key, value in model.state_dict().items():
                assert torch.equal(value, loaded.state_dict()[key]), key
            # Hand checkpoints written before the flag existed keep the doubled public face.
            old = ta.AutoStoneNet(len(vocab) + 1, replace(model.config, hand_face=True))
            ta.save_checkpoint(tmp / "old.pt", old, vocab)
            assert "hand_face" not in torch.load(tmp / "old.pt", weights_only=True)["config"]
            assert ta.load_checkpoint(tmp / "old.pt", "cpu")[0].config.hand_face
            with self.assertRaises(FileNotFoundError):
                ta.load_checkpoint(tmp / "base.pt", "cpu", attach_hand_head=True, hand_catalog=tmp / "missing.json",
                                   hand_folder=tmp)


if __name__ == "__main__":
    unittest.main()
