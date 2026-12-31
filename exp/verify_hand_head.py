"""Verify a short hand-labelled rollout without performing any weight updates.

A --model without a hand head gets one attached (load_checkpoint(attach_hand_head=True)); the check then also
requires the attached model's policy, value and Delta6 outputs to equal the original's exactly.
"""
import argparse
import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import torch
from effect_encoder import HAND
from train_autostone import hand_aux_loss, load_checkpoint, trajectory_batch


def verify_candidates(model, vocab):
    rules = model.hand_candidates
    masks = rules.masks
    device = masks.device
    # Hold the logits fixed and change only publicly observed facts.
    hero = 4
    inside = (masks[hero] & masks[0]).nonzero()[0,0]
    outside = (~masks[hero] & masks[0]).nonzero()[0,0]
    source = (rules.source_group > 0).nonzero()[0,0]
    pool = masks[rules.source_group[source]]
    attrs = torch.zeros(4,1,44,device=device)
    attrs[:2,0,3] = 1
    attrs[2,0,10] = 1
    attrs[3,0,6] = 1
    public = dict(tok_attrs=attrs, tok_comp_ids=torch.zeros(4,1,6,dtype=torch.long,device=device),
                  dense=torch.zeros(4,128,device=device), played=inside.expand(4,1),
                  played_counts=torch.zeros(4,1,device=device))
    public["dense"][:,127] = hero/14
    public["tok_comp_ids"][2,0,1] = source
    public["played_counts"][1,0] = rules.limits[inside]
    rows = torch.arange(4,device=device)
    scores = rules(torch.zeros(4,len(vocab),device=device), public, rows, rows*0)
    assert scores[0,inside-1] > scores[0,outside-1]
    assert scores[1,inside-1] < scores[0,inside-1]
    assert scores[2,(pool & masks[0])[1:]].min() > scores[2,(~pool & masks[0])[1:]].max()
    assert torch.isfinite(scores[:,masks[0,1:]]).all()
    assert torch.isneginf(scores[:,vocab[HAND]-1]).all()
    assert scores[3,masks[0,1:]].eq(0).all()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout")
    parser.add_argument("--model", default="checkpoints/pilot-v2-hand-mlp-260747.pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    args = parser.parse_args()
    model,vocab = load_checkpoint(args.model, device)
    model.eval()
    original = None
    if not model.config.hand_prediction:
        original = model
        model, vocab = load_checkpoint(args.model, device, attach_hand_head=True)
        model.eval()
    if model.config.hand_groups:
        verify_candidates(model, vocab)
    with open(args.rollout, encoding="utf-8-sig") as f:
        game = json.loads(next(f))
    slots = known = sources = 0
    for step in game["Steps"]:
        tokens = [t for t in step["State"]["Tokens"] if t["CardId"] == HAND]
        labels = step.get("OppHandIds") or []
        assert sorted(t["Slot"] for t in tokens) == list(range(len(labels)))
        for t in tokens:
            slots += 1
            assert sum(t["Attrs"][3:13]) == 1
            sources += bool(t["CompIds"][1])
            if t["Attrs"][13]:
                known += 1
                assert t["CompIds"][0] == labels[t["Slot"]]
            else:
                assert not t["CompIds"][0]
    game["Steps"] = game["Steps"][:8]
    game["EotSamples"] = game["Turn0Samples"] = []
    settings = SimpleNamespace(in_turn_vf_weight=1, turn0_weight=.1)

    def encode(g):
        return trajectory_batch([g], vocab, device, settings, config=model.config)

    inputs,targets = encode(game)
    expected = sum(1 for s in game["Steps"] for t in s["State"]["Tokens"]
                   if t["CardId"] == HAND and not t["Attrs"][13] and
                   vocab.get(s["OppHandIds"][t["Slot"]]))
    assert len(targets["hand_targets"]) == expected > 0
    changed = copy.deepcopy(game)
    for step in changed["Steps"]:
        step["OppHandIds"] = ["GAME_005"] * len(step.get("OppHandIds") or [])
    altered,alt_targets = encode(changed)
    assert not torch.equal(targets["hand_targets"], alt_targets["hand_targets"])
    assert all(torch.equal(x, altered[0][key]) for key,x in inputs[0].items())
    with torch.no_grad():
        # Use the same attention kernels on both sides of the privacy check.
        baseline = model.forward_game_trajectory(*inputs, predict_hand=True)
        other = model.forward_game_trajectory(*altered)
    for key in ("policy_logits","value_logit"):
        torch.testing.assert_close(baseline[key], other[key], rtol=0, atol=0)
    unchanged = "n/a"
    if original is not None:
        plain = SimpleNamespace(in_turn_vf_weight=1, turn0_weight=.1)
        own_inputs, _ = trajectory_batch([game], vocab, device, plain, config=original.config)
        with torch.no_grad():
            before = original.forward_game_trajectory(*own_inputs, return_aux=True)
            after = model.forward_game_trajectory(*inputs, return_aux=True, predict_hand=True)
            model.config = replace(model.config, hand_face=True)
            doubled = model.forward_game_trajectory(*inputs, return_aux=True)
            model.config = replace(model.config, hand_face=False)
        keys = [k for k in ("policy_logits", "value_logit", "pred_delta6") if k in before]
        for key in keys:
            torch.testing.assert_close(before[key], after[key], rtol=0, atol=0)
        # Sensitivity: with public faces in hand the doubled-face input must change something.
        changed = any(not torch.equal(before[k], doubled[k]) for k in keys)
        unchanged = f"exact ({', '.join(keys)}); hand_face=True would change outputs: {changed}"
    out = model.forward_game_trajectory(*inputs, predict_hand=True)
    loss = hand_aux_loss(model, out, targets)
    loss.backward()
    for layer in (model.hand_query, model.state_blocks[0]):
        grad = next(layer.parameters()).grad
        assert torch.isfinite(grad).all() and grad.norm() > 0
    print(f"slots={slots} known={known} sources={sources} labels_checked={expected} loss={loss.item():.4f} "
          f"attached_outputs={unchanged}")


if __name__ == "__main__":
    main()
