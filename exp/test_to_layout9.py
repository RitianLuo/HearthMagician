"""Feature layout 9: a converted model plays as before, reads the hints only through bound_proj, and an older resume state loads.

    python exp/test_to_layout9.py LAYOUT8.pt
"""
import argparse
import copy
from dataclasses import asdict
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import to_layout9
import train_autostone as T


def batch(vocab, hints):
    names = [name for name in ("BE_EVENT_103", "TLC_603", "TLC_603e", "CS2_182", "CORE_CS2_029") if name in vocab]
    ids = torch.tensor([[vocab[names[(i + j) % len(names)]] for j in range(6)] for i in range(3)])
    comp, roles = torch.zeros(3, 6, 6, dtype=torch.long), torch.zeros(3, 6, 6, dtype=torch.long)
    comp[0, 1, 0], roles[0, 1, 0] = vocab["TLC_603e"], 4  # an ordinary part beside the hint
    if hints:
        comp[0, 1, 1], roles[0, 1, 1] = vocab["TLC_603"], T.COMP_BOUND
        comp[1, 3, 0], roles[1, 3, 0] = vocab["BE_EVENT_103"], T.COMP_BOUND
    return ids, comp, roles


def pooled(model, vocab, hints, ops):
    """What score_states hands to tok_proj: the card plus its parts."""
    model.ppo_fast_ops = ops
    ids, comp, roles = batch(vocab, hints)
    seen = []
    hook = model.tok_proj.register_forward_pre_hook(lambda module, args: seen.append(args[0]))
    n = ids.shape[0]
    c = model.config
    state = dict(tok_ids=ids, tok_comp_ids=comp, tok_comp_roles=roles, tok_zone=torch.full((n, 6), 3), tok_slot=torch.arange(6).repeat(n, 1),
                 tok_attrs=torch.zeros(n, 6, c.tok_attr_dim), tok_mask=torch.ones(n, 6, dtype=torch.bool), dense=torch.zeros(n, c.dense_dim),
                 deck=ids, deck_counts=torch.ones(n, 6), played=ids, played_counts=torch.ones(n, 6), deck_mask=torch.ones(n, 6, dtype=torch.bool),
                 played_mask=torch.ones(n, 6, dtype=torch.bool))
    try:
        model.score_states(state, None, None, None)
    except Exception:
        if not seen:
            raise
    hook.remove()
    return seen[0]


def check_conversion(stored):
    new = to_layout9.convert(stored)
    size = len(stored["vocab"]) + 1
    old_model, model = (T.AutoStoneNet(size, T.model_config(s["config"])) for s in (stored, new))
    old_model.load_state_dict(stored["state_dict"]), model.load_state_dict(new["state_dict"])
    old_model.eval(), model.eval()
    for ops in (frozenset(), frozenset({"components"}), frozenset({"sparse"})):
        plain = pooled(old_model, stored["vocab"], False, ops)
        assert torch.equal(plain, pooled(model, stored["vocab"], True, ops)), f"hints change an untrained model ({set(ops)})"
        trained = copy.deepcopy(model)
        torch.nn.init.normal_(trained.bound_proj.weight, std=.1)
        now = pooled(trained, stored["vocab"], True, ops)
        assert torch.equal(plain, pooled(trained, stored["vocab"], False, ops)), "cards without hints change"
        changed = (now - plain).abs().sum(-1).gt(0)
        assert changed.nonzero().tolist() == [[0, 1], [1, 3]], changed.nonzero().tolist()
        want = trained.bound_proj(trained.embed_card(torch.tensor(stored["vocab"]["TLC_603"])))
        assert torch.allclose((now - plain)[0, 1], want, atol=1e-5)
        pooled(model, stored["vocab"], True, ops).square().sum().backward()
        assert model.bound_proj.weight.grad.abs().sum() > 0, "bound_proj gets no gradient"
        model.zero_grad(set_to_none=True)
        pooled(model, stored["vocab"], False, ops).square().sum().backward()  # no hint in the batch: still part of the graph (DDP)
        assert model.bound_proj.weight.grad is not None and not model.bound_proj.weight.grad.any()
        model.zero_grad(set_to_none=True)
    # A resume state of the layout 8 run, with moments for every weight.
    before = T.online_optimizer(old_model, 1e-4)
    for value, p in enumerate(p for group in before.param_groups for p in group["params"]):
        before.state[p] = dict(step=torch.tensor(7.), exp_avg=torch.full_like(p, value), exp_avg_sq=torch.ones_like(p))
    moments = {name: before.state[p]["exp_avg"].flatten()[0].item() for name, p in old_model.named_parameters() if p in before.state}
    for split in (False, True):
        if split:
            T.set_weight_decay(before, old_model)
        after = T.online_optimizer(model, 1e-4)
        T.restore_online_optimizer(after, before.state_dict(), model)
        got = {name: after.state[p]["exp_avg"].flatten()[0].item() for name, p in model.named_parameters() if "exp_avg" in after.state.get(p, {})}
        assert got == moments, "moments moved to other weights"
        params = [p for group in after.param_groups for p in group["params"]]
        assert len(params) == len({id(p) for p in params}) == sum(p.requires_grad for p in model.parameters())
        again = T.online_optimizer(model, 1e-4)  # and its own state loads again
        T.restore_online_optimizer(again, after.state_dict(), model)


def test_layout9_conversion():
    """Exercise conversion, bound features and optimizer restore without a saved model."""
    vocab = {name: i for i, name in enumerate(
        ("BE_EVENT_103", "TLC_603", "TLC_603e", "CS2_182", "CORE_CS2_029"), 1)}
    config = T.AutoConfig(sem_dim=16, emb_dim=16, d_model=32, n_heads=4, ffn_dim=32,
                          history_mode="none", history_layers=0, state_layers=1, policy_hidden=16, value_hidden=16,
                          feature_layout=8, tok_attr_dim=56, card_options=True, v2_shape=(6, 2, 3, 2, 1))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(3)
        model = T.AutoStoneNet(len(vocab) + 1, config)
        check_conversion(dict(config=asdict(config), vocab=vocab, state_dict=model.state_dict()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Trusted layout 8 checkpoint")
    args = parser.parse_args()
    check_conversion(torch.load(args.checkpoint, map_location="cpu", weights_only=False))
    print("ok")
