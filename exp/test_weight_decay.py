"""--weight-decay: groups, values, Adam moments and a resumed run. Run from exp/."""
import io
from pathlib import Path

import pytest
import torch

import train_autostone as ta

ROUND = Path(__file__).resolve().parents[1] / "checkpoints/model.pt"  # a real round, with its .state.pt
STATE = ta.training_state_path(ROUND)


class Net(torch.nn.Module):
    def __init__(self, parts=("trunk", "card_delta", "value_head", "value_menu", "mull_head", "option_proj")):
        super().__init__()
        for name in parts:
            self.add_module(name, torch.nn.Linear(3, 3))

    def forward(self, x):
        return sum(part(x).pow(2).sum() for part in self.children())


def step(net, optimizer):
    optimizer.zero_grad(); net(torch.ones(2, 3)).backward(); optimizer.step()


def decays(net, optimizer):
    names = {id(p): n for n, p in net.named_parameters()}
    found = [(names[id(p)], g["weight_decay"]) for g in optimizer.param_groups for p in g["params"]]
    assert len(found) == len(dict(found)) == sum(p.requires_grad for p in net.parameters())  # each one once
    return dict(found)


def wanted(net, values):
    """The rule of the option, by name only."""
    parts = dict(zip(("value_head", "value_menu", "card_delta"), values[1:]))
    return {n: parts.get(n.split(".")[0], values[0]) for n, p in net.named_parameters() if p.requires_grad}


def through_disk(optimizer):
    file = io.BytesIO(); torch.save(optimizer.state_dict(), file); file.seek(0)
    return torch.load(file, map_location="cpu", weights_only=False)


def test_groups_values_and_resume():
    torch.manual_seed(0)
    net = Net(); old = ta.online_optimizer(net, 1e-3); step(net, old); step(net, old)
    moments = {n: old.state[p]["exp_avg"].clone() for n, p in net.named_parameters()}
    # From a state with the old groups, as at the start of the new run.
    new = ta.online_optimizer(net, 1e-3); ta.restore_online_optimizer(new, through_disk(old), net)
    ta.set_weight_decay(new, net, (.001, .002, .01, .05))
    want = dict(trunk=.001, card_delta=.05, value_head=.002, value_menu=.01, mull_head=.001, option_proj=.001)
    assert decays(net, new) == {f"{k}.{w}": v for k, v in want.items() for w in ("weight", "bias")}
    assert all(torch.equal(new.state[p]["exp_avg"], moments[n]) for n, p in net.named_parameters())
    step(net, new)
    # And again from its own state: without the option its values stay, another choice replaces them.
    for values in ((.001, .002, .01, .05), None, (.003, .004, .005, .006)):
        again = ta.online_optimizer(net, 1e-3); ta.restore_online_optimizer(again, through_disk(new), net)
        if values:
            ta.set_weight_decay(again, net, values)
        assert decays(net, again) == wanted(net, values or (.001, .002, .01, .05))
        assert len(again.param_groups) == 6
        assert all(torch.equal(again.state[p]["exp_avg"], new.state[p]["exp_avg"]) for p in net.parameters())


def test_a_run_without_the_option_keeps_its_groups():
    net = Net(); old = ta.online_optimizer(net, 1e-3); step(net, old)
    new = ta.online_optimizer(net, 1e-3); ta.restore_online_optimizer(new, through_disk(old), net)
    assert len(new.param_groups) == 4 and decays(net, new) == wanted(net, (.01, .05, .05, .05))


@pytest.mark.parametrize("frozen", ["value_head", "value_menu", "card_delta", "mull_head", None])
def test_empty_groups_and_frozen_parameters(frozen):
    """A frozen part is in no group; its group is empty. None: a model that has none of the three parts."""
    net = Net() if frozen else Net(("trunk", "mull_head"))
    if frozen:
        getattr(net, frozen).requires_grad_(False)
    values = (.001, .002, .01, .05)
    first = ta.online_optimizer(net, 1e-3); ta.set_weight_decay(first, net, values); step(net, first)
    again = ta.online_optimizer(net, 1e-3); ta.restore_online_optimizer(again, through_disk(first), net)
    assert decays(net, first) == decays(net, again) == wanted(net, values)
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    step(net, again)
    assert {n for n, p in net.named_parameters() if torch.equal(p, before[n])} == {n for n in before if frozen and n.startswith(frozen)}


def test_decay_is_what_the_step_applies():
    net = Net(); optimizer = ta.online_optimizer(net, .1); ta.set_weight_decay(optimizer, net, (.001, .002, .01, .05))
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    for p in net.parameters():
        p.grad = torch.zeros_like(p)
    optimizer.step()
    for n, p in net.named_parameters():
        assert torch.allclose(p, before[n] * (1 - .1 * decays(net, optimizer)[n]))


@pytest.mark.skipif(not (ROUND.exists() and STATE.exists()), reason="needs the model of round 300 and its state")
def test_real_state_of_round_300():
    values = (.001, .001, .01, .05)
    net, _ = ta.load_checkpoint(ROUND, "cpu", attach_hand_head=True, attach_value_menu=True, attach_reply_head=True,
                                attach_mull_head=True, attach_rule_head=True, effect_labels=11, card_options=True)
    saved = torch.load(STATE, map_location="cpu", mmap=True, weights_only=False)["optimizer"]
    # Names of the saved moments: the parameters in the order of the groups of round 300.
    kind = lambda n: 1 if n.startswith(("value_head.", "value_menu.", "card_delta.")) else 2 if n.startswith(
        "mull_head.") else 3 if n.startswith(("option_proj.", "half_proj.")) else 0
    names = sorted((n for n, _ in net.named_parameters()), key=kind)
    ids = [i for g in saved["param_groups"] for i in g["params"]]
    assert len(names) == len(ids) == len(saved["state"])
    entries = {n: saved["state"][i] for n, i in zip(names, ids)}

    def same_moments(optimizer):
        for n, p in net.named_parameters():
            entry = optimizer.state[p]
            assert entry.keys() == entries[n].keys() == {"step", "exp_avg", "exp_avg_sq"}
            assert entry["exp_avg"].shape == p.shape and all(torch.equal(entry[k], entries[n][k]) for k in entry), n

    first = ta.online_optimizer(net, 5e-5); ta.restore_online_optimizer(first, saved, net); same_moments(first)
    assert decays(net, first) == wanted(net, (.01, .05, .05, .05))
    ta.set_weight_decay(first, net, values); same_moments(first)
    assert decays(net, first) == wanted(net, values)
    second = ta.online_optimizer(net, 5e-5); ta.restore_online_optimizer(second, through_disk(first), net); same_moments(second)
    assert decays(net, second) == wanted(net, values)
    # A step that only decays: no gradient and no momentum, a rate large enough to be seen in float32.
    before = {n: p.detach().clone() for n, p in net.named_parameters()}
    for p in net.parameters():
        p.grad = torch.zeros_like(p); second.state[p]["exp_avg"].zero_()
    for group in second.param_groups:
        group["lr"] = .1
    second.step()
    for n, p in net.named_parameters():
        assert torch.allclose(p, before[n] * (1 - .1 * wanted(net, values)[n]), rtol=3e-7, atol=0), n


def test_table_of_enemy_archetypes_gets_a_group_of_its_own():
    class WithTable(Net):
        def __init__(self):
            super().__init__(); self.mull_deck = torch.nn.Embedding(3, 3)

        def forward(self, x):
            return sum(part(x).pow(2).sum() for name, part in self.named_children() if name != "mull_deck") + self.mull_deck.weight.pow(2).sum()
    net = WithTable(); old = ta.online_optimizer(net, 1e-3); ta.set_weight_decay(old, net, (.001, .002, .01, .05)); step(net, old)
    saved, last = through_disk(old), old
    for _ in range(2):  # from the old groups, then from its own state
        new = ta.online_optimizer(net, 1e-3); ta.restore_online_optimizer(new, saved, net); ta.set_weight_decay(new, net, (.001, .002, .01, .05)); ta.split_mull_deck(new, net)
        own = [g for g in new.param_groups if g.get("mull_deck")]
        assert len(own) == 1 and len(own[0]["params"]) == 1 and own[0]["params"][0] is net.mull_deck.weight and own[0]["weight_decay"] == .001 and not own[0].get("mull")
        assert len(decays(net, new)) == len(list(net.parameters()))
        assert all(torch.equal(new.state[p]["exp_avg"], last.state[p]["exp_avg"]) for p in net.parameters())
        step(net, new); saved, last = through_disk(new), new
