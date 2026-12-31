"""ppo --slot-only: trains nothing but the slot head. The rest of the model stays as it is, so what the head reads (the card,
its context, the own board) is computed once per round and kept on the GPU; many epochs over it then take seconds. Only
decisions that played a card offered in several slots count: the probability of the card itself does not depend on the head."""
import json
import time

import torch

FIELDS = ("card", "context", "bodies", "places", "valid")


@torch.no_grad()
def slot_features(model, packed_round, games, encoded, row_targets, args, autocast, policy_row, slot_code, chunk=2048):
    """One entry per decision that played such a card: the head's inputs, the slots offered (offered [N,8], rule [N]), the slot
    taken, the advantage, and share [N,8]: the log shares now, before any training."""
    model.eval()  # a new process starts in training mode: its first round would read the trunk with dropout (KL jumps of 501, 511, 521)
    info = packed_round.batch["act_info"]
    has = torch.cat([(part[..., 3] >= slot_code).any(1) for part in info.split(65536)]).cpu().numpy()
    parts, count, plan = [], 0, []
    for g, (game, (_, rows)) in enumerate(zip(games, encoded)):
        start = packed_round.starts[g]
        mine = [i for i, row in enumerate(rows) if has[start + i] and policy_row(game, row)]
        if mine:
            parts.append((g, mine))
            count += len(mine)
        if count >= chunk:
            plan.append(parts)
            parts, count = [], 0
    if parts:
        plan.append(parts)
    out, seen = [], []
    hook = model.slot_head.register_forward_pre_hook(lambda module, inputs: seen.append(inputs))
    try:
        for parts in plan:
            inputs, targets = packed_round.subset(parts)
            seen.clear()
            with autocast(args):
                logits = model.forward_game_trajectory(*inputs)["policy_logits"].float()
            (*features, group, slot, first), = seen
            batch, policy_rows = inputs[0], targets["policy_rows"]
            slotted = (batch["act_info"][..., 3] >= slot_code) & batch["act_mask"]
            row, col = slotted.nonzero(as_tuple=True)
            if len(row) != len(slot):
                raise RuntimeError("The slot head saw other actions than the batch holds")
            chosen = torch.full((len(slotted),), -1, device=row.device)
            chosen[policy_rows] = targets["chosen"].to(row.device)
            hit = chosen[row] == col
            table = logits.new_full((len(first.nonzero()), 8), -torch.inf).index_put((group, slot), logits[row, col])
            share = table.log_softmax(-1)  # the card's own logit drops out
            offered = torch.zeros_like(table, dtype=torch.bool).index_put((group, slot), torch.ones_like(first))
            advantage = torch.cat([torch.as_tensor(row_targets[g][1][rows]) for g, rows in parts]).to(row.device)
            step_of = lambda row: row.step_index if hasattr(row, "step_index") else row[10]
            where = torch.tensor([(g, step_of(encoded[g][1][i])) for g, rows in parts for i in rows], device=row.device)[row[hit]]
            keep = group[hit]
            out.append(dict(zip(FIELDS, (x[keep] for x in features)), offered=offered[keep], rule=slot[first][keep],
                            taken=slot[hit], advantage=advantage[row[hit]].float(), share=share[keep], game=where[:, 0], step=where[:, 1]))
    finally:
        hook.remove()
    return {key: torch.cat([part[key] for part in out]) for key in out[0]} if out else None


def slot_shares(head, data, index):
    """[N,8] log shares of the slots, -inf where there is none."""
    offered = data["offered"][index]
    group, slot = offered.nonzero(as_tuple=True)
    share = head(*(data[key][index] for key in FIELDS), group, slot, slot == data["rule"][index][group])
    return share.new_full(offered.shape, -torch.inf).index_put((group, slot), share)


def slot_only_update(model, optimizer, data, args, team=None):
    """Clipped PPO on the shares alone, with an entropy bonus and a zero-avoiding term inside each card. Stops after the epoch
    whose KL from the sampling policy passes --slot-kl. Returns one dict of metrics per step."""
    started = time.time()
    device = next(model.slot_head.parameters()).device
    total = lambda *values: _sum(torch.tensor(values, dtype=torch.float64, device=device), team)
    local = len(data["taken"]) if data else 0
    count = int(total(local)[0])
    least = -int(_max(torch.tensor([-local], device=device), team)[0])
    if not least:
        raise RuntimeError("A card has no decision with a choice of slots in this round")
    adv = data["advantage"]
    mean = total(adv.double().sum().item())[0] / count
    std = (total(((adv - mean) ** 2).double().sum().item())[0] / count).sqrt().clamp_min(1e-6)
    adv = ((adv - mean) / std).float()
    steps = max(1, min(round(count / args.slot_batch), least))
    params = list(model.slot_head.parameters())
    old = data["share"].gather(1, data["taken"][:, None]).squeeze(1)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1000 * getattr(args, "_iteration", 0))
    updates = []
    for epoch in range(args.slot_epochs):
        order = torch.randperm(local, generator=generator, device=device)
        epoch_kl = 0.
        for k in range(steps):
            index = order[local * k // steps:local * (k + 1) // steps]
            whole = total(len(index))[0].item()
            share = slot_shares(model.slot_head, data, index)
            offered = data["offered"][index]
            known = share.masked_fill(~offered, 0.)
            sizes = offered.sum(-1)
            entropy = -(known.exp() * offered * known).sum(-1)
            zero = -known.sum(-1) / sizes - sizes.log()  # KL(uniform || shares)
            delta = (known.gather(1, data["taken"][index][:, None]).squeeze(1) - old[index]).clamp(-20, 20)
            ratio, a = delta.exp(), adv[index]
            pg = -torch.minimum(ratio * a, ratio.clamp(1 - args.clip, 1 + args.clip) * a)
            loss = (pg - args.slot_entropy_coef * entropy + args.slot_kl_coef * zero).sum() / whole
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for p in params:
                _sum(p.grad, team)
            norm = torch.nn.utils.clip_grad_norm_(params, args.slot_clip_grad)
            optimizer.step()
            with torch.no_grad():
                first = known.gather(1, data["rule"][index][:, None]).squeeze(1).exp()
                sums = total(*(x.double().sum().item() for x in (
                    ratio - 1 - delta, pg, entropy, zero, first, entropy / sizes.log(), (ratio - 1).abs() > args.clip))) / whole
            kl, pg, entropy, zero, first, even, clipped = sums.tolist()
            epoch_kl += kl / steps
            updates.append(dict(policy_steps=len(index), approx_kl=kl, slot_pg=pg, slot_entropy=entropy, slot_uniform_kl=zero,
                                slot_rule_share=first, slot_evenness=even, slot_clip_frac=clipped, slot_grad_norm=float(norm),
                                slot_rows=count, slot_epochs_run=epoch + 1.))
        if epoch_kl > args.slot_kl:
            break
    optimizer.zero_grad(set_to_none=True)
    if len(updates) > steps:  # the log shows the last epoch: means over a changing policy say little
        updates = updates[-steps:]
    for u in updates:
        u["slot_epochs_run"], u["slot_seconds"] = epoch + 1., time.time() - started
    return updates


def slot_own_update(model, optimizer, data, args, team=None):
    """--slot-own-update: the head's own epochs next to a normal PPO update. They run first, while the model still is the one that
    played; then the old head comes back with learning rate 0 and PPO trains the rest against unchanged shares. Call the returned
    function after PPO: it puts the trained head in place. Returns (metrics of the head's last epoch, that function)."""
    head = model.slot_head
    copy = lambda: {name: value.clone() for name, value in head.state_dict().items()}
    clone = lambda state: {key: value.clone() if torch.is_tensor(value) else value for key, value in state.items()}
    played = copy()
    updates = slot_only_update(model, optimizer, data, args, team)
    trained, moments = copy(), {p: clone(optimizer.state[p]) for p in head.parameters()}
    head.load_state_dict(played)
    own = {id(p) for p in head.parameters()}
    groups = [group for group in optimizer.param_groups if any(id(p) in own for p in group["params"])]
    if any(id(p) not in own for group in groups for p in group["params"]):
        raise RuntimeError("The slot head needs an optimizer group of its own")
    rates = [group["lr"] for group in groups]
    for group in groups:
        group["lr"] = 0.

    def finish():
        head.load_state_dict(trained)
        for p, state in moments.items():
            optimizer.state[p] = state
        for group, rate in zip(groups, rates):
            group["lr"] = rate

    keys = [key for key in updates[0] if key != "policy_steps"]
    return {f"own_{key}": sum(u[key] for u in updates) / len(updates) for key in keys}, finish


def resumed_rate(mult, log, least_epochs):
    """--slot-halve-below on a resumed run: go on with the multiple the last round left, never above --slot-lr-mult."""
    if not least_epochs or not log.exists():
        return mult
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line.strip()]
    return min(mult, rows[-1].get("slot_next_lr_mult", mult)) if rows else mult


def next_rate(mult, epochs, least_epochs, floor=1.):
    """Half the learning rate when the KL limit stopped the head before least_epochs epochs."""
    return max(min(floor, mult), mult / 2) if epochs < least_epochs else mult


def _sum(tensor, team):
    if team:
        torch.distributed.all_reduce(tensor)
    return tensor


def _max(tensor, team):
    if team:
        torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX)
    return tensor
