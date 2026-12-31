"""Hand priors compiled from public rules only, serialized in V2 checkpoints."""
import json
from pathlib import Path

import torch
from torch import nn


def compile_candidates(vocab, catalog, folder):
    def read(path):
        return json.loads(Path(path).read_text(encoding="utf-8-sig"))

    standard = read(folder / "standard.json")
    pools = read(folder / "candidate_pools.json")
    cards = {c["Id"]: c for c in read(catalog)}
    if "JAIL_384" in cards:
        standard["JAIL_384"] = [10]  # Chainbreaker Hogger, Warrior
    if not standard or not all(standard.values()):
        raise ValueError("Invalid Standard class manifest")
    # The wire class is CardClass / 14. Index 0 is the unrestricted fallback.
    groups = [set() for _ in range(15)]
    for cid, classes in standard.items():
        for hero in range(1,15):
            if hero in classes or 12 in classes:
                groups[hero].add(cid)
    source_group = torch.zeros(len(vocab)+1, dtype=torch.long)
    for cid, rules in sorted(pools.items()):
        # Union contexts rather than assuming a private cost binding or a specific branch.
        pool = {card for r in rules if r["destination"] == "Hand" for card in r["targets"]}
        if cid in vocab and pool & vocab.keys():
            source_group[vocab[cid]] = len(groups)
            groups.append(pool)
    playable = {"MINION", "SPELL", "LOCATION", "WEAPON", "HERO"}
    ids = [vocab[cid] for cid,c in cards.items() if cid in vocab and c["Type"] in playable]
    masks = torch.zeros(len(groups),len(vocab)+1,dtype=torch.bool)
    masks[0,ids] = True
    for i, group in enumerate(groups[1:],1):
        masks[i,[vocab[c] for c in group if c in vocab]] = True
    limits = torch.zeros(len(vocab)+1,dtype=torch.long)
    for cid in standard:
        if cid in vocab:
            limits[vocab[cid]] = 1 if cards[cid]["Rarity"] == "LEGENDARY" else 2
    return dict(masks=masks, source_group=source_group, limits=limits)


class HandCandidates(nn.Module):
    def __init__(self, size, groups):
        super().__init__()
        self.warrior_id = 0
        self.hogger_id = 0
        self.register_load_state_dict_post_hook(self._restore_hogger)
        self.register_buffer("masks", torch.zeros(groups,size,dtype=torch.bool))
        self.register_buffer("source_group", torch.zeros(size,dtype=torch.long))
        self.register_buffer("limits", torch.zeros(size,dtype=torch.long))

    @torch.no_grad()
    def configure_hogger(self, vocab):
        # Call after loading buffers. Older checkpoints omit Hogger from Standard.
        self.warrior_id = vocab.get("HERO_01", 0)
        self.hogger_id = vocab.get("JAIL_384", 0)
        self._restore_hogger(self, None)

    @torch.no_grad()
    def _restore_hogger(self, module, incompatible_keys):
        # A later resume/EMA state may still contain the pre-fix buffers.
        if self.hogger_id:
            self.masks[10, self.hogger_id] = True
            self.limits[self.hogger_id] = 1

    def forward(self, logits, public, rows, positions):
        attrs = public["tok_attrs"][rows,positions]
        hero = (public["dense"][rows,127]*14).round().long().clamp(0,14)
        source = public["tok_comp_ids"][rows,positions,1].long()
        drawn = attrs[:,[3,7,8,9]].gt(0).any(1)
        generated = attrs[:,[4,10,12]].gt(0).any(1)
        group = torch.where(drawn, hero, self.source_group[source] * generated.long())
        # Class and source are fallible priors (theft, shuffled tokens, mixed pools).
        scores = logits.float() - 4.0 * (~self.masks[group,1:])
        played = public["played"][rows].long()
        limits = self.limits[played]
        # Archived trajectories often lack dense[127]. Only use public opponent
        # evidence here, never our hero, hand labels or private deck contents.
        if self.hogger_id:
            possible = ((public["played"] == self.hogger_id) & (public["played_counts"] > 0)).any(1)
            if self.warrior_id and "tok_zone" in public and "tok_ids" in public:
                possible = possible | ((public["tok_zone"] == 2) &
                                       (public["tok_ids"] == self.warrior_id)).any(1)
            copied = possible[rows, None] & (limits == 1) & (played != self.hogger_id)
            limits = limits + copied.long()
        spent = drawn[:,None] & (limits > 0) & (public["played_counts"][rows] >= limits)
        scores.scatter_add_(1, (played-1).clamp_min(0), -2.0 * spent.float())
        return scores.masked_fill(~self.masks[0,1:], -torch.inf)
