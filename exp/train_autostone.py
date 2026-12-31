"""AutoStone V8 model, trajectory data, and training entry point."""

import copy
import functools
import hashlib
import argparse
import codecs
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait as wait_for_futures
from collections import Counter, defaultdict, deque
from contextlib import contextmanager, ExitStack
from copy import deepcopy
from dataclasses import dataclass, asdict, replace
from itertools import zip_longest
import gzip
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
from queue import Empty, Queue
from statistics import mean, pstdev
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from threading import Thread
import time
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
try:  # Same results as json.loads, about twice as fast on game records.
    from orjson import loads as json_loads
except ImportError:
    json_loads = json.loads
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from effect_encoder import HAND, NUMBERS, EffectEncoder
from hand_candidates import HandCandidates
from eval_autostone import (add_reply_search_options, nondefault_search_options, parse_worker_decks,
                            run_sharded_workers, split_seed_ranges)


EXP = Path(__file__).resolve().parent
DEFAULT_EMBEDDINGS = EXP / "runs/v82-assets/card_text_emb_256.json"
DEFAULT_WORKER = EXP / "bin/Release/net10.0/Experiment.dll"
DECK_ROOT = EXP / "decks/ladder-3722"
DEFAULT_DECK_POOL = "top"
DEFAULT_DECKS = DECK_ROOT / DEFAULT_DECK_POOL / "decks.json"
DEFAULT_FAMILIES = DECK_ROOT / "families.json"
# Public rules of the hand head's candidate sets: card catalog, Standard class manifest and generator pools.
DEFAULT_HAND_CATALOG = EXP.parent / "data/ladder-3722/catalog.json"
DEFAULT_HAND_FOLDER = DECK_ROOT


def deck_pools():
    """Named deck pools: subfolders of DECK_ROOT that hold a decks.json (e.g. top = 12 lists, pool = 48)."""
    return sorted(p.parent.name for p in DECK_ROOT.glob("*/decks.json"))


def find_deck_pool(sha256):
    """The named pool whose file has this SHA-256 (for records written before a pool file moved)."""
    for name in deck_pools():
        path = DECK_ROOT / name / "decks.json"
        if file_sha256(path) == sha256:
            return path.resolve()
    return None


def resolve_deck_pool(value):
    """--decks accepts a pool name (top, pool) or a path to a deck JSON file or a folder holding decks.json."""
    text = str(value)
    named = DECK_ROOT / text / "decks.json"
    if "/" not in text and "\\" not in text and named.is_file():  # a bare name always means a named pool
        return named.resolve()
    path = Path(value)
    if path.is_dir():
        path = path / "decks.json"
    if path.is_file():
        return path.resolve()
    raise argparse.ArgumentTypeError(f"Unknown deck pool {value!r}; named pools: {', '.join(deck_pools())}")


def default_dotnet():
    """$DOTNET_ROOT, then a user install, then the SDK unpacked for the P0 benchmark, then PATH (Windows or Linux)."""
    roots = [Path(os.environ["DOTNET_ROOT"])] if os.environ.get("DOTNET_ROOT") else []
    roots += [Path.home() / ".dotnet", EXP.parent / "data/p0/sdk"]
    for root in roots:
        for name in ("dotnet.exe", "dotnet") if sys.platform == "win32" else ("dotnet",):
            if (root / name).is_file():
                return root / name
    return Path("dotnet")


DEFAULT_DOTNET = default_dotnet()
# Checkpoint keys that describe the model itself rather than one training run. They travel with every save.
CARRIED_METADATA = ("feature_vocab", "seed", "hand_seed", "patch_report", "effect_pretraining", "effect_readout",
                    "effect_history", "lineage")
END_TURN = 5
ACTION_FLAGS = ("HasTarget", "TargetIsOwnHero", "TargetIsEnemyHero", "IsMinionPlayWithBoard")
HISTORY_MODES = ("full", "prev_turns", "none")
GLOBAL_DEAD_COUNTER_TAGS = ("TAG_394", "TAG_418")
GLOBAL_DEAD_COUNTER_TAGS_V3 = (*GLOBAL_DEAD_COUNTER_TAGS, "GLOBAL_SPELLS_PLAYED", "GLOBAL_SPELL_SCHOOLS")
EOT_DEAD_TURN_TAGS = ("TAG_406", "TAG_417", "TAG_368", "TAG_398", "TAG_821")


EFFECT_LABELS = (6, 11)
EFFECT_CAP = 10.0  # AutoStats.Effects in AutoStoneWorker.cs clamps every value there: 100 health, 50 cards or minions
# The 12 Effects values of an event -> the 11 labels of each head. The first is mana left: the acting seat's own for the
# Delta6 head, the opponent's for the reply head (the opponent's turn).
DELTA_EFFECTS = list(range(11))
REPLY_EFFECTS = [11, *range(1, 11)]



@dataclass(frozen=True)
class AutoConfig:
    sem_dim: int = 256
    emb_dim: int = 256
    d_model: int = 256
    n_heads: int = 8
    ffn_dim: int = 1024
    history_layers: int = 3
    state_layers: int = 3
    n_plan_tokens: int = 2
    policy_hidden: int = 256
    value_hidden: int = 192
    dropout: float = 0.10
    value_dropout: float = 0.30
    max_events: int = 256
    dense_dim: int = 128
    tok_attr_dim: int = 48  # 44 before the V2 numeric flags (attributes 44-47); 56 with feature layout 4
    max_comp: int = 6
    event_delta_dim: int = 6
    ev_type_vocab: int = 16
    use_omniscient_critic: bool = True
    arch_version: int = 3
    use_delta_head: bool = False
    delta_arch: int = 1
    mask_eot_dead_features: bool = False
    use_clock_head: bool = False
    history_mode: str = "full"
    eot_mask_version: int = 1
    v2_shape: tuple = ()
    v2_text: bool = False
    hand_prediction: bool = False
    hand_groups: int = 0
    # Hand models double the embedding of a publicly known opponent-hand card face before pooling. A hand head
    # attached to a trunk trained without that (load_checkpoint(attach_hand_head=True)) sets False, so the
    # trunk keeps the input it was trained on and only the new head reads it.
    hand_face: bool = True
    continuous_stats: bool = False
    rule_head: bool = False
    # Value head also reads the legal-action menu: a masked mean of the policy's action features (detached, so the
    # value loss does not move the policy side) through a zero-initialized projection added to the value input.
    # With no legal actions, or before the projection is trained, the value is unchanged (MirrorForce-style).
    value_menu: bool = False
    # Privileged critic as a residual on the value head (central critic for PPO): priv logit = value logit (detached)
    # + priv_critic(state representation, opponent hand, opponent deck), last layer zero-initialized, so it starts
    # equal to the value head. Its inputs are detached: the privileged loss trains only priv_critic.
    priv_residual: bool = False
    # priv_residual with PrivAttnCritic in place of the pooled MLP: the state attends to the opponent's hand cards and
    # remaining deck cards (two softmaxes, shared projections), embedded as the trunk embeds its own hand and deck.
    priv_attn: bool = False
    # The policy has learned to mulligan (value-mulligan distillation done, or trained with --mull-mode policy). Older
    # checkpoints read False: their keep/replace steps are untrained, so ppo starts them with teacher iterations.
    mull_policy: bool = False
    # Opponent-reply head: from an end-of-turn state, the opponent's next turn's summed Delta6 (our view). 12 outputs:
    # the expected value, and a quantile trained only with --reply-quantile. Auxiliary only; nothing else reads it.
    reply_head: bool = False
    # Labels of the Delta6 and opponent-reply heads: 6 = Delta6, 11 = from the events' Effects (AutoStats.Effects in
    # AutoStoneWorker.cs). Delta6 stays an input of history models either way.
    effect_labels: int = 6
    horizon_gammas: tuple = ()  # ordered outputs, absent on legacy checkpoints
    # What tells apart options that otherwise look (nearly) the same. A choose-one or either-side play also reads the
    # chosen option's own card (option_card_ids); the upper half of an assembled card gets a projection of its own, as
    # the sum over the halves does not say which card gives the trigger and which the effect. Both start at zero.
    card_options: bool = False
    # Mulligan head: a bias on each "replace" logit of the learnable mulligan (action type 11, ChooseOne 1), from the
    # state summary and the card's token. Keep and replace otherwise differ only by ChooseOne / 3, which the policy
    # never learned to read (logit gap ~0.02). Zero-initialized, so attaching it leaves every output unchanged.
    mull_head: bool = False
    # Rows of mull_deck, the enemy's archetype as input of the mulligan head alone (exp/make_archetypes.py, AutoStoneMullDeck.cs);
    # row 0 = unknown. Zero-initialized. The id comes in the position field of a mulligan action: -1 - id.
    mull_decks: int = 0
    # Encoder feature layout the model was trained on (AutoStoneWorker.AutoFeatureLayout). 1: the original features;
    # 2: hand-made scores and duplicate per-player facts zeroed in place, slots 29-32 hold the V2 board attack;
    # 3: a location is one token; 4: keywords, fatigue, rituals and Sigils (to_layout4.py converts a layout 3 model).
    feature_layout: int = 1
    slot_rule_bonus: float = 2.0  # layout 8: what the hand rule's slot gets on top of the slot head; 0 = every slot alike at first

    def __post_init__(self):
        if self.eot_mask_version not in (1, 2, 3):
            raise ValueError(f"Unsupported eot_mask_version: {self.eot_mask_version}")
        if self.eot_mask_version in (2, 3) and not self.mask_eot_dead_features:
            raise ValueError(f"eot_mask_version {self.eot_mask_version} requires mask_eot_dead_features")
        if self.history_mode not in HISTORY_MODES:
            raise ValueError(f"Unsupported history_mode: {self.history_mode}")
        if self.arch_version not in (1, 2, 3):
            raise ValueError(f"Unsupported AutoStone architecture version: {self.arch_version}")
        if self.delta_arch not in (1, 2):
            raise ValueError(f"Unsupported delta_arch: {self.delta_arch}")
        if self.hand_groups and (not self.hand_prediction or self.hand_groups < 15):
            raise ValueError("Candidate groups require the V2 MLP hand head")
        if self.hand_prediction and not self.v2_shape:
            raise ValueError("Hand prediction requires V2")
        if self.v2_shape and (self.arch_version != 3 or self.history_mode != "none"
                              or self.history_layers != 0 or len(self.v2_shape) != 5):
            raise ValueError("V2 requires v3 feature widths and no history")
        sizes = (self.sem_dim, self.emb_dim, self.d_model, self.n_heads, self.ffn_dim, 1 if self.v2_shape else self.history_layers,
                 self.state_layers, self.policy_hidden, self.value_hidden, self.max_events)
        if min(sizes) < 1 or self.d_model % self.n_heads or self.n_plan_tokens < 0 or self.max_events > 512:
            raise ValueError("Invalid AutoStone model dimensions")
        if self.effect_labels not in EFFECT_LABELS:
            raise ValueError(f"effect_labels must be one of {EFFECT_LABELS}")
        if not all(0 <= p < 1 for p in (self.dropout, self.value_dropout)):
            raise ValueError("Dropout must be in [0, 1)")
        widths = (108, 20, 0, 6, 12) if self.arch_version < 3 else (128, self.tok_attr_dim, 6, 6, 16)
        if self.arch_version == 3 and self.tok_attr_dim not in ((56,) if self.feature_layout >= 4 else (44, 48)):
            raise ValueError("Architecture 3 reads 48 token attributes, 56 with feature layout 4 (44 for checkpoints "
                             "before the numeric flags)")
        if (self.dense_dim, self.tok_attr_dim, self.max_comp, self.event_delta_dim, self.ev_type_vocab) != widths:
            raise ValueError(f"Feature widths must match AutoStone architecture {self.arch_version}")


def model_config(settings):
    settings = dict(settings)
    if settings.get("arch_version", 3) < 3:
        defaults = dict(dense_dim=108, tok_attr_dim=20, max_comp=0, ev_type_vocab=12,
                        sem_dim=settings.get("emb_dim", 128))
        settings = defaults | settings
    return AutoConfig(**settings)


class Attention(nn.Module):
    def __init__(self, config, cross=False):
        super().__init__()
        d = config.d_model
        self.heads = config.n_heads
        self.dropout = config.dropout
        self.cross = cross
        self.qkv = nn.Linear(d, (1 if cross else 3) * d)
        if cross:
            self.kv = nn.Linear(d, 2 * d)
        self.out = nn.Linear(d, d)

    def forward(self, x, memory=None, mask=None, causal=False):
        def heads(t):
            return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)

        if self.cross:
            q = self.qkv(x)
            k, v = self.kv(memory).chunk(2, dim=-1)
        else:
            q, k, v = self.qkv(x).chunk(3, dim=-1)
        if mask is not None and mask.ndim == 2:
            mask = mask[:, None, None]
        y = F.scaled_dot_product_attention(
            heads(q), heads(k), heads(v), attn_mask=mask,
            is_causal=causal and mask is None, dropout_p=self.dropout if self.training else 0.0,
        )
        return self.out(y.transpose(1, 2).flatten(2))


class PreLNBlock(nn.Module):
    def __init__(self, config, cross=False):
        super().__init__()
        d = config.d_model
        self.attn_norm = nn.LayerNorm(d)
        self.attn = Attention(config)
        self.cross = Attention(config, cross=True) if cross else None
        if cross:
            self.cross_norm = nn.LayerNorm(d)
        self.ffn_norm = nn.LayerNorm(d)
        self.ffn = nn.Sequential(nn.Linear(d, config.ffn_dim), nn.GELU(),
                                 nn.Dropout(config.dropout), nn.Linear(config.ffn_dim, d))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x, mask=None, memory=None, hist_mask=None, causal=False):
        x = x + self.dropout(self.attn(self.attn_norm(x), mask=mask, causal=causal))
        if self.cross is not None and memory is not None:
            x = x + self.dropout(self.cross(self.cross_norm(x), memory, hist_mask))
        return x + self.dropout(self.ffn(self.ffn_norm(x)))


class DeltaTokenCrossAttn(nn.Module):
    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.q_norm = nn.LayerNorm(d)
        self.kv_norm = nn.LayerNorm(d)
        self.fwd_attn = Attention(config, cross=True)
        self.bwd_attn = Attention(config, cross=True)
        self.head = nn.Sequential(
            nn.LayerNorm(4 * d), nn.Dropout(config.value_dropout), nn.Linear(4 * d, config.value_hidden),
            nn.GELU(), nn.Dropout(config.value_dropout), nn.Linear(config.value_hidden, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def _pooled_diff(self, query, query_mask, memory, memory_mask, attention):
        has_keys = memory_mask.any(dim=1, keepdim=True)
        safe_mask = memory_mask.clone()
        safe_mask[:, :1] |= ~has_keys
        context = attention(self.q_norm(query), self.kv_norm(memory), mask=safe_mask)
        diff = (query - context.masked_fill(~has_keys.unsqueeze(-1), 0)).float()
        valid = query_mask.unsqueeze(-1)
        count = valid.sum(dim=1)
        mean = diff.masked_fill(~valid, 0).sum(dim=1) / count.clamp_min(1)
        maximum = diff.masked_fill(~valid, torch.finfo(diff.dtype).min).amax(dim=1)
        return mean, maximum.masked_fill(count == 0, 0)

    def forward(self, root_tok, root_mask, eot_tok, eot_mask):
        if root_tok.shape[1] == 0 or eot_tok.shape[1] == 0:
            return eot_tok.new_zeros(eot_tok.shape[0], dtype=torch.float32)
        fwd_mean, fwd_max = self._pooled_diff(eot_tok, eot_mask, root_tok, root_mask, self.fwd_attn)
        bwd_mean, bwd_max = self._pooled_diff(root_tok, root_mask, eot_tok, eot_mask, self.bwd_attn)
        features = torch.cat((fwd_mean, fwd_max, bwd_mean, bwd_max), dim=-1).to(eot_tok.dtype)
        return self.head(features).squeeze(-1).float()


class ClockMeasureHead(nn.Module):
    def __init__(self, config):
        super().__init__()
        width, hidden = 2 * config.d_model, config.value_hidden
        self.features = nn.Sequential(
            nn.LayerNorm(width), nn.Dropout(config.value_dropout), nn.Linear(width, hidden), nn.GELU(),
            nn.Dropout(config.value_dropout), nn.Linear(hidden, hidden), nn.GELU(),
        )
        self.goldfish = nn.Linear(hidden, 10)
        self.survival = nn.Linear(hidden, 10)
        self.outcomes = nn.Linear(hidden, 4)

    def forward(self, h_eot):
        hidden = self.features(h_eot)
        output = dict(zip(("survived_logit", "next_hp", "next_board_cnt", "next_board_atk"),
                          self.outcomes(hidden).float().unbind(-1)))
        output["goldfish_logits"] = self.goldfish(hidden).float()
        output["survival_logits"] = self.survival(hidden).float()
        return output


class ClockMetrics(NamedTuple):
    goldfish_expected: torch.Tensor
    survival_expected: torch.Tensor
    goldfish_cdf: torch.Tensor
    survival_cdf: torch.Tensor
    pwin_race: torch.Tensor


def clock_metrics(goldfish, survival):
    """Summarize ten-bin probabilities for turns 0..8 and the censored bin 9."""
    turns = torch.arange(10, device=goldfish.device, dtype=goldfish.dtype)
    # Sum only products for which the survival turn is strictly later.
    later = survival[..., 1:].flip((-1,)).cumsum(-1).flip((-1,))
    return ClockMetrics((goldfish * turns).sum(-1), (survival * turns).sum(-1),
                        goldfish.cumsum(-1)[..., 1:9], survival.cumsum(-1)[..., 1:9],
                        (goldfish[..., :-1] * later).sum(-1))


def clock_metrics_from_logits(goldfish_logits, survival_logits):
    """Summarize predicted clocks from their ten-bin logits."""
    return clock_metrics(goldfish_logits.softmax(-1), survival_logits.softmax(-1))


RULE_BINARY = ("died", "deathrattle", "shield_kept", "frozen", "silenced", "present")
RULE_REGRESS = ("attack", "health", "cost")
RULE_COUNTS = ("own_draw", "own_discard", "own_summon", "own_burn", "opp_draw", "opp_discard", "opp_summon", "opp_burn")
RULE_KINDS = ("hero", "minion", "hand")


class PrivAttnCritic(nn.Module):
    """Residual central critic (priv_attn): a correction to the value logit from the opponent's hidden cards.
    q = Linear(LN(state_rep)) attends separately over the opponent's hand tokens and remaining deck tokens (shared
    LN/key/value projections, a learned type vector per zone, deck logits + log(count) = one token per copy); an empty
    zone reads zeros. MLP(cat(q, hand, deck, hand size / 10, deck size / 30)) -> 1, last layer zero-initialized.
    Tokens come from the trunk's own card embedding (card table -> tok_proj, hand slot embedding, deck count
    projection), detached by the caller: the privileged loss trains only this module."""

    def __init__(self, d, width=128, heads=4, hidden=64):
        super().__init__()
        self.heads = heads
        self.state_proj = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, width))
        self.kv_norm = nn.LayerNorm(d)
        self.key, self.value = nn.Linear(d, width), nn.Linear(d, width)
        self.zone = nn.Parameter(torch.zeros(2, d))
        nn.init.normal_(self.zone, std=0.02)
        self.mlp = nn.Sequential(nn.LayerNorm(3 * width + 2), nn.Linear(3 * width + 2, hidden), nn.GELU(),
                                 nn.Linear(hidden, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def attend(self, q, tokens, mask, bias):
        b, n, _ = tokens.shape
        x = self.kv_norm(tokens)
        c = q.shape[-1] // self.heads
        k = self.key(x).view(b, n, self.heads, c)
        v = self.value(x).view(b, n, self.heads, c)
        qh = q.view(b, self.heads, c)
        logits = torch.einsum("bhc,bnhc->bhn", qh, k) / c ** 0.5 + bias[:, None, :]
        logits = logits.masked_fill(~mask[:, None, :], -1e4)
        weights = logits.softmax(-1) * mask[:, None, :]  # rows without tokens: all zero, no NaN
        return torch.einsum("bhn,bnhc->bhc", weights, v).reshape(b, -1)

    def forward(self, state_rep, hand, hand_mask, deck, deck_mask, deck_counts):
        with torch.autocast(state_rep.device.type, enabled=False):
            state_rep, hand, deck = state_rep.float(), hand.float(), deck.float()
            counts = deck_counts.float() * deck_mask
            q = self.state_proj(state_rep)
            h = self.attend(q, hand + self.zone[0], hand_mask, hand.new_zeros(hand.shape[:2]))
            dk = self.attend(q, deck + self.zone[1], deck_mask, counts.clamp_min(1).log())
            sizes = torch.stack((hand_mask.sum(1) / 10.0, counts.sum(1) / 30.0), dim=-1).float()
            return self.mlp(torch.cat((q, h, dk, sizes), dim=-1)).squeeze(-1)


class SlotHead(nn.Module):
    """Feature layout 8: shares the probability of a card among the slots it can be played in. One transformer layer: each
    slot asks the bodies on the own board, which it sees with their distance to the left or right. Inputs come from the trunk,
    detached by the caller. The last layer starts at zero and the slot of the hand rule has a fixed bonus (0: none)."""

    def __init__(self, d, policy_hidden, width=96, heads=4, rule_bonus=2.0):
        super().__init__()
        self.rule_bonus = rule_bonus
        self.heads = heads
        self.card = nn.Sequential(nn.LayerNorm(d + policy_hidden), nn.Linear(d + policy_hidden, width))
        self.body = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, width))
        self.distance = nn.Embedding(16, width)  # place - slot: -7..-1 left of the slot, 0..6 right of it
        self.left, self.right = nn.Embedding(8, width), nn.Embedding(8, width)  # bodies on either side
        self.q_norm, self.kv_norm = nn.LayerNorm(width), nn.LayerNorm(width)
        self.query, self.key_value = nn.Linear(width, width), nn.Linear(width, 2 * width)
        self.mix = nn.Linear(width, width)
        self.ffn = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.GELU(), nn.Linear(2 * width, width))
        self.out = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 1))
        for table in (self.distance, self.left, self.right):
            nn.init.normal_(table.weight, std=0.02)
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, card, context, bodies, places, valid, group, slot, first):
        """G groups (one card, target and choice each): card [G,d], context [G,h], bodies [G,7,d], places [G,7], valid
        [G,7]. M slots: group, slot [M], first [M] (the hand rule's). Returns the log share of each slot in its group."""
        with torch.autocast(card.device.type, enabled=False):
            x = self.card(torch.cat((card, context), -1).float())[group]
            there = valid[group]
            count = there.sum(-1)
            x = x + self.left(slot.clamp(0, 7)) + self.right((count - slot).clamp(0, 7))
            seen = self.body(bodies.float())[group] + self.distance((places[group] - slot[:, None] + 7).clamp(0, 15))
            q = self.q_norm(x)
            memory = self.kv_norm(torch.cat((x[:, None], seen), 1))  # the slot itself, too, so nothing is ever empty
            mask = torch.cat((torch.ones_like(there[:, :1]), there), 1)
            def split(t):
                return t.unflatten(-1, (self.heads, -1)).transpose(1, 2)
            k, v = self.key_value(memory).chunk(2, -1)
            y = F.scaled_dot_product_attention(split(self.query(q)[:, None]), split(k), split(v), attn_mask=mask[:, None, None])
            x = x + self.mix(y.transpose(1, 2).flatten(2)[:, 0])
            x = x + self.ffn(x)
            score = self.out(x).squeeze(-1) + self.rule_bonus * first
            table = score.new_full((len(card), 8), -torch.inf).index_put((group, slot), score)
            return score - table.logsumexp(-1)[group]


SLOT_CODE = 16


def slot_code(position, rule_slot):
    """act_info's position field. A card offered in several slots (AutoAction.RuleSlot > 0): the hand rule's slot, which is
    all the policy head sees, plus 16 * (its own slot + 1)."""
    return rule_slot - 1 + SLOT_CODE * (position + 1) if rule_slot else position


class RuleOutcomeHead(nn.Module):
    """P0.3 rule outcomes of the chosen action: per-entity changes and per-action card counts."""

    def __init__(self, c):
        super().__init__()
        width = c.d_model + c.policy_hidden + 2  # + is-source / is-target flags of the chosen action
        self.entity = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 256), nn.GELU(),
                                    nn.Linear(256, len(RULE_BINARY) + len(RULE_REGRESS)))
        self.counts = nn.Sequential(nn.LayerNorm(c.policy_hidden), nn.Linear(c.policy_hidden, 128), nn.GELU(),
                                    nn.Linear(128, len(RULE_COUNTS)))

    def forward(self, entity_rep, action_context, roles):
        return self.entity(torch.cat((entity_rep, action_context, roles.to(entity_rep.dtype)), dim=-1)).float()


class AutoStoneNet(nn.Module):
    def __init__(self, vocab_size, config=AutoConfig(), semantic=None):
        super().__init__()
        self.config = c = config
        self.unknown_card_id_start = None
        e, d = c.emb_dim, c.d_model
        if semantic is not None:
            semantic = torch.as_tensor(semantic)
            if semantic.ndim != 2 or semantic.shape[0] != vocab_size:
                raise ValueError("Card text embedding matrix does not match vocabulary")
        if c.arch_version == 3:
            if c.v2_shape:
                self.effects = EffectEncoder(vocab_size, c.v2_shape, e, c.continuous_stats)
                self.collection = nn.Embedding(2, d)
                self.count_proj = nn.Linear(1, d)
                self.register_buffer("inference_table", None, persistent=False)
            if not c.v2_shape or c.v2_text:
                self.register_buffer("sem_emb", torch.zeros(vocab_size, c.sem_dim))
                self.sem_proj = nn.Linear(c.sem_dim, e)
                self.sem_norm = nn.LayerNorm(e)
            self.card_delta = nn.Embedding(vocab_size, e, padding_idx=0)
            if c.v2_shape:
                nn.init.normal_(self.card_delta.weight, std=0.02)
                nn.init.zeros_(self.card_delta.weight[0])
            else:
                nn.init.zeros_(self.card_delta.weight)
            self.comp_role_emb = nn.Embedding(8, e, padding_idx=0)
            self.comp_proj = nn.Linear(e, e)
            if semantic is not None:
                if semantic.shape[1] != c.sem_dim:
                    raise ValueError("Card text embedding width does not match sem_dim")
                self.sem_emb[1:].copy_(semantic[1:].detach())
        else:
            self.init_legacy_embeddings(vocab_size, e, semantic)
        if not c.v2_shape:
            self.ev_type_emb = nn.Embedding(c.ev_type_vocab, e)
            self.actor_emb = nn.Embedding(2, e)
            self.tgt_side_emb = nn.Embedding(7, e)
            self.turn_step_emb = nn.Embedding(16, e)
            self.turn_emb = nn.Embedding(64, e)
            self.ev_delta_proj = nn.Linear(c.event_delta_dim, e)
            if c.arch_version >= 2:
                self.ev_src_proj = nn.Linear(e, e)
                self.ev_tgt_proj = nn.Linear(e, e)
            self.hist_proj = nn.Linear(e, d)
            self.hist_bos = nn.Parameter(torch.empty(1, 1, d))
            self.history_blocks = nn.ModuleList(PreLNBlock(c) for _ in range(c.history_layers))
            self.history_norm = nn.LayerNorm(d)

        self.register_buffer("dense_mean", torch.zeros(c.dense_dim))
        self.register_buffer("dense_std", torch.ones(c.dense_dim))
        self.cls_proj = nn.Linear(c.dense_dim if c.v2_shape else c.dense_dim + 2 * e + d, d)
        self.zone_attr_proj = nn.Linear(c.tok_attr_dim, e)
        self.tok_proj = nn.Linear(e, d)
        self.zone_emb = nn.Embedding(9, d)
        self.slot_emb = nn.Embedding(256, d)
        self.plan_tokens = nn.Parameter(torch.empty(1, c.n_plan_tokens, d))
        self.state_blocks = nn.ModuleList(PreLNBlock(c, cross=not c.v2_shape) for _ in range(c.state_layers))
        self.state_norm = nn.LayerNorm(d)
        if not c.v2_shape:
            nn.init.normal_(self.hist_bos, std=0.02)
        nn.init.normal_(self.plan_tokens, std=0.02)

        self.pol_act = nn.Linear(18 + 2 * d, c.policy_hidden)
        self.pol_head1 = nn.Linear(2 * d + c.policy_hidden, c.policy_hidden)
        self.pol_head2 = nn.Linear(c.policy_hidden, 1)
        self.delta_head = nn.Linear(c.policy_hidden, c.effect_labels) if c.arch_version >= 2 else None
        self.value_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Dropout(c.value_dropout),
                                        nn.Linear(2 * d, c.value_hidden), nn.GELU(),
                                        nn.Dropout(c.value_dropout), nn.Linear(c.value_hidden, 3))
        self.reply_head = None
        if c.reply_head:
            self.reply_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, c.value_hidden), nn.GELU(),
                                            nn.Linear(c.value_hidden, 2 * c.effect_labels))
        self.mull_head = None
        if c.mull_head:
            self.mull_head = nn.Sequential(nn.LayerNorm(2 * d), nn.Linear(2 * d, c.value_hidden), nn.GELU(),
                                           nn.Linear(c.value_hidden, 1))
            nn.init.zeros_(self.mull_head[-1].weight)
            nn.init.zeros_(self.mull_head[-1].bias)
        self.mull_deck = None
        if c.mull_decks:
            if not c.mull_head:
                raise ValueError("mull_decks needs the mulligan head")
            self.mull_deck = nn.Embedding(c.mull_decks, c.value_hidden)
            nn.init.zeros_(self.mull_deck.weight)
        self.value_menu = None
        if c.value_menu:
            self.value_menu = nn.Linear(c.policy_hidden, 2 * d)
            nn.init.zeros_(self.value_menu.weight)
            nn.init.zeros_(self.value_menu.bias)
        self.priv_critic = None
        if c.use_omniscient_critic and c.priv_attn:
            if not c.priv_residual:
                raise ValueError("priv_attn needs priv_residual")
            self.priv_critic = PrivAttnCritic(d)
        elif c.use_omniscient_critic:
            self.priv_critic = nn.Sequential(nn.LayerNorm(2 * d + 2 * e),
                                             nn.Linear(2 * d + 2 * e, c.value_hidden), nn.GELU(),
                                             nn.Linear(c.value_hidden, 1))
            if c.priv_residual:
                nn.init.zeros_(self.priv_critic[-1].weight)
                nn.init.zeros_(self.priv_critic[-1].bias)
        self.delta_adv_head = None
        if c.use_delta_head:
            self.delta_adv_head = nn.Sequential(
                nn.LayerNorm(6 * d), nn.Dropout(c.value_dropout), nn.Linear(6 * d, c.value_hidden),
                nn.GELU(), nn.Dropout(c.value_dropout), nn.Linear(c.value_hidden, 1))
        self.delta_xattn = DeltaTokenCrossAttn(c) if c.use_delta_head and c.delta_arch == 2 else None
        self.clock_head = ClockMeasureHead(c) if c.use_clock_head else None
        self.rule_head = RuleOutcomeHead(c) if c.rule_head else None
        if c.hand_groups:
            self.hand_query = nn.Sequential(nn.LayerNorm(d), nn.Linear(d,512), nn.GELU(), nn.Linear(512,e))
            self.hand_candidates = HandCandidates(vocab_size,c.hand_groups)
        else:
            self.hand_query = nn.Linear(d, e) if c.hand_prediction else None

        # Last, so the optional layers cannot change the initialization of any existing head.
        self.horizon_head = nn.Linear(2 * d, len(c.horizon_gammas)) if c.horizon_gammas else None
        self.option_proj = self.half_proj = None
        if c.card_options:
            self.register_buffer("option_ids", torch.zeros(vocab_size, 2, dtype=torch.long))
            self.option_proj = nn.Linear(e, c.policy_hidden, bias=False)
            self.half_proj = nn.Linear(e, e, bias=False)
            nn.init.zeros_(self.option_proj.weight)
            nn.init.zeros_(self.half_proj.weight)
        self.slot_head = self.place_emb = None
        if c.feature_layout >= 8:
            self.place_emb = nn.Embedding(8, d)  # where a body stands on a board with a location
            nn.init.zeros_(self.place_emb.weight)
            self.slot_head = SlotHead(d, c.policy_hidden, rule_bonus=c.slot_rule_bonus)
        self.bound_proj = None
        if c.feature_layout >= 9:
            self.bound_proj = nn.Linear(e, e, bias=False)  # the cards whose effect hangs on this card or points at it
            nn.init.zeros_(self.bound_proj.weight)

    def predict_clock(self, state_rep):
        if self.clock_head is None:
            raise ValueError("Checkpoint has no clock head")
        return self.clock_head(state_rep)

    def predict_delta_adv(self, h_root, h_eot, root_tok=None, root_mask=None, eot_tok=None, eot_mask=None):
        if self.delta_adv_head is None:
            raise ValueError("Checkpoint has no delta advantage head")
        feat = torch.cat((h_eot, h_eot - h_root, h_eot * h_root), dim=-1)
        base = self.delta_adv_head(feat).squeeze(-1).float()
        if self.delta_xattn is not None:
            if any(x is None for x in (root_tok, root_mask, eot_tok, eot_mask)):
                raise ValueError("delta_arch>=2 requires root/eot token representations and masks")
            base = base + self.delta_xattn(root_tok, root_mask, eot_tok, eot_mask)
        return base

    def init_legacy_embeddings(self, vocab_size, width, semantic):
        self.card_emb = nn.Embedding(vocab_size, width, padding_idx=0)
        nn.init.normal_(self.card_emb.weight, std=0.02)
        with torch.no_grad():
            if semantic is not None:
                self.card_emb.weight[1:].zero_()
                if semantic.shape[1] > width:
                    projection = torch.empty(semantic.shape[1], width)
                    nn.init.orthogonal_(projection)
                    semantic = semantic @ projection
                self.card_emb.weight[1:, :semantic.shape[1]].copy_(semantic[1:])
            self.card_emb.weight[0].zero_()

    def _map_unknown_card_ids(self, ids):
        if self.unknown_card_id_start is not None:
            return ids.masked_fill(ids >= self.unknown_card_id_start, 0)
        return ids

    def train(self, mode=True):
        if mode and self.config.v2_shape:
            self.inference_table = None
        return super().train(mode)

    def card_table(self):
        if self.inference_table is not None:
            return self.inference_table
        table = self.effects() + self.card_delta.weight
        if self.config.v2_text:
            table = table + self.sem_norm(self.sem_proj(self.sem_emb))
        return torch.cat((torch.zeros_like(table[:1]), table[1:]))

    def embed_card(self, ids):
        ids = self._map_unknown_card_ids(ids)
        if self.config.arch_version < 3:
            return self.card_emb(ids)
        if self.config.v2_shape:
            return F.embedding(ids, self.card_table())
        sem = F.embedding(ids, self.sem_emb).to(self.sem_proj.weight.dtype)
        out = self.sem_norm(self.sem_proj(sem)) + self.card_delta(ids)
        return out.masked_fill(ids.eq(0).unsqueeze(-1), 0)

    def mean_cards(self, ids, counts):
        ids = self._map_unknown_card_ids(ids)
        weights = counts * ids.ne(0)
        return (self.embed_card(ids) * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(1)

    def encode_history(self, history):
        src, tgt, metadata, delta = (history[key] for key in ("ev_src", "ev_tgt", "ev_meta", "ev_delta"))
        src, tgt = self._map_unknown_card_ids(src), self._map_unknown_card_ids(tgt)
        kind, actor, side, step, turn = metadata.unbind(-1)
        source, target = self.embed_card(src), self.embed_card(tgt)
        if self.config.arch_version >= 2:
            source = self.ev_src_proj(source).masked_fill(src.eq(0).unsqueeze(-1), 0)
            target = self.ev_tgt_proj(target).masked_fill(tgt.eq(0).unsqueeze(-1), 0)
        embedded = (source + target + self.ev_type_emb(kind) +
                    self.actor_emb(actor) + self.tgt_side_emb(side) + self.turn_step_emb(step) +
                    self.turn_emb(turn) + self.ev_delta_proj(delta))
        events = self.hist_proj(embedded)
        memory = torch.cat((self.hist_bos.to(events.dtype).expand(src.shape[0], -1, -1), events), dim=1)
        # Right padding is invisible to every valid query under causal attention.
        mask = None
        if memory.shape[1] > self.config.max_events + 1:
            index = torch.arange(memory.shape[1], device=memory.device)
            distance = index[:, None] - index
            mask = ((distance >= 0) & ((distance < self.config.max_events) | (index == 0)))[None, None]
        for block in self.history_blocks:
            memory = block(memory, mask=mask, causal=True)
        return self.history_norm(memory)

    def predict_residual_value(self, state_rep, value_logit, batch, lookup=None):
        """priv_residual: the value logit plus a correction from the opponent's hand and remaining deck."""
        if self.config.priv_attn:
            hand_ids = self._map_unknown_card_ids(batch["priv_hand"])
            deck_ids = self._map_unknown_card_ids(batch["priv_deck"])
            embed = lookup if lookup is not None else self.embed_card
            with torch.no_grad():  # the trunk's embedding of the cards, as for its own hand and deck
                slots = torch.arange(hand_ids.shape[1], device=hand_ids.device).clamp_max(self.slot_emb.num_embeddings - 1)
                hand = self.tok_proj(embed(hand_ids)) + self.slot_emb(slots)[None].to(state_rep.dtype)
                counts = batch["priv_counts"]
                deck = self.tok_proj(embed(deck_ids))
                if getattr(self, "count_proj", None) is not None:
                    deck = deck + self.count_proj(counts.float().log1p().unsqueeze(-1)).to(deck.dtype)
            deck_mask = deck_ids.ne(0) & counts.gt(0)
            return value_logit.detach().float() + self.priv_critic(
                state_rep.detach(), hand.detach(), hand_ids.ne(0), deck.detach(), deck_mask, counts).float()
        hand = self.mean_cards(batch["priv_hand"], batch["priv_hand"].ne(0)).detach()
        deck = self.mean_cards(batch["priv_deck"], batch["priv_counts"]).detach()
        x = torch.cat((state_rep.detach(), hand.to(state_rep.dtype), deck.to(state_rep.dtype)), dim=-1)
        return value_logit.detach().float() + self.priv_critic(x).squeeze(-1).float()

    def predict_omniscient_value(self, cls, hist_last, batch, detach=True):
        if self.priv_critic is None:
            raise ValueError("Checkpoint has no omniscient critic")
        if detach:
            cls, hist_last = cls.detach(), hist_last.detach()
        hand = self.mean_cards(batch["priv_hand"], batch["priv_hand"].ne(0))
        deck = self.mean_cards(batch["priv_deck"], batch["priv_counts"])
        return self.priv_critic(torch.cat((cls, hist_last, hand, deck), dim=-1)).squeeze(-1).float()

    # Rows per length bucket for the state blocks in training steps (forwards that record gradients); 0 runs the
    # padded batch as one block. Runtime only, not saved; set from --token-bucket-rows.
    token_bucket_rows = 0
    # Runtime flags on the learner only. Not stored in weights or used by the sampling server.
    ppo_fast_ops = frozenset()

    def state_stack(self, state, mask, memory, hist_mask):
        """The state blocks and final norm over [B, L, d] with key mask [B, L]. Valid outputs do not depend on the
        layout: the blocks have no positional encoding and attention only reads valid keys. With token_bucket_rows,
        each row's valid tokens are moved together, rows are sorted by valid count and run in buckets of that many
        rows, each padded only to its own longest row, and the outputs go back to their original positions; masked
        positions come back as zeros instead of the values computed from padding."""
        size = self.token_bucket_rows
        # Training steps only: the bucket sizes are read on the host, which a CUDA graph capture does not allow,
        # and inference keeps its batch layout.
        if (not size or memory is not None or len(state) == 0 or not torch.is_grad_enabled()
                or (state.is_cuda and torch.cuda.is_current_stream_capturing())):
            for block in self.state_blocks:
                state = block(state, mask, memory, hist_mask)
            return self.state_norm(state)
        lengths = mask.sum(1)
        order = lengths.argsort(stable=True)
        if "buckets" in self.ppo_fast_ops:
            # One set of valid coordinates for the whole batch, not three CUDA nonzero calls per bucket.
            lens = lengths[order]
            row, col = mask[order].nonzero(as_tuple=True)
            src = order[row]
            dst = torch.arange(len(row), device=row.device) - (lens.cumsum(0) - lens)[row]
            sizes = lens.tolist()
            values = state[src, col]
            outputs = []
            start = 0
            for offset in range(0, len(order), size):
                group = sizes[offset:offset+size]
                width = group[-1]
                stop = start + sum(group)
                i, j = row[start:stop] - offset, dst[start:stop]
                x = state.new_zeros(len(group), width, state.shape[-1]).index_put((i, j), values[start:stop])
                packed_mask = torch.arange(width, device=row.device) < lens[offset:offset+size, None]
                for block in self.state_blocks:
                    x = block(x, packed_mask)
                outputs.append(self.state_norm(x)[i, j])
                start = stop
            joined = torch.cat(outputs)
            return joined.new_zeros(state.shape).index_put((src, col), joined)
        outputs, rows, cols = [], [], []
        for index in order.split(size):
            picked = mask.index_select(0, index)
            row, col = picked.nonzero(as_tuple=True)
            width = int(lengths[index].max())
            packed_mask = torch.arange(width, device=mask.device) < lengths[index][:, None]
            # Boolean indexing walks rows in order and positions in order on both sides.
            x = state.new_zeros((len(index), width, state.shape[-1]))
            x = x.index_put((packed_mask.nonzero(as_tuple=True)), state[index[row], col])
            for block in self.state_blocks:
                x = block(x, packed_mask)
            outputs.append(self.state_norm(x)[packed_mask])
            rows.append(index[row])
            cols.append(col)
        values = torch.cat(outputs)
        return values.new_zeros(state.shape[:2] + values.shape[-1:]).index_put((torch.cat(rows), torch.cat(cols)),
                                                                                 values)

    def score_states(self, batch, memory, hist_last, hist_mask, privileged=False, return_aux=False, return_rep=False, horizon=False, policy_only=False):
        dense = (batch["dense"] - self.dense_mean) / self.dense_std
        lookup = self.embed_card
        if self.config.v2_shape:
            cls = self.cls_proj(dense)
            # One differentiable table per batch, shared by all zones and action pointers.
            table = self.card_table()

            def lookup(ids):
                return F.embedding(self._map_unknown_card_ids(ids), table)
        else:
            own = self.mean_cards(batch["deck"], batch["deck_counts"])
            if hist_last is None:
                hist_last = own.new_zeros((own.shape[0], self.config.d_model))
            played = self.mean_cards(batch["played"], batch["played_counts"])
            cls = self.cls_proj(torch.cat((dense, own, played, hist_last), dim=-1))
        cls = cls + self.zone_emb.weight[0].to(cls.dtype)
        base = lookup(batch["tok_ids"])
        if self.config.max_comp and "tok_comp_ids" in batch:
            ids, roles = batch["tok_comp_ids"], batch["tok_comp_roles"]
            ids = self._map_unknown_card_ids(ids)
            mask = ids.ne(0)
            if self.bound_proj is not None:
                # Read by their own layer and left out below: the other parts count as if they were not there.
                bound = mask & roles.eq(COMP_BOUND)
                row, col, k = bound.nonzero(as_tuple=True)
                hints = self.bound_proj(lookup(ids[row, col, k])).to(base.dtype)
                base = base.index_put((row, col), hints, accumulate=True)
                mask = mask & ~bound
                ids, roles = ids.masked_fill(bound, 0), roles.masked_fill(bound, 0)
            upper = None
            if self.half_proj is not None:
                # The two halves are neighbours in the list, the upper one first.
                half = roles.eq(ASSEMBLE_HALF)
                upper = half & ~F.pad(half[..., :-1], (1, 0))
            sparse = "sparse" in self.ppo_fast_ops
            if sparse:
                bi, ti, ci = mask.nonzero(as_tuple=True)
                upper = upper[bi, ti, ci] if upper is not None else None
                ids, roles = ids[bi, ti, ci], roles[bi, ti, ci]
            part = lookup(ids)
            if self.config.hand_prediction and self.config.hand_face:
                # Public face in component 0, creator in 1. Distinguish them before pooling.
                zone = batch["tok_zone"][bi, ti] if sparse else batch["tok_zone"].unsqueeze(-1)
                face = zone.eq(0) & roles.eq(0)
                part = part * (1 + face.unsqueeze(-1).to(part.dtype))
            if sparse:
                valid_parts = self.comp_proj(part + self.comp_role_emb(roles))
                if upper is not None:
                    valid_parts = valid_parts + self.half_proj(part * upper.unsqueeze(-1).to(part.dtype))
                acc_dtype = torch.promote_types(valid_parts.dtype, torch.float32)
                sums = torch.zeros(base.shape, dtype=acc_dtype, device=base.device)
                sums = sums.index_put((bi, ti), valid_parts.to(acc_dtype), accumulate=True)
                count = mask.sum(-1, keepdim=True).clamp_min(1).to(valid_parts.dtype)
                base = base + sums.to(valid_parts.dtype) / count.sqrt()
            elif "components" in self.ppo_fast_ops:
                # Sum(Wx + b) = W sum(x) + count*b. Empty slots contribute neither x nor bias.
                combined = part + self.comp_role_emb(roles)
                pooled = combined.masked_fill(~mask.unsqueeze(-1), 0).sum(-2)
                projected = F.linear(pooled, self.comp_proj.weight)
                if upper is not None:
                    projected = projected + self.half_proj((part * upper.unsqueeze(-1).to(part.dtype)).sum(-2))
                count = mask.sum(-1, keepdim=True).to(projected.dtype)
                base = base + (projected + count * self.comp_proj.bias.to(projected.dtype)) / count.clamp_min(1).sqrt()
            else:
                components = self.comp_proj(part + self.comp_role_emb(roles))
                if upper is not None:
                    components = components + self.half_proj(part * upper.unsqueeze(-1).to(part.dtype))
                components = components.masked_fill(~mask.unsqueeze(-1), 0)
                denom = mask.sum(-1, keepdim=True).clamp_min(1).to(components.dtype).sqrt()
                base = base + components.sum(-2) / denom
        tok = self.tok_proj(base + self.zone_attr_proj(batch["tok_attrs"]))
        tok_slot = batch["tok_slot"]
        if self.place_emb is not None:
            # Bodies on a board with a location: order among the tokens + 8 * (real place + 1).
            placed = (batch["tok_zone"].eq(4) | batch["tok_zone"].eq(5)) & tok_slot.ge(8)
            place = tok_slot.div(8, rounding_mode="floor").sub(1).clamp(0, 7)
            tok = tok + (self.place_emb(place) * placed.unsqueeze(-1)).to(tok.dtype)
            tok_slot = torch.where(placed, tok_slot % 8, tok_slot)
            place = torch.where(placed, place, tok_slot)
        tok = tok + self.zone_emb(batch["tok_zone"]).to(tok.dtype) + self.slot_emb(tok_slot).to(tok.dtype)
        n_plan = self.config.n_plan_tokens
        plan = self.plan_tokens.to(tok.dtype).expand(tok.shape[0], -1, -1)
        valid = batch["tok_mask"]
        parts, masks = [cls.unsqueeze(1), tok], [valid]
        if self.config.v2_shape:
            # Append after pointer-addressable entities so the action indices stay unchanged.
            for zone, key in enumerate(("deck", "played")):
                counts = batch[key + "_counts"]
                cards = self.tok_proj(lookup(batch[key]))
                qty = self.count_proj(counts.float().log1p().unsqueeze(-1))
                parts.append(cards + qty + self.collection.weight[zone].to(cards.dtype))
                masks.append(counts.gt(0))
        state = torch.cat((*parts, plan), dim=1)
        state_mask = torch.cat((valid.new_ones((len(valid), 1)), *masks,
                                valid.new_ones((len(valid), n_plan))), dim=1)
        state = self.state_stack(state, state_mask, memory, hist_mask)
        cls = state[:, 0]
        plan_summary = state[:, -n_plan:].mean(1) if n_plan else cls
        state_rep = torch.cat((cls, plan_summary if self.config.v2_shape else hist_last), dim=-1)
        action = None
        if batch["act_info"].shape[1]:
            flat = "actions" in self.ppo_fast_ops
            mask = batch["act_mask"]
            if flat:
                action_rows, action_cols = mask.nonzero(as_tuple=True)
                def unpack(t):
                    return t.new_zeros((*mask.shape, *t.shape[1:])).index_put((action_rows, action_cols), t)
                info, ids, flags = (batch[k][action_rows, action_cols] for k in ("act_info", "act_ids", "act_flags"))
            else:
                info, ids, flags = batch["act_info"], batch["act_ids"], batch["act_flags"]
            kind, src, tgt, pos, choice = info.unbind(-1)
            src_id, tgt_id = ids.unbind(-1)
            enemy = None
            if self.mull_deck is not None:
                mulligan = kind.eq(MULLIGAN_ACTION)
                enemy = torch.where(mulligan, -1 - pos, 0).clamp(0, self.config.mull_decks - 1)
                pos = torch.where(mulligan, -1, pos)  # only mull_bias sees the enemy's archetype
            slotted = None
            if self.slot_head is not None:
                slotted, slots = pos.ge(SLOT_CODE), pos.div(SLOT_CODE, rounding_mode="floor") - 1
                pos = torch.where(slotted, pos % SLOT_CODE, pos)  # the policy head sees one card, at the hand rule's slot

            def pointer(index, fallback):
                fallback = self._map_unknown_card_ids(fallback)
                row = action_rows if flat else torch.arange(len(state), device=state.device)[:, None]
                entity = state[row, index.clamp(0, tok.shape[1])]
                card = self.tok_proj(lookup(fallback))
                return torch.where(index.unsqueeze(-1) > 0, entity,
                                   card * fallback.ne(0).unsqueeze(-1))

            types = kind.unsqueeze(-1).eq(torch.arange(12, device=kind.device)) if flat else F.one_hot(kind, 12)
            feature = torch.cat((types, pos.unsqueeze(-1) / 7.0, choice.unsqueeze(-1) / 3.0, flags), dim=-1)
            source = pointer(src, src_id)
            action = self.pol_act(torch.cat((feature.to(state.dtype), source, pointer(tgt, tgt_id)), dim=-1))
            if self.option_proj is not None:
                row = action_rows if flat else torch.arange(len(state), device=state.device)[:, None]
                played = torch.where(src > 0, F.pad(batch["tok_ids"], (1, 0))[row, src.clamp(0, tok.shape[1])], src_id)
                option = self.option_ids[self._map_unknown_card_ids(played).long(), (choice.long() - 1).clamp(0, 1)]
                # Mulligan steps use ChooseOne for keep / replace.
                chosen = (choice.eq(1) | choice.eq(2)) & kind.ne(MULLIGAN_ACTION)
                action = action + self.option_proj(lookup(option * chosen)).to(action.dtype)
            action = action.relu()
        if policy_only:
            assert not (privileged or return_aux or return_rep or horizon)
            output = {}
        else:
            value_in, menu = state_rep, None
            if self.value_menu is not None and action is not None:
                weight = batch["act_mask"].unsqueeze(-1).to(action.dtype)
                if slotted is not None:  # a card counts once, however many slots it has
                    once = ~slotted | slots.eq(pos)
                    weight = weight * (unpack(once) if flat else once).unsqueeze(-1).to(weight.dtype)
                menu_actions = unpack(action.detach()) if flat else action.detach()
                menu = (menu_actions * weight).sum(1) / weight.sum(1).clamp_min(1)
                value_in = state_rep + self.value_menu(menu).to(state_rep.dtype)
            elif self.value_menu is not None:
                # No action columns in the whole batch (e.g. a search batch of end-of-turn states). In training such rows sit
                # in batches with actions, where their empty menu gives value_menu(0) = bias; add it here too so serving
                # matches training.
                value_in = state_rep + self.value_menu.bias.to(state_rep.dtype)
            value = self.value_head(value_in).float()
            output = dict(zip(("value_logit", "aux_hp_diff", "aux_turns_left"), value.unbind(-1)))
            if horizon:
                output["horizon"] = self.horizon_head(value_in).float().tanh()
            if self.reply_head is not None:
                output["reply6"] = self.reply_head(state_rep).float()
            if return_rep:
                output["state_rep"] = state_rep
                if menu is not None:
                    output["menu"] = menu
                output["tok_rep"] = state[:, 1:1 + tok.shape[1]]
                output["tok_mask"] = valid
                if self.config.hand_prediction:
                    output["hand_table"] = table
                    if self.config.hand_groups:
                        output["hand_public"] = {k:batch[k] for k in
                                                 ("tok_attrs","tok_comp_ids","tok_zone","tok_ids","dense","played","played_counts")}
        if action is not None:
            context = torch.cat((cls, plan_summary), dim=-1)
            if "split" in self.ppo_fast_ops:
                w = self.pol_head1.weight
                shared = F.linear(context, w[:, :context.shape[-1]], self.pol_head1.bias)
                local = F.linear(action, w[:, context.shape[-1]:])
                action_context = (local + (shared[action_rows] if flat else shared[:, None])).relu()
            else:
                context = context[action_rows] if flat else context[:, None].expand(-1, action.shape[1], -1)
                action_context = self.pol_head1(torch.cat((context, action), dim=-1)).relu()
            logits = self.pol_head2(action_context).squeeze(-1)
            if flat and self.mull_head is not None:
                idx = (kind.eq(MULLIGAN_ACTION) & choice.eq(1)).nonzero().flatten()
                if idx.numel():  # Preserve grad=None (and no AdamW decay) on non-mulligan batches.
                    bias = self.mull_bias(cls[action_rows[idx]], source[idx], enemy[idx] if enemy is not None else None)
                    logits = logits.index_put((idx,), logits[idx] + bias.to(logits.dtype))
            elif self.mull_head is not None:
                replace = kind.eq(MULLIGAN_ACTION) & choice.eq(1) & batch["act_mask"]
                if replace.any():
                    row, col = replace.nonzero(as_tuple=True)
                    bias = self.mull_bias(cls[row], source[row, col], enemy[row, col] if enemy is not None else None)
                    logits = logits.index_put((row, col), logits[row, col] + bias.to(logits.dtype))
            if slotted is not None:
                logits = self.share_slots(logits.float(), batch, state, action_context, action_rows if flat else None, slotted,
                                          slots, pos, src, place)
            if flat:
                logits = unpack(logits)
                if return_aux:
                    action_context = unpack(action_context)
            output["policy_logits"] = logits.float().masked_fill(~batch["act_mask"], -torch.inf)
            if return_aux and self.delta_head is not None:
                output["pred_delta6"] = self.delta_head(action_context).float()
            if return_aux and self.rule_head is not None:
                output["action_context"] = action_context
                output["state_tokens"] = state
        else:
            output["policy_logits"] = state_rep.new_empty((len(state_rep), 0), dtype=torch.float32)
        if privileged:
            output["priv_value_logit"] = (self.predict_residual_value(state_rep, output["value_logit"], batch, lookup)
                                          if self.config.priv_residual
                                          else self.predict_omniscient_value(cls, hist_last, batch))
        return output

    def mull_bias(self, summary, card, enemy=None):
        """The mulligan head; enemy: row of mull_deck (0 = unknown), added before the activation."""
        x = torch.cat((summary, card), dim=-1)
        if enemy is None:
            return self.mull_head(x).squeeze(-1)
        norm, hidden, act, out = self.mull_head
        x = hidden(norm(x))
        return out(act(x + self.mull_deck(enemy.long()).to(x.dtype))).squeeze(-1)

    def share_slots(self, logits, batch, state, context, rows, slotted, slots, rule, src, place):
        """Adds the slot head's log shares to the logits of cards offered in several slots. Their actions stand together,
        the hand rule's slot first (AutoStoneWorker.DescribeAutoActions)."""
        index = slotted.nonzero(as_tuple=True)
        if not index[0].numel():
            return logits
        row = rows[index[0]] if rows is not None else index[0]
        slot, first = slots[index], slots[index].eq(rule[index])
        group = first.long().cumsum(0) - 1
        head = row[first]
        zone = batch["tok_zone"][head].eq(4) & batch["tok_mask"][head]
        at = zone.long().argmax(-1, keepdim=True) + torch.arange(7, device=zone.device)
        inside = at < zone.shape[1]
        at = at.clamp(max=zone.shape[1] - 1)
        tokens = state.detach()
        share = self.slot_head(tokens[head, src[index][first].clamp(0, zone.shape[1])], context.detach()[index][first],
                               tokens[head[:, None], at + 1], place[head].gather(1, at), zone.gather(1, at) & inside,
                               group, slot, first)
        return logits.index_put(index, logits[index] + share)

    def forward(self, batch, return_aux=False, return_rep=False):
        if self.config.history_mode == "none":
            return self.score_states(batch, None, None, None, return_aux=return_aux, return_rep=return_rep)
        lengths = batch["ev_lengths"]
        if self.config.history_mode == "prev_turns":
            lengths = prev_turns_lengths(batch["ev_meta"], lengths)
        width = self.config.max_events
        row = torch.arange(len(lengths), device=lengths.device)
        history = batch
        if batch["ev_src"].shape[1] > width:
            start = (lengths - width).clamp_min(0)
            indices = start[:, None] + torch.arange(width, device=lengths.device)
            history = {key: batch[key][row[:, None], indices] for key in EVENT_FIELDS}
            lengths = lengths.clamp_max(width)
        memory = self.encode_history(history)
        mask = torch.arange(memory.shape[1], device=memory.device)[None, :] <= lengths[:, None]
        return self.score_states(batch, memory, memory[row, lengths], mask, return_aux=return_aux, return_rep=return_rep)

    def hand_logits(self, tokens, table):
        # Shared card keys, cosine similarity. ID zero is reserved for unknown labels.
        query = F.normalize(self.hand_query(tokens).float(), dim=-1)
        keys = F.normalize(table[1:].float(), dim=-1)
        return 16. * (query @ keys.T)

    def predict_hand_labels(self, output, labels):
        """Hand-head logits for labelled (row, position, id) hand slots, inside forward so DDP sees the head's use."""
        rows, positions, ids = labels.unbind(1)
        logits = self.hand_logits(output["tok_rep"][rows, positions], output["hand_table"])
        if self.config.hand_groups:
            logits = self.hand_candidates(logits, output["hand_public"], rows, positions)
            # Never use a hidden label to modify a candidate set.
            ids = ids.masked_fill(~self.hand_candidates.masks[0, ids], 0)
        return dict(hand_pred_logits=logits, hand_pred_ids=ids)

    def value_outputs(self, state_rep, menu=None):
        """The value head's outputs from score_states' state_rep and menu (value-ft with cached trunk features). A row
        without actions has menu 0, which leaves value_menu's bias, as in score_states."""
        if self.value_menu is not None:
            state_rep = state_rep + self.value_menu(menu).to(state_rep.dtype)
        value = self.value_head(state_rep).float()
        return dict(zip(("value_logit", "aux_hp_diff", "aux_turns_left"), value.unbind(-1)))

    def forward_game_trajectory(self, batch, history, history_rows, event_cursors, privileged=False,
                                return_aux=False, predict_hand=False, hand_labels=None, rule_labels=None, horizon=False,
                                policy_only=False):
        """rule_labels: (rule_entities, rule_rows) of the packed targets; the rule head then runs inside forward
        (outputs rule_entity_pred, rule_count_pred), which DDP needs."""
        output = self._forward_game_trajectory(batch, history, history_rows, event_cursors, privileged,
                                               return_aux or rule_labels is not None,
                                               predict_hand or hand_labels is not None, horizon=horizon, policy_only=policy_only)
        if hand_labels is not None and len(hand_labels):
            output.update(self.predict_hand_labels(output, hand_labels))
        if rule_labels is not None and len(rule_labels[0]):
            entities, rows = rule_labels
            output["rule_entity_pred"] = self.rule_head(
                output["state_tokens"][entities[:, 0], entities[:, 1]].float(),
                output["action_context"][entities[:, 0], entities[:, 2]].float(), entities[:, 4:6])
            output["rule_count_pred"] = self.rule_head.counts(output["action_context"][rows[:, 0], rows[:, 1]].float()).float()
        return output

    def _forward_game_trajectory(self, batch, history, history_rows, event_cursors, privileged=False,
                                 return_aux=False, predict_hand=False, horizon=False, policy_only=False):
        if self.config.history_mode == "none":
            return self.score_states(batch, None, None, None, privileged=privileged, return_aux=return_aux,
                                     return_rep=predict_hand, horizon=horizon, policy_only=policy_only)
        if self.config.history_mode == "prev_turns":
            event_cursors = prev_turns_lengths(history["ev_meta"][history_rows], event_cursors)
        width = min(self.config.max_events, history["ev_src"].shape[1])
        memory = self.encode_history({key: history[key][:, :width] for key in EVENT_FIELDS})
        cursors = event_cursors.clamp_max(width)
        shifts = torch.arange(width + 1, device=memory.device)
        valid = shifts <= cursors[:, None]
        selected = memory[history_rows]
        if history["ev_src"].shape[1] > width:
            # Re-encode each late prefix's retained window so deeper layers cannot
            # carry context that is absent from the inference request.
            late = (event_cursors > width).nonzero(as_tuple=True)[0]
            windows, inverse = torch.stack((history_rows[late], event_cursors[late]), dim=1).unique(
                dim=0, return_inverse=True)
            if len(windows):
                encoded = []
                for chunk in windows.split(64):
                    rows, ends = chunk.unbind(1)
                    indices = ends[:, None] - width + shifts[1:] - 1
                    window = {key: history[key][rows[:, None], indices] for key in EVENT_FIELDS}
                    encoded.append(checkpoint(self.encode_history, window, use_reentrant=False)
                                   if torch.is_grad_enabled() else self.encode_history(window))
                selected = selected.index_copy(0, late, torch.cat(encoded)[inverse])
        row = torch.arange(len(cursors), device=memory.device)
        return self.score_states(batch, selected, selected[row, cursors], valid, privileged, return_aux,
                                 return_rep=predict_hand, horizon=horizon, policy_only=policy_only)


def load_semantic(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))["embeddings"]
    vocab = {card: i + 1 for i, card in enumerate(sorted(data.keys() | {"UNKNOWN_SECRET"}))}
    dim = len(next(iter(data.values())))
    embedding = np.zeros((len(vocab) + 1, dim), dtype=np.float32)
    for card, vector in data.items():
        embedding[vocab[card]] = vector
    return vocab, embedding


@torch.no_grad()
def _resize_card_embeddings(model, old_n, new_n, *, semantic_vectors=None):
    if model.config.v2_shape:
        raise ValueError("Recompile V2 card features before changing the vocabulary")
    legacy = model.config.arch_version < 3
    attr = "card_emb" if legacy else "card_delta"
    old = getattr(model, attr)
    weight = old.weight.new_zeros((new_n, old.embedding_dim))
    weight[:old_n].copy_(old.weight)
    embedding = nn.Embedding(new_n, old.embedding_dim, padding_idx=0, _weight=weight,
                             _freeze=not old.weight.requires_grad).train(old.training)
    if not legacy:
        semantic = model.sem_emb.new_zeros((new_n, model.config.sem_dim))
        semantic[:old_n].copy_(model.sem_emb)
        if semantic_vectors is not None:
            vectors = semantic.new_tensor(semantic_vectors)
            if vectors.shape != semantic[old_n:].shape:
                raise ValueError("New card text embedding width does not match sem_dim")
            semantic[old_n:].copy_(vectors)
        model.sem_emb = semantic
    setattr(model, attr, embedding)


def align_reference_vocab(reference, ref_vocab, target_vocab):
    if ref_vocab == target_vocab:
        return reference

    old_n, new_n = len(ref_vocab) + 1, len(target_vocab) + 1
    if (old_n >= new_n
            or any(target_vocab.get(card) != idx for card, idx in ref_vocab.items())
            or {target_vocab[card] for card in target_vocab.keys() - ref_vocab.keys()} != set(range(old_n, new_n))):
        raise ValueError("Reference vocabulary must be an exact prefix of the target vocabulary")

    _resize_card_embeddings(reference, old_n, new_n)
    # Reference models must treat appended IDs as padding, including ID-based masks.
    if reference.unknown_card_id_start is None:
        reference.unknown_card_id_start = old_n
    return reference


def expand_model_vocab(model, vocab, new_embeddings, *, zero_new=False):
    added = sorted(new_embeddings.keys() - vocab.keys())
    if not added:
        return model, vocab

    old_n = len(vocab) + 1
    new_n = old_n + len(added)
    new_vocab = dict(vocab)
    new_vocab.update(zip(added, range(old_n, new_n)))
    if zero_new:
        return align_reference_vocab(model, vocab, new_vocab), new_vocab

    semantic_vectors = [new_embeddings[card] for card in added] if model.config.arch_version >= 3 else None
    _resize_card_embeddings(model, old_n, new_n, semantic_vectors=semantic_vectors)
    return model, new_vocab


def expand_vocab_from_embeddings(model, vocab, extra_embs, *references):
    model, expanded_vocab = expand_model_vocab(model, vocab, extra_embs)
    if expanded_vocab is not vocab:
        for reference in dict.fromkeys(references):
            if reference is not None:
                expand_model_vocab(reference, vocab, extra_embs, zero_new=True)
    return model, expanded_vocab


def save_checkpoint(path, model, vocab, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    config = asdict(model.config)
    if not config["horizon_gammas"]:
        del config["horizon_gammas"]
    if config["effect_labels"] == 6:
        del config["effect_labels"]
    if not config["card_options"]:
        del config["card_options"]
    if not config["continuous_stats"]:
        del config["continuous_stats"]
    if not config["hand_groups"]:
        del config["hand_groups"]
    if not config["hand_prediction"]:
        del config["hand_prediction"]
    if not config["value_menu"]:
        del config["value_menu"]  # older readers of the checkpoint do not know the key
    if not config["priv_residual"]:
        del config["priv_residual"]
    if not config["priv_attn"]:
        del config["priv_attn"]
    if not config["reply_head"]:
        del config["reply_head"]
    if not config["mull_head"]:
        del config["mull_head"]
    if not config["mull_decks"]:
        del config["mull_decks"]
    if not config["mull_policy"]:
        del config["mull_policy"]
    if config["hand_face"] or "hand_prediction" not in config:
        del config["hand_face"]
    if not model.config.v2_shape:
        del config["v2_shape"], config["v2_text"]
    if not model.config.use_delta_head:
        del config["use_delta_head"]
    if not model.config.use_delta_head or model.config.delta_arch == 1:
        del config["delta_arch"]
    if not model.config.mask_eot_dead_features:
        del config["mask_eot_dead_features"]
    if model.config.eot_mask_version == 1:
        del config["eot_mask_version"]
    if not model.config.use_clock_head:
        del config["use_clock_head"]
    if not model.config.rule_head:
        del config["rule_head"]
    if model.config.history_mode == "full":
        del config["history_mode"]
    if model.unknown_card_id_start is not None:
        extra["unknown_card_id_start"] = model.unknown_card_id_start
    torch.save(dict(config=config, vocab=vocab, state_dict=model.state_dict(), **extra), tmp)
    tmp.replace(path)


def checkpoint_feature_layout(path):
    stored = torch.load(path, map_location="cpu", weights_only=False)
    return int(stored.get("config", {}).get("feature_layout", 1))


def data_feature_layout(directory):
    """Layout recorded in a rollout directory's manifest.json; collections before layouts existed used layout 1."""
    manifest = Path(directory) / "manifest.json"
    if not manifest.is_file():
        return 1
    return int(json.loads(manifest.read_text(encoding="utf-8")).get("feature_layout", 1))


def check_feature_layout(config, directories):
    """Training on states encoded with another layout would silently feed the wrong features."""
    wanted = getattr(config, "feature_layout", 1)
    for directory in directories or ():
        found = data_feature_layout(directory)
        if found != wanted:
            raise ValueError(f"{directory} was encoded with feature layout {found}, the model uses {wanted}")


def checkpoint_metadata(path):
    """Model-level metadata worth carrying into derived checkpoints (feature vocabulary, patch, lineage)."""
    stored = torch.load(path, map_location="cpu", weights_only=True)
    return {key: stored[key] for key in CARRIED_METADATA if key in stored}


def patch_build(metadata):
    report = metadata.get("patch_report") or {}
    return report.get("build") if isinstance(report, dict) else None


def engine_patch_build():
    """The card patch last applied to the simulator sources (update_cards.ps1 -Apply writes this report)."""
    report = EXP.parent / "data/patch-report.json"
    try:
        data = json.loads(report.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data.get("build") if data.get("apply") else None


def file_sha256(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def deck_pool_info(path):
    """The deck file exactly as the worker will read it."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Deck file not found: {path}")
    decks = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(decks, dict) or len(decks) < 2:
        raise ValueError(f"{path}: expected a deck-name to deck-code dictionary with at least two decks")
    return dict(path=str(path), sha256=file_sha256(path), labels=sorted(decks))


def deck_weight_mode(text):
    if text in ("uniform", "sqrt", "usage"):
        return text
    if not text.endswith(".json") or not Path(text).is_file():
        raise argparse.ArgumentTypeError("choose uniform, sqrt, usage or an existing .json file")
    return str(Path(text).resolve())


def deck_weights(decks_path, mode):
    """--deck-weights: label -> weight from the ladder popularity recorded in stats.json next to the pool's decks.json,
    or None for uniform. sqrt damps the differences, so rare decks keep a useful share. A JSON file {label: multiple}
    deals the decks it names that many times as often as the others."""
    if mode in (None, "uniform"):
        return None
    path = Path(decks_path)
    if str(mode).endswith(".json"):
        labels = json.loads(path.read_text(encoding="utf-8-sig"))
        given = json.loads(Path(mode).read_text(encoding="utf-8-sig"))
        if set(given) - set(labels) or not all(math.isfinite(value) and value > 0 for value in given.values()):
            raise ValueError(f"{mode}: unknown decks {sorted(set(given) - set(labels))} or multiples that are not positive")
        total = sum(given.get(label, 1) for label in labels)
        return {label: round(given.get(label, 1) / total, 8) for label in labels}
    stats_path = path.with_name("stats.json")
    if not stats_path.is_file():
        raise ValueError(f"--deck-weights {mode} needs {stats_path} (ladder popularity)")
    stats = json.loads(stats_path.read_text(encoding="utf-8-sig"))["decks"]
    weights = {}
    for label in json.loads(path.read_text(encoding="utf-8-sig")):
        match = re.search(r"\((\d+)\)", str(stats.get(label, {}).get("archetype_popularity")).replace(",", ""))
        if match is None or not int(match.group(1)):
            raise ValueError(f"{stats_path}: no ladder popularity for {label!r}")
        weights[label] = int(match.group(1)) ** (.5 if mode == "sqrt" else 1)
    total = sum(weights.values())
    return {label: round(weight / total, 8) for label, weight in weights.items()}


def primary_deck_list(text):
    """--primary-decks: a JSON list of deck labels, dealt in turn; repeat a label to deal it more often (with --deck-weights)."""
    labels = json.loads(Path(text).read_text(encoding="utf-8-sig"))
    if not isinstance(labels, list) or not labels or not all(isinstance(x, str) for x in labels):
        raise argparse.ArgumentTypeError(f"{text}: expected a list of deck labels")
    return labels


def worker_deck_options(args):
    """Explicit, absolute deck options. strict_decks=1 makes the worker fail instead of silently falling back."""
    options = dict(decks=args.decks_info["path"], strict_decks=1)
    weights = deck_weights(args.decks_info["path"], getattr(args, "deck_weights", None))
    if weights:
        options["deck_weights"] = json.dumps(weights)
    if getattr(args, "primary_decks", None):
        options["primary_decks"] = json.dumps(args.primary_decks)
    if getattr(args, "mirror_share", 0):
        options["mirror_share"] = args.mirror_share
    if getattr(args, "infer_decks_info", None):
        options["infer_decks"] = args.infer_decks_info["path"]
    return options


def verify_worker_decks(report, args, games=()):
    """Fail loudly when a worker played a different deck pool than the one the run asked for."""
    if report is None:
        raise RuntimeError("Worker did not report its deck pool (rebuild Experiment.dll)")
    expected = args.decks_info
    if report["decks_sha256"] != expected["sha256"] or report.get("skipped"):
        raise RuntimeError(f"Worker deck pool mismatch: expected {expected['path']} ({expected['sha256'][:12]}), "
                           f"got {report['decks_path']} ({report['decks_sha256'][:12]}), skipped={report.get('skipped')}")
    weights = deck_weights(expected["path"], getattr(args, "deck_weights", None))
    if set(report.get("deck_weights") or {}) != set(weights or {}):
        raise RuntimeError("Worker did not apply --deck-weights (rebuild Experiment.dll)")
    primary = getattr(args, "primary_decks", None)
    if (report.get("primary_decks") or None) != (primary or None):
        raise RuntimeError("Worker did not apply --primary-decks")
    if primary and {game["Primary"] for game in games} - set(primary):
        raise RuntimeError("Games gave the learner a deck outside --primary-decks")
    if abs((report.get("mirror_share") or 0) - (getattr(args, "mirror_share", 0) or 0)) > 1e-9:
        raise RuntimeError("Worker did not apply --mirror-share (rebuild Experiment.dll)")
    infer = getattr(args, "infer_decks_info", None) or expected
    if report["infer_decks_sha256"] != infer["sha256"]:
        raise RuntimeError("Worker inference deck pool mismatch")
    labels = set(report["deck_labels"])
    if labels != set(expected["labels"]):
        raise RuntimeError(f"Worker imported a different deck set: {sorted(labels ^ set(expected['labels']))}")
    unknown = {game[key] for game in games for key in ("Primary", "Opponent")} - labels
    if unknown:
        raise RuntimeError(f"Games used decks outside the requested pool: {sorted(unknown)}")
    return report


def convert_effect_rows(old, name):
    """A Delta6 tensor of an effect head's output layer (weight, bias or Adam moment), one row per output, for the 11
    labels: rows 1-5 keep their place, mana (another meaning now) and the new rows are zero. So is the reply head's own
    hand, which mostly was the automatic draw that no longer counts."""
    halves = {"delta_head": 1, "reply_head": 2}.get(name.split(".")[0])
    if halves is None or len(old) != 6 * halves:
        raise ValueError(f"Cannot convert {name} {tuple(old.shape)} to 11 effect labels")
    new = old.new_zeros((11 * halves, *old.shape[1:]))
    kept = 6 if halves == 1 else 5
    for half in range(halves):
        new[11 * half + 1:11 * half + kept] = old[6 * half + 1:6 * half + kept]
    return new


def convert_effect_heads(state_dict):
    """Both effect heads of a Delta6 checkpoint for the 11 labels. Policy and value do not read these heads."""
    names = [f"{layer}.{part}" for layer in ("delta_head", "reply_head.3") for part in ("weight", "bias")]
    return {**state_dict, **{name: convert_effect_rows(state_dict[name], name) for name in names if name in state_dict}}


ASSEMBLE_HALF = 2  # CompAssembleHalf in AutoStoneWorker.cs
COMP_BOUND = 8  # CompBound: feature layout 9
# ChooseOneOptions.Resolve in the engine: the cards whose options are not named <card>a and <card>b.
OPTION_CARDS = {"CORE_AT_037": ("AT_037a", "AT_037b"), "CORE_EX1_154": ("EX1_154a", "EX1_154b"),
                "CORE_EX1_160": ("EX1_160a", "EX1_160b"), "CORE_OG_047": ("OG_047a", "OG_047b"),
                "CORE_ONY_018": ("ONY_018t", "ONY_018t2"), "CORE_TSC_650": ("TSC_650a", "TSC_650d"),
                "Core_LOE_115": ("LOE_115a", "LOE_115b"), "EDR_525": ("EDR_525A", "EDR_525B"),
                "EDR_570": ("EDR_570A", "EDR_570B"), "EDR_872": ("EDR_872A", "EDR_872B")}


def option_card_ids(vocab):
    """[card id, option - 1] -> card id of that option of a choose-one or either-side card, 0 where there is none."""
    table = torch.zeros(len(vocab) + 1, 2, dtype=torch.long)
    for card, index in vocab.items():
        options = OPTION_CARDS.get(card, (card + "a", card + "b"))
        if all(option in vocab for option in options):
            table[index] = torch.tensor([vocab[option] for option in options])
    return table


def add_card_options(state_dict, vocab, config):
    """state_dict and config with card_options, every output unchanged. Options without effect rows of their own (the
    options in OPTION_CARDS with a capital A / B) get their branch's rows of the card, else they would be told apart by
    their learned card vectors alone."""
    if not config.v2_shape:
        raise ValueError("card_options needs a V2 checkpoint")
    state, table = dict(state_dict), option_card_ids(vocab)
    fields, numeric, ids = (state["effects." + name] for name in ("fields", "numeric", "ids"))
    rows = {card: row for row, card in enumerate(ids.tolist())}
    branch, new = NUMBERS.index("branch"), []
    for card in OPTION_CARDS:
        for number, option in enumerate(table[vocab[card]].tolist() if card in vocab else (), 1):
            row = rows.get(vocab[card])
            if not option or option in rows or row is None:
                continue
            kept = (numeric[row, :, branch] - math.log1p(number)).abs().lt(1e-4) & fields[row, :, 0].ne(0)
            if kept.any():
                parts = [torch.zeros_like(values[row]) for values in (fields, numeric)]
                for part, values in zip(parts, (fields, numeric)):
                    part[:int(kept.sum())] = values[row][kept]
                new.append((*parts, option))
    if new:
        state["effects.fields"] = torch.cat((fields, torch.stack([row[0] for row in new])))
        state["effects.numeric"] = torch.cat((numeric, torch.stack([row[1] for row in new])))
        state["effects.ids"] = torch.cat((ids, ids.new_tensor([row[2] for row in new])))
    state["option_ids"] = table
    state["option_proj.weight"] = torch.zeros(config.policy_hidden, config.emb_dim)
    state["half_proj.weight"] = torch.zeros(config.emb_dim, config.emb_dim)
    shape = (config.v2_shape[0], len(state["effects.ids"]), *config.v2_shape[2:])
    return state, replace(config, card_options=True, v2_shape=shape)


def load_checkpoint(path, device, *, attach_delta_head=False, delta_arch=None, mask_eot_dead_features=None,
                    attach_clock_head=False, history_mode=None, eot_mask_version=None, attach_rule_head=False,
                    attach_hand_head=False, hand_catalog=None, hand_folder=None, hand_seed=42,
                    attach_value_menu=False, attach_reply_head=False, reply_seed=42, attach_mull_head=False,
                    attach_priv_critic=False, priv_attn=False, horizon_gammas=(), effect_labels=None,
                    card_options=False):
    """attach_hand_head gives a V2 checkpoint without hand prediction the MLP hand head and its public candidate
    rules (hand_candidates.compile_candidates over hand_catalog and hand_folder). Existing weights and the trunk's
    input stay as they were (hand_face False); the head is initialized from hand_seed."""
    if history_mode is not None and history_mode not in HISTORY_MODES:
        raise ValueError(f"Unsupported history_mode: {history_mode}")
    if delta_arch is not None and delta_arch not in (1, 2):
        raise ValueError(f"Unsupported delta_arch: {delta_arch}")
    if eot_mask_version not in (None, 1, 2, 3):
        raise ValueError(f"Unsupported eot_mask_version: {eot_mask_version}")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    vocab = checkpoint["vocab"]
    if sorted(vocab.values()) != list(range(1, len(vocab) + 1)):
        raise ValueError("AutoStone vocabulary must use consecutive positive IDs")
    config = model_config({"arch_version": 1, **checkpoint["config"]})
    if history_mode is not None:
        config = replace(config, history_mode=history_mode)
    if eot_mask_version is not None:
        if eot_mask_version < config.eot_mask_version:
            raise ValueError("Cannot downgrade eot_mask_version checkpoint")
        if eot_mask_version > config.eot_mask_version:
            config = replace(config, mask_eot_dead_features=True, eot_mask_version=eot_mask_version)
    if mask_eot_dead_features is False and config.mask_eot_dead_features:
        raise ValueError("Cannot downgrade mask_eot_dead_features checkpoint")
    if mask_eot_dead_features is True and not config.mask_eot_dead_features:
        config = replace(config, mask_eot_dead_features=True)
    if delta_arch is not None and delta_arch < config.delta_arch:
        raise ValueError("Cannot downgrade delta_arch checkpoint")
    target_use_delta = config.use_delta_head or attach_delta_head or delta_arch == 2
    target_delta_arch = max(config.delta_arch, delta_arch or 1)
    upgrade_v1 = target_use_delta and not config.use_delta_head
    upgrade_v2 = target_use_delta and target_delta_arch == 2 and config.delta_arch < 2
    if upgrade_v1 or upgrade_v2:
        config = replace(config, use_delta_head=target_use_delta, delta_arch=target_delta_arch)
    upgrade_clock = attach_clock_head and not config.use_clock_head
    if upgrade_clock:
        config = replace(config, use_clock_head=True)
    upgrade_rule = attach_rule_head and not config.rule_head
    if upgrade_rule:
        config = replace(config, rule_head=True)
    upgrade_hand = attach_hand_head and not config.hand_prediction
    if upgrade_hand:
        if not config.v2_shape:
            raise ValueError("The hand head needs a V2 checkpoint")
        from hand_candidates import compile_candidates
        hand_buffers = compile_candidates(vocab, Path(hand_catalog or DEFAULT_HAND_CATALOG),
                                          Path(hand_folder or DEFAULT_HAND_FOLDER))
        config = replace(config, hand_prediction=True, hand_groups=len(hand_buffers["masks"]), hand_face=False)
    upgrade_menu = attach_value_menu and not config.value_menu
    if upgrade_menu:
        config = replace(config, value_menu=True)  # zero-initialized: the loaded model's outputs are unchanged
    upgrade_reply = attach_reply_head and not config.reply_head
    if upgrade_reply:
        config = replace(config, reply_head=True)
    upgrade_mull = attach_mull_head and not config.mull_head
    if upgrade_mull:
        config = replace(config, mull_head=True)  # zero-initialized last layer: outputs unchanged
    upgrade_priv = attach_priv_critic and not config.use_omniscient_critic
    if upgrade_priv:
        # Starts equal to the value head; priv_attn picks PrivAttnCritic over the pooled MLP.
        config = replace(config, use_omniscient_critic=True, priv_residual=True, priv_attn=priv_attn)
    upgrade_horizon = bool(horizon_gammas) and not config.horizon_gammas
    if upgrade_horizon:
        config = replace(config, horizon_gammas=tuple(horizon_gammas))
    elif horizon_gammas and tuple(horizon_gammas) != tuple(config.horizon_gammas):
        raise ValueError("Requested horizon gammas differ from the checkpoint's ordered outputs")
    stored_labels = config.effect_labels
    if effect_labels and effect_labels != stored_labels:
        if stored_labels != 6:
            raise ValueError("Only checkpoints with the Delta6 labels can change their effect labels")
        config = replace(config, effect_labels=effect_labels)
    state_dict = checkpoint["state_dict"]
    if card_options and not config.card_options:
        state_dict, config = add_card_options(state_dict, vocab, config)
    upgrade = (upgrade_v1 or upgrade_v2 or upgrade_clock or upgrade_rule or upgrade_hand or upgrade_menu or upgrade_reply
               or upgrade_mull or upgrade_priv or upgrade_horizon)
    if upgrade_hand or upgrade_reply or upgrade_mull or upgrade_priv:
        # Only the new heads' initialization depends on the seed; the global RNG is left where it was.
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(hand_seed if upgrade_hand else reply_seed)
            model = AutoStoneNet(len(vocab) + 1, config)
    else:
        model = AutoStoneNet(len(vocab) + 1, config)
    if config.effect_labels != stored_labels:
        state_dict = convert_effect_heads(state_dict)
    if upgrade or attach_clock_head:
        expected = set()
        if upgrade_v1:
            expected.update("delta_adv_head." + name for name in model.delta_adv_head.state_dict())
        if upgrade_v2:
            expected.update("delta_xattn." + name for name in model.delta_xattn.state_dict())
        if upgrade_clock:
            expected.update("clock_head." + name for name in model.clock_head.state_dict())
        if upgrade_rule:
            expected.update("rule_head." + name for name in model.rule_head.state_dict())
        if upgrade_hand:
            expected.update("hand_query." + name for name in model.hand_query.state_dict())
            expected.update("hand_candidates." + name for name in model.hand_candidates.state_dict())
        if upgrade_menu:
            expected.update("value_menu." + name for name in model.value_menu.state_dict())
        if upgrade_reply:
            expected.update("reply_head." + name for name in model.reply_head.state_dict())
        if upgrade_mull:
            expected.update("mull_head." + name for name in model.mull_head.state_dict())
        if upgrade_priv:
            expected.update("priv_critic." + name for name in model.priv_critic.state_dict())
        if upgrade_horizon:
            expected.update("horizon_head." + name for name in model.horizon_head.state_dict())
        model_keys, stored_keys = set(model.state_dict()), set(state_dict)
        missing, unexpected = model_keys - stored_keys, stored_keys - model_keys
        if missing != expected or unexpected:
            raise ValueError(f"Cannot upgrade AutoStone checkpoint: missing={sorted(missing)}, "
                             f"unexpected={sorted(unexpected)}, "
                             f"expected_missing={sorted(expected)}")
    model.load_state_dict(state_dict, strict=not upgrade)
    if upgrade_hand:
        for key, value in hand_buffers.items():
            getattr(model.hand_candidates, key).copy_(value)
    if config.hand_groups:
        model.hand_candidates.configure_hogger(vocab)
    model.unknown_card_id_start = checkpoint.get("unknown_card_id_start")
    return model.to(device), vocab


STATE_FIELDS = {
    "deck": (np.int32, ()), "deck_counts": (np.float32, ()),
    "played": (np.int32, ()), "played_counts": (np.float32, ()),
    "tok_ids": (np.int32, ()), "tok_zone": (np.int32, ()), "tok_slot": (np.int32, ()),
    "act_info": (np.int32, (5,)),
    "act_ids": (np.int32, (2,)), "act_flags": (np.float32, (4,)),
}


def state_fields(config, privileged):
    fields = STATE_FIELDS | {"tok_attrs": (np.float32, (config.tok_attr_dim,))}
    if config.max_comp:
        fields |= {"tok_comp_ids": (np.int32, (config.max_comp,)),
                   "tok_comp_roles": (np.int32, (config.max_comp,))}
    return fields | PRIVATE_FIELDS if privileged else fields


EVENT_FIELDS = {
    "ev_src": (np.int32, ()), "ev_tgt": (np.int32, ()),
    "ev_meta": (np.int32, (5,)), "ev_delta": (np.float32, (6,)),
}
PRIVATE_FIELDS = {"priv_hand": (np.int32, ()), "priv_deck": (np.int32, ()), "priv_counts": (np.float32, ())}


def prev_turns_lengths(ev_meta, lengths):
    width = ev_meta.shape[1]
    if width == 0:
        return torch.zeros_like(lengths)
    pos = torch.arange(width, device=ev_meta.device)[None, :]
    valid = pos < lengths[:, None]
    kind, is_own, turn = ev_meta[..., 0], ev_meta[..., 1], ev_meta[..., 4]
    opp_or_zero = valid & ((turn == 0) | ((is_own == 0) & (kind != 13)))
    last_opp_turn = turn.masked_fill(~opp_or_zero, -1).amax(dim=1)
    keep = valid & (last_opp_turn[:, None] >= 0) & (turn <= last_opp_turn[:, None])
    return (pos + 1).masked_fill(~keep, 0).amax(dim=1)


def pad_fields(rows, fields, device):
    result = {}
    for key, (dtype, shape) in fields.items():
        lengths = np.array([len(row.get(key, ())) for row in rows], dtype=np.int64)
        width = int(lengths.max(initial=0))
        target = np.zeros((len(rows), width, *shape), dtype=dtype)
        if width:
            try:
                # One copy for the whole field: row r's n values go to target[r, :n].
                values = np.concatenate([row[key] for row, n in zip(rows, lengths) if n], dtype=dtype,
                                        casting="unsafe")
                if values.shape[1:] != tuple(shape):
                    raise ValueError("Field rows do not have the field's shape")
                starts = np.repeat(np.cumsum(lengths) - lengths, lengths)
                target[np.repeat(np.arange(len(rows)), lengths), np.arange(len(values)) - starts] = values
            except ValueError:
                # Ragged or broadcastable values: assign row by row as numpy would.
                target[:] = 0
                for i, row in enumerate(rows):
                    values = row.get(key)
                    if values is not None and len(values):
                        target[i, :len(values)] = values
        tensor = torch.from_numpy(target)
        result[key] = tensor.to(device=device, dtype=torch.long if dtype == np.int32 else torch.float32)
    return result


def pack_states(rows, device, privileged=False, config=AutoConfig()):
    batch = pad_fields(rows, state_fields(config, privileged), device)
    batch["dense"] = torch.from_numpy(np.stack([row["dense"] for row in rows])).to(device)
    for field, key in (("tok_ids", "tok_mask"), ("act_info", "act_mask")):
        valid = np.arange(batch[field].shape[1])[None, :] < np.array([len(r.get(field, ())) for r in rows])[:, None]
        batch[key] = torch.from_numpy(valid).to(device)
    return batch


def pack_history(rows, device):
    batch = pad_fields(rows, EVENT_FIELDS, device)
    batch["ev_lengths"] = torch.tensor([len(row["ev_src"]) for row in rows], device=device)
    batch["ev_mask"] = (torch.arange(batch["ev_src"].shape[1], device=device)[None, :]
                        < batch["ev_lengths"][:, None])
    return batch


def mask_own_current_turn_actions(batch, state_turns):
    """Compact current-turn own ordinary actions out of a history batch."""
    masked = dict(batch)
    meta = batch["ev_meta"]
    lengths = batch.get("ev_lengths")
    valid = batch.get("ev_mask")
    if valid is None:
        if lengths is None:
            valid = torch.ones(meta.shape[:2], dtype=torch.bool, device=meta.device)
        else:
            valid = torch.arange(meta.shape[1], device=meta.device)[None, :] < lengths[:, None]
    turns = torch.as_tensor(state_turns, device=meta.device, dtype=meta.dtype)
    if turns.ndim != 1 or turns.shape[0] != meta.shape[0]:
        raise ValueError("state_turns must have one value per history row")
    turns = torch.where(turns < 0, turns, turns.clamp_max(63))
    drop = (valid & (meta[..., 4] == turns[:, None]) & meta[..., 1].eq(1)
            & meta[..., 0].ge(1) & meta[..., 0].le(11))
    keep = valid & ~drop
    new_lengths = keep.sum(dim=1)
    width = int(new_lengths.max().item()) if len(new_lengths) else 0
    if width:
        dest = keep.cumsum(dim=1) - 1
        row_idx, src_idx = keep.nonzero(as_tuple=True)
        dst_idx = dest[row_idx, src_idx]
    for key in EVENT_FIELDS:
        values = batch[key]
        compact = values.new_zeros((values.shape[0], width, *values.shape[2:]))
        if width and len(row_idx):
            compact[row_idx, dst_idx] = values[row_idx, src_idx]
        masked[key] = compact
    masked["ev_lengths"] = new_lengths
    masked["ev_mask"] = (torch.arange(width, device=meta.device)[None, :] < new_lengths[:, None])
    if "ev_cursors" in batch:
        cursors = batch["ev_cursors"].clamp_min(0).clamp_max(meta.shape[1])
        prefix = torch.cat((keep.new_zeros((keep.shape[0], 1)), keep.cumsum(dim=1)), dim=1)
        masked["ev_cursors"] = prefix.gather(1, cursors[:, None]).squeeze(1)
    return masked


def encode_counts(items, vocab):
    return [vocab.get(item["Id"], 0) for item in items], [item["Count"] for item in items]


def feature_vector(values, width):
    return [*values[:width], *([0] * max(0, width - len(values)))]


def dense_features(state):
    return state["Dense128"] if "Dense128" in state else state["Dense108"]


def eot_mask_tag_ids(vocab, config):
    if not config.mask_eot_dead_features:
        return frozenset(), frozenset()
    if config.eot_mask_version == 1:
        tag_id = vocab.get("TAG_406", 0)
        return frozenset(), frozenset((tag_id,)) if tag_id > 0 else frozenset()
    global_tags = GLOBAL_DEAD_COUNTER_TAGS_V3 if config.eot_mask_version == 3 else GLOBAL_DEAD_COUNTER_TAGS
    global_ids = frozenset(vocab[tag] for tag in global_tags if vocab.get(tag, 0) > 0)
    eot_ids = global_ids.union(vocab[tag] for tag in EOT_DEAD_TURN_TAGS if vocab.get(tag, 0) > 0)
    return global_ids, eot_ids


def strip_global_dead_tags_row(row, strip_ids, *, version=1):
    canonicalize_slots = version >= 3
    if not strip_ids:
        return _canonicalize_global_slots(row) if canonicalize_slots else row
    removed = [i for i, (card_id, zone) in enumerate(zip(row["tok_ids"], row["tok_zone"]))
               if zone in (6, 7) and card_id in strip_ids]
    if removed:
        row = _remove_global_dead_tokens(row, removed, compact_slots=not canonicalize_slots)
    return _canonicalize_global_slots(row) if canonicalize_slots else row


def _remove_global_dead_tokens(row, removed, *, compact_slots):
    zones = row["tok_zone"]
    removed_set = set(removed)
    slots = row["tok_slot"]
    keep = [i for i in range(len(slots)) if i not in removed_set]
    stripped = row.copy()
    for key in ("tok_ids", "tok_zone", "tok_slot", "tok_attrs", "tok_comp_ids", "tok_comp_roles"):
        if key in row:
            values = row[key]
            stripped[key] = values[keep] if isinstance(values, np.ndarray) else [values[i] for i in keep]
    if compact_slots:
        removed_slots = {zone: [slots[i] for i in removed if zones[i] == zone] for zone in (6, 7)}
        for j, i in enumerate(keep):
            zone = zones[i]
            if zone in removed_slots:
                stripped["tok_slot"][j] = int(slots[i]) - sum(slots[i] > slot for slot in removed_slots[zone])
    if "act_info" in row:
        # Action pointers are 1-based. Leave invalid out-of-range pointers visible to validation.
        remap = dict.fromkeys((i + 1 for i in removed), -1)
        remap.update((i + 1, j + 1) for j, i in enumerate(keep))
        info = row["act_info"]
        actions = info.copy() if isinstance(info, np.ndarray) else [action.copy() for action in info]
        for action in actions:
            for col in (1, 2):
                action[col] = remap.get(action[col], action[col])
        stripped["act_info"] = actions
    return stripped


def _canonicalize_global_slots(row):
    slots, attrs, zones = row["tok_slot"], row["tok_attrs"], row["tok_zone"]
    if (all(isinstance(values, np.ndarray) for values in (slots, attrs, zones))
            and attrs.ndim == 2 and attrs.shape[1] > 9 and len(slots) == len(attrs) == len(zones)):
        # The loops below, on whole arrays.
        clear_slots = ((zones == 3) | (zones == 6) | (zones == 7)) & (slots != 0)
        clear_hand = (zones == 3) & ((attrs[:, 9] != 0) | np.signbit(attrs[:, 9]))
        if not clear_slots.any() and not clear_hand.any():
            return row
        canonical = row.copy()
        if clear_slots.any():
            canonical["tok_slot"] = slots.copy()
            canonical["tok_slot"][clear_slots] = 0
        if clear_hand.any():
            canonical["tok_attrs"] = attrs.copy()
            canonical["tok_attrs"][clear_hand, 9] = 0
        return canonical
    slot_rows = [i for i, zone in enumerate(row["tok_zone"]) if zone in (3, 6, 7) and slots[i] != 0]
    hand_rows = [i for i, zone in enumerate(row["tok_zone"])
                 if zone == 3 and (attrs[i][9] != 0 or np.signbit(attrs[i][9]))]
    if not slot_rows and not hand_rows:
        return row
    canonical = row.copy()
    if slot_rows:
        canonical["tok_slot"] = slots.copy()
        for i in slot_rows:
            canonical["tok_slot"][i] = 0
    if hand_rows:
        canonical["tok_attrs"] = attrs.copy()
        for i in hand_rows:
            if not isinstance(attrs, np.ndarray):
                canonical["tok_attrs"][i] = attrs[i].copy()
            canonical["tok_attrs"][i][9] = 0
    return canonical


def mask_eot_dead_features_row(row, tag406_id=0, *, version=1, strip_ids=None, global_strip_ids=()):
    """Return an EOT row with copy-on-write edits to its dense and token fields."""
    if strip_ids is None:
        strip_ids = {tag406_id} if tag406_id > 0 else ()
    if version >= 3 and global_strip_ids:
        strip_ids = frozenset(strip_ids).union(global_strip_ids)
    if version >= 2:
        stripped = strip_global_dead_tags_row(row, strip_ids, version=version)
        masked = stripped.copy()
        masked["dense"] = stripped["dense"].copy()
        masked["dense"][76] = masked["dense"][107] = 0
        attrs = stripped["tok_attrs"]
        masked["tok_attrs"] = attrs.copy()
        for i, (zone, token) in enumerate(zip(stripped["tok_zone"], attrs)):
            if zone == 1:
                attr_index = 11
            elif zone == 3:
                attr_index = 2
            elif zone == 6 and token[0] > .5 and token[3] != 1:
                attr_index = 9
            else:
                continue
            if not isinstance(attrs, np.ndarray):
                masked["tok_attrs"][i] = token.copy()
            masked["tok_attrs"][i][attr_index] = 0
        return masked

    masked = row.copy()
    masked["dense"] = row["dense"].copy()
    masked["dense"][76] = 0
    attrs = row["tok_attrs"]
    zones = row["tok_zone"]
    slots = row["tok_slot"]
    removed = {i for i, (card_id, zone) in enumerate(zip(row["tok_ids"], zones))
               if zone == 6 and card_id in strip_ids}
    removed_slots = [slots[i] for i in removed]
    keep = [i for i in range(len(slots)) if i not in removed]
    for key in ("tok_ids", "tok_zone", "tok_slot", "tok_attrs", "tok_comp_ids", "tok_comp_roles"):
        if key in row and (removed or key == "tok_attrs"):
            values = row[key]
            masked[key] = values[keep] if isinstance(values, np.ndarray) else [values[i] for i in keep]
    for j, i in enumerate(keep):
        zone = zones[i]
        if zone == 6 and removed_slots:
            masked["tok_slot"][j] = int(slots[i]) - sum(slots[i] > slot for slot in removed_slots)
        attr_index = 11 if zone == 1 else 9 if zone == 6 and attrs[i][0] > .5 else None
        if attr_index is not None:
            if not isinstance(attrs, np.ndarray):
                masked["tok_attrs"][j] = attrs[i].copy()
            masked["tok_attrs"][j][attr_index] = 0
    return masked


def encode_state(sample, vocab, actions=True, privileged=False, config=AutoConfig()):
    state = sample["State"]
    deck, deck_counts = encode_counts(state["OwnDeck"], vocab)
    played, played_counts = encode_counts(state["OppPlayed"], vocab)
    tokens = state["Tokens"]
    if config.v2_shape and not any(t["CardId"] == HAND for t in tokens):
        # Older trajectories only carry a public count on the opposing hero.
        count = next((round(t["Attrs"][14] * 10) for t in tokens if t["Zone"] == 2), 0)
        tokens = tokens + [dict(CardId=HAND, Zone=0, Slot=i, Attrs=[0]*6 + [1])
                           for i in range(count)]
    elif not config.v2_shape and tokens and tokens[-1]["CardId"] == HAND:
        tokens = [t for t in tokens if t["CardId"] != HAND]
    row = dict(dense=np.asarray(feature_vector(dense_features(state), config.dense_dim), dtype=np.float32),
               deck=deck, deck_counts=deck_counts,
               played=played, played_counts=played_counts, tok_ids=[vocab.get(t["CardId"], 0) for t in tokens],
               tok_zone=[t["Zone"] for t in tokens], tok_slot=[t["Slot"] for t in tokens],
               tok_attrs=[feature_vector(t["Attrs"], config.tok_attr_dim) for t in tokens])
    if config.max_comp:
        row["tok_comp_ids"] = [feature_vector([vocab.get(card, 0) for card in t.get("CompIds", ())],
                                              config.max_comp) for t in tokens]
        row["tok_comp_roles"] = [feature_vector(t.get("CompRoles", ()), config.max_comp) for t in tokens]
    if actions:
        legal = sample.get("Actions", ())
        row["act_info"] = [[a["ActionType"], a["SourceTokenIdx"], a["TargetTokenIdx"],
                            slot_code(a["Position"], a.get("RuleSlot", 0)), a["ChooseOne"]] for a in legal]
        row["act_ids"] = [[vocab.get(a.get(k), 0) for k in ("SourceCardId", "TargetCardId")] for a in legal]
        row["act_flags"] = [[a[k] for k in ACTION_FLAGS] for a in legal]
    if privileged and "OppHandIds" in sample and "OppDeckCounts" in sample:
        row["priv_hand"] = [vocab.get(card, 0) for card in sample["OppHandIds"]]
        row["priv_deck"], row["priv_counts"] = encode_counts(sample["OppDeckCounts"], vocab)
    return row


def encode_events(events, vocab):
    return dict(ev_src=[vocab.get(e.get("SourceCardId"), 0) for e in events],
                ev_tgt=[vocab.get(e.get("TargetCardId"), 0) for e in events],
                ev_meta=[[e["EventType"], e["IsOwn"], e["TargetSide"], min(15, max(0, e["TurnStep"])),
                          min(63, max(0, e["Turn"]))] for e in events],
                ev_delta=[e["Delta6"] for e in events])


def game_directory_files(path):
    combined = path / "games.jsonl"
    return ([combined] if combined.is_file()
            else sorted(path.glob("shard-*.jsonl")) or sorted(path.glob("*.jsonl")))


def read_games(paths):
    for path in map(Path, paths):
        is_dir = path.is_dir()
        files = game_directory_files(path) if is_dir else [path]
        found = False
        for file in files:
            with file.open(encoding="utf-8-sig") as stream:
                for line in stream:
                    if line.strip():
                        game = json.loads(line)
                        if game["Winner"] in (0, 1, 2):
                            found = True
                            yield game
        if not found and is_dir:
            raise ValueError(f"No game records found in {path} (expected games.jsonl or JSONL shards)")


class RolloutTail:
    """Reads rollout shard files while the C# workers still write them (one JSON game per line, flushed after each
    game) and maps every finished game through handle(game) in a background thread, so parsing and encoding overlap
    the sampling. pairs() equals read_games over the merged file, each game with its handled value: shards in
    order, lines in file order, only games with a result. Pass it to run_sharded_workers as tail."""

    def __init__(self, handle=None, interval=0.5):
        # A ParallelEncoder handle receives the raw line and parses it in its own process.
        self.handle, self.interval = handle, interval
        self.thread = self.error = None
        self.paths, self.items = [], []
        self.stopping = threading.Event()

    def start(self, paths):
        self.paths = [Path(path) for path in paths]
        self.offsets = [0] * len(self.paths)
        self.pending = [b""] * len(self.paths)
        self.begun = [False] * len(self.paths)
        self.items = [[] for _ in self.paths]
        self.thread = Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.stopping.wait(self.interval):
                self._poll(final=False)
        except BaseException as error:  # Raised again by finish() on the calling thread.
            self.error = error

    def _poll(self, final):
        for index, path in enumerate(self.paths):
            try:
                with path.open("rb") as stream:
                    stream.seek(self.offsets[index])
                    data = stream.read()
            except FileNotFoundError:
                if final:
                    raise
                continue
            self.offsets[index] += len(data)
            buffer = self.pending[index] + data
            if not self.begun[index]:
                if not final and len(buffer) < len(codecs.BOM_UTF8) and codecs.BOM_UTF8.startswith(buffer):
                    self.pending[index] = buffer
                    continue
                buffer = buffer.removeprefix(codecs.BOM_UTF8)
                self.begun[index] = True
            lines = buffer.split(b"\n")
            # A line is complete once its newline is written; after the workers exit the remainder is the last line.
            self.pending[index] = b"" if final else lines.pop()
            for line in lines:
                if not line.strip():
                    continue
                if isinstance(self.handle, ParallelEncoder):
                    self.items[index].append(self.handle.submit(line))
                    continue
                game = json_loads(line)
                if game["Winner"] in (0, 1, 2):
                    self.items[index].append((game, self.handle(game) if self.handle is not None else None))

    def finished_games(self):
        """Games read so far (while the workers play: those they have finished)."""
        return sum(map(len, self.items))

    def stop(self):
        self.stopping.set()
        if self.thread is not None:
            self.thread.join()

    def finish(self):
        self.stop()
        if self.error is not None:
            raise RuntimeError("Reading the rollout shards failed") from self.error
        self._poll(final=True)

    def pairs(self):
        if isinstance(self.handle, ParallelEncoder):
            done = [item for item in (future.result() for items in self.items for future in items) if item is not None]
            # Encoder processes may add a per-game pack (AUTOSTONE_PREPACK_WORKERS=1) as a third item.
            self.packs = [item[2] if len(item) > 2 else None for item in done]
            return [item[:2] for item in done]
        self.packs = [None] * sum(len(items) for items in self.items)
        return [item for items in self.items for item in items]


_ENCODER = {}


def _encoder_init(vocab, args, privileged, config):
    _ENCODER.update(vocab=vocab, args=args, privileged=privileged, config=config)


class PackedRowInfo(NamedTuple):
    """All the learner still needs outside the prepacked tensors."""
    outcome: float
    kind: int
    step_index: int
    policy: bool


def _compact_ppo_result(game, encoded):
    # Delta6, reply and hand labels are already in the pack. Only keep raw
    # fields needed for GAE, teacher mulligans, rule statistics and bookkeeping.
    rows = [PackedRowInfo(r[3], r[9], r[10], ppo_policy_row(game, r)) for r in encoded[1]]
    slim = _slim_game(game)
    for key in ("EventsSeat1", "EventsSeat2", "Replay"):
        slim.pop(key, None)
    for step in slim["Steps"]:
        mulligan = is_mulligan_step(step)
        for key in ("Actions", "SoftProbs", "OppHandIds", "OppDeckCounts"):
            step.pop(key, None)
        if mulligan:
            step["_mulligan"] = True
    # _slim_game copies step and EOT dictionaries but leaves opening samples intact.
    slim["Turn0Samples"] = [{k: v for k, v in s.items() if k != "State"}
                            for s in (game.get("Turn0Samples") or ())]
    return slim, (None, rows)


def _encoder_run(line):
    """Parse and encode one game record line; the game comes back without its encoded states."""
    game = json_loads(line)
    if game["Winner"] not in (0, 1, 2):
        return None
    encoded = encode_trajectory(game, _ENCODER["vocab"], _ENCODER["args"], None, _ENCODER["privileged"],
                                _ENCODER["config"])
    if os.environ.get("AUTOSTONE_PREPACK_WORKERS") == "1":
        # PackedRound input for this game, made here so the learner only merges (see pack_round_numpy).
        entry = slice_encoded(encoded, range(len(encoded[1])), True)
        pack = pack_round_numpy([entry], _ENCODER["privileged"], _ENCODER["config"])
        args = _ENCODER["args"]
        if (getattr(args, "ppo_lite", False) and args.mode == "ppo" and args.batch_mode == "decisions"
                and _ENCODER["config"].history_mode == "none"
                and os.environ.get("AUTOSTONE_PREPACK") in ("cpu", "gpu")
                and os.environ.get("AUTOSTONE_PREPACK_CHECK") != "1"):
            return (*_compact_ppo_result(game, encoded), pack)
        return _slim_game(game), encoded, pack
    return _slim_game(game), encoded


def _picklable_args(args):
    simple = (str, int, float, bool, type(None), Path)
    keep = {key: value for key, value in vars(args).items() if isinstance(value, simple)
            or (isinstance(value, (list, tuple)) and all(isinstance(v, simple) for v in value))}
    return SimpleNamespace(**keep)


class ParallelEncoder:
    """encode_trajectory in a pool of processes, fed with raw rollout lines while the workers still play.

    Normally returns (_slim_game(game), encode_trajectory(game, ...)). With --ppo-lite and worker prepack,
    PackedRowInfo replaces the duplicate features in the IPC result. In either case the
    returned games carry no encoded states (re-encoding them for a reference model is refused, see
    reference_trajectory_inputs). The pool is rebuilt only when the vocabulary or configuration changes."""

    def __init__(self, procs):
        self.procs, self.pool, self.key = procs, None, None

    def configure(self, vocab, args, privileged, config):
        from concurrent.futures import ProcessPoolExecutor
        import multiprocessing
        self.local = (vocab, args, privileged, config)
        key = (len(vocab), privileged, repr(config), json.dumps(sorted(vocab.items())) if len(vocab) < 50 else None)
        if key != self.key:
            self.close()
            # Spawned, not forked: the learner process already holds CUDA state.
            self.pool = ProcessPoolExecutor(self.procs, mp_context=multiprocessing.get_context("spawn"),
                                            initializer=_encoder_init,
                                            initargs=(vocab, _picklable_args(args), privileged, config))
            self.key = key
        return self

    def submit(self, line):
        return self.pool.submit(_encoder_run, bytes(line))

    def __call__(self, game):
        vocab, args, privileged, config = self.local
        return encode_trajectory(game, vocab, args, None, privileged, config)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown(cancel_futures=True)
            self.pool = None


class OfflineGame(NamedTuple):
    path: Path
    offset: int
    seed: int
    prior_key: Path | None


def offline_rollout_shards(directory):
    return sorted(path for pattern in ("rollout-*.jsonl", "sibling-*.jsonl")
                  for path in directory.glob(pattern) if path.is_file())


def parse_offline_pair(value):
    directory, sep, checkpoint_path = value.partition("=")
    if not sep or not directory or not checkpoint_path:
        raise argparse.ArgumentTypeError("expected DIR=PRIOR_CKPT")
    directory, checkpoint_path = Path(directory), Path(checkpoint_path)
    if not directory.is_dir() or not offline_rollout_shards(directory):
        raise argparse.ArgumentTypeError(f"no rollout-*.jsonl or sibling-*.jsonl files in {directory}")
    if not checkpoint_path.is_file():
        raise argparse.ArgumentTypeError(f"checkpoint file does not exist: {checkpoint_path}")
    return directory, checkpoint_path


def index_offline_games(pairs):
    shards = {}
    for directory, prior_path in pairs:
        prior_key = prior_path.resolve() if prior_path is not None else None
        for path in offline_rollout_shards(directory):
            path = path.resolve()
            if shards.setdefault(path, prior_key) != prior_key:
                raise ValueError(f"Conflicting collector checkpoints for {path}")
    if not shards:
        raise ValueError("No rollout-*.jsonl or sibling-*.jsonl files found in offline directories")

    train, val = [], []
    for path, prior_key in shards.items():
        with path.open("rb") as stream:
            while True:
                offset = stream.tell()
                raw = stream.readline()
                if not raw:
                    break
                line = raw.decode("utf-8-sig" if offset == 0 else "utf-8")
                if not line.strip():
                    continue
                game = json.loads(line)
                if game["Winner"] in (0, 1, 2):
                    seed = game["Seed"]
                    (train if seed % 10 else val).append(OfflineGame(path, offset, seed, prior_key))
                del game
    return train, val


def load_indexed_games(entries):
    from zst_games import is_compressed, read_frame
    games = []
    for path, offset, _, _ in entries:
        with path.open("rb") as stream:
            if is_compressed(path):
                line = read_frame(stream, offset).decode("utf-8-sig")
            else:
                stream.seek(offset)
                line = stream.readline().decode("utf-8-sig" if offset == 0 else "utf-8")
            games.append(json.loads(line))
    return games


SHARD_INDEX_VERSION = 1


def scan_rollout_shard(path):
    """Per-game summary of a rollout shard, cached next to it as <shard>.index.json.

    Each row is (offset, seed, seat, group, primary, opponent, winner, has_eot). The cache is rebuilt when the
    shard's size or modification time changes, so a shard still being written is never read stale.
    """
    path = Path(path).resolve()
    from zst_games import build_game_rows, is_compressed, read_index
    if is_compressed(path):  # index written by zst_games.compress_shard
        return read_index(path, build_game_rows)
    stat = path.stat()
    cache = path.with_name(path.name + ".index.json")
    key = dict(version=SHARD_INDEX_VERSION, size=stat.st_size, mtime_ns=stat.st_mtime_ns)
    try:
        stored = json.loads(cache.read_text(encoding="utf-8"))
        if all(stored.get(k) == v for k, v in key.items()):
            return [tuple(row) for row in stored["games"]]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    rows = []
    with path.open("rb") as stream:
        while raw := stream.readline():
            offset = stream.tell() - len(raw)
            line = raw.decode("utf-8-sig" if offset == 0 else "utf-8")
            if not line.strip():
                continue
            game = json.loads(line)
            if not isinstance(game, dict):
                continue
            rows.append((offset, game.get("Seed"), game.get("Seat"), game.get("GroupId", 0), game.get("Primary"),
                         game.get("Opponent"), game.get("Winner"), bool(game.get("EotSamples"))))
            del game
    if path.stat().st_mtime_ns == stat.st_mtime_ns:
        try:
            temporary = cache.with_name(cache.name + ".tmp")
            temporary.write_text(json.dumps(dict(key, games=rows)), encoding="utf-8")
            temporary.replace(cache)
        except OSError:
            pass
    return rows


def value_game_shards(paths):
    from zst_games import gz_to_zst, zst_copy_ready
    shards = {}
    for path in paths:
        if path.is_dir():
            # Compressed shards (rollout-*.zst, see zst_games) hold games too; *.outcomes.zst are their labels.
            # Gzipped PPO shards (rollout-*.jsonl.gz, kept by prune_online_outputs) get a seekable zst copy.
            zst = sorted(path.glob("rollout-*.zst"))
            gz = [file for file in sorted(path.glob("rollout-*.jsonl.gz"))
                  if ".outcomes." not in file.name and file.with_suffix("").with_suffix(".zst") not in zst]
            files = (file for file in sorted(path.glob("*.jsonl")) + zst + gz
                     if file.is_file() and (file.suffix in (".jsonl", ".gz") or file.stem.count(".") == 0))
        elif path.is_file() and (path.suffix.lower() in (".jsonl", ".zst") or path.name.endswith(".jsonl.gz")):
            files = (path,)
        else:
            raise ValueError(f"Expected a directory, JSONL, jsonl.gz or zst file: {path}")
        files = list(files)
        if convert := [file for file in files if file.suffix == ".gz" and not zst_copy_ready(file)]:
            print(json.dumps(dict(gz_to_zst=len(convert), directory=str(convert[0].parent),
                                  gz_bytes=sum(file.stat().st_size for file in convert))), flush=True)
        for file in files:
            shards[(gz_to_zst(file) if file.suffix == ".gz" else file).resolve()] = None
    return shards


def index_value_games(paths, val_mod, *, val_paths=None):
    train_shards = value_game_shards(paths)
    val_shards = train_shards if val_paths is None else value_game_shards(val_paths)
    train, val = [], []
    for path in dict.fromkeys((*train_shards, *val_shards)):
        for offset, seed, _, _, _, _, winner, has_eot in scan_rollout_shard(path):
            if winner in (0, 1, 2) and has_eot:
                if seed % val_mod:
                    if path in train_shards:
                        train.append(OfflineGame(path, offset, seed, None))
                elif path in val_shards:
                    val.append(OfflineGame(path, offset, seed, None))
    if not train:
        raise ValueError(f"No usable value-ft training games with Seed % {val_mod} != 0")
    if not val:
        raise ValueError(f"No usable value-ft validation games with Seed % {val_mod} == 0")
    return train, val


def sample_offline_games(entries, limit, seed):
    by_directory = defaultdict(list)
    for entry in entries:
        by_directory[entry.path.parent].append(entry)
    rng = random.Random(seed)
    pools = deque(by_directory.values())
    for pool in pools:
        rng.shuffle(pool)
    sample = []
    while pools and len(sample) < limit:
        pool = pools.popleft()
        sample.append(pool.pop())
        if pool:
            pools.append(pool)
    return sample


def outcome(game, seat):
    return 0.5 if game["Winner"] == 0 else float(game["Winner"] == seat)


CALIBRATION_TEMPERATURES = tuple(round(0.5 + 0.05 * i, 2) for i in range(71))  # 0.5 .. 4.0


def value_calibration_sums(games, temperatures=CALIBRATION_TEMPERATURES):
    """[n, sum p, sum y, BCE sum at each temperature] of the recorded values (OldValueProb, acting seat's view)
    against the final outcome. The values come from the sampling model, before this round's update, so the round's
    games are held-out data for it."""
    p = np.array([step["OldValueProb"] for game in games for step in game["Steps"]
                  if step.get("OldValueProb") is not None], dtype=np.float64)
    y = np.array([outcome(game, step["Seat"]) for game in games for step in game["Steps"]
                  if step.get("OldValueProb") is not None], dtype=np.float64)
    sums = np.zeros(3 + len(temperatures))
    if not len(p):
        return sums
    p = p.clip(1e-6, 1 - 1e-6)
    logit = np.log(p) - np.log1p(-p)
    sums[:3] = len(p), p.sum(), y.sum()
    for i, t in enumerate(temperatures):
        z = logit / t
        # BCE with logits: log(1 + e^z) - y z, written stably.
        sums[3 + i] = float((np.logaddexp(0, z) - y * z).sum())
    return sums


def value_calibration_metrics(sums, temperatures=CALIBRATION_TEMPERATURES):
    """Best temperature on the grid and the BCE before and after it, from (possibly rank-summed) sums."""
    n = sums[0]
    if n <= 0:
        return {}
    bce = np.asarray(sums[3:]) / n
    best = int(np.argmin(bce))
    one = temperatures.index(1.0)
    return dict(sampling_value_T=temperatures[best], sampling_value_bce=round(float(bce[one]), 5),
                sampling_value_bce_T=round(float(bce[best]), 5), sampling_value_mean_p=round(float(sums[1] / n), 4),
                sampling_value_mean_y=round(float(sums[2] / n), 4), sampling_value_rows=int(n))


def matchup_keys(game, seat, sample):
    decks = (game["Primary"], game["Opponent"])
    if game["Seat"] != seat:
        decks = decks[::-1]
    dense = dense_features(sample["State"])
    classes = (int(np.argmax(dense[42:53])), int(np.argmax(dense[53:64])))
    return classes, decks[0], decks


def compute_hierarchical_matchup_offsets(games):
    """Fit a class/deck/matchup prior with one observation per game and seat."""
    tables = [defaultdict(lambda: np.zeros(2)) for _ in range(3)]
    wins = count = 0
    for game in games:
        for sample in game["Turn0Samples"]:
            seat = sample["Seat"]
            target = outcome(game, seat)
            for table, key in zip(tables, matchup_keys(game, seat, sample)):
                table[key] += (target, 1)
            wins += target
            count += 1
    mean = (wins + 0.5) / (count + 1)

    def offset(game, seat, sample):
        cls, deck, pair = matchup_keys(game, seat, sample)
        cw, cn = tables[0].get(cls, (0, 0))
        dw, dn = tables[1].get(deck, (0, 0))
        pw, pn = tables[2].get(pair, (0, 0))
        prior = 0.5 * ((cw + 10 * mean) / (cn + 10) + (dw + 10 * mean) / (dn + 10))
        probability = float(np.clip((pw + 12 * prior) / (pn + 12), 0.03, 0.97))
        return math.log(probability / (1 - probability))

    return offset


def set_dense_stats(model, games):
    width = model.config.dense_dim
    total = np.zeros(width, dtype=np.float64)
    squares = np.zeros_like(total)
    count = 0
    for game in games:
        for key in ("Steps", "EotSamples", "Turn0Samples"):
            values = np.asarray([feature_vector(dense_features(s["State"]), width)
                                 for s in game.get(key, ())], dtype=np.float64)
            if len(values):
                if key == "EotSamples" and model.config.mask_eot_dead_features:
                    values[:, 76] = 0
                    if model.config.eot_mask_version in (2, 3):
                        values[:, 107] = 0
                total += values.sum(0)
                squares += np.square(values).sum(0)
                count += len(values)
    mean = total / count
    std = np.sqrt(np.maximum(0, squares / count - mean**2))
    model.dense_mean.copy_(torch.from_numpy(mean))
    model.dense_std.copy_(torch.from_numpy(np.where(std < 0.05, 1, std)))


MULLIGAN_ACTION = 11  # learnable mulligan: one keep (ChooseOne 0) / replace (1) step per offered card


def is_mulligan_step(step):
    if step.get("_mulligan"):
        return True
    actions = step.get("Actions")
    return bool(actions) and actions[0]["ActionType"] == MULLIGAN_ACTION


def final_hp(game):
    """Each seat's hit points at the end: the last decision's view, with the loser at 0 (a draw keeps both)."""
    last = game["Steps"][-1] if game.get("Steps") else None
    hp = {1: 30, 2: 30}
    if last is not None:
        seat = last["Seat"]
        hp[seat], hp[3 - seat] = last.get("OwnHp", 30), last.get("OppHp", 30)
    if game.get("Winner") in (1, 2):
        hp[3 - game["Winner"]] = 0
    return {seat: max(0, value) for seat, value in hp.items()}


def event_effect(event, labels, columns=DELTA_EFFECTS):
    """An event's label values: Delta6, or `columns` of Effects (None for events outside actions)."""
    if labels == 6:
        return np.asarray(event["Delta6"], dtype=np.float32)
    values = event.get("Effects")
    if values is None:
        if 1 <= event["EventType"] <= 11:
            raise ValueError("These games were recorded without Effects: rebuild the worker or use effect labels 6")
        return None
    return np.asarray([values[i] for i in columns], dtype=np.float32)


def reply_turn_deltas(seat_events, labels=6):
    """Per turn, the summed changes of the opponent's events in one seat's event list (that seat's view). With the
    Effects labels the first value is not a change but the opponent's mana left: the turn's last one."""
    totals = {}
    for event in seat_events:
        if not event["IsOwn"]:
            turn = event["Turn"]
            value = event_effect(event, labels, REPLY_EFFECTS)
            if value is None:
                continue
            total = totals.get(turn, 0) + value
            if labels != 6:
                total[0] = value[0]
            totals[turn] = total
    if labels != 6:
        # Each event is within the cap already; several in one turn are not.
        totals = {turn: total.clip(-EFFECT_CAP, EFFECT_CAP) for turn, total in totals.items()}
    return totals


def encode_trajectory(game, vocab, args, offsets=None, privileged=False, config=AutoConfig()):
    if game.get("CompactEvents") and (config.history_mode != "none" or getattr(args, "mode", None) != "ppo"):
        raise ValueError("CompactEvents trajectories require no-history PPO. Use a full rollout for history features.")
    seat_events = [game[f"EventsSeat{seat}"] for seat in (1, 2)]
    # PPO still derives action outcomes and next-turn supervision from raw events.
    # Only the Transformer event inputs are unnecessary. ExIt probes use history
    # tensors even for a history-free model, so keep their old contract.
    histories = None
    if config.history_mode != "none" or getattr(args, "mode", None) != "ppo":
        histories = [encode_events(events, vocab) for events in seat_events]
        for history in histories:
            for key, (dtype, _) in EVENT_FIELDS.items():
                history[key] = np.asarray(history[key], dtype=dtype)

    rows = []
    fields = state_fields(config, privileged)
    global_strip_ids, eot_strip_ids = eot_mask_tag_ids(vocab, config)
    in_turn = args.in_turn_vf_weight / math.sqrt(max(1, len(game["Steps"])))
    end_hp = final_hp(game) if getattr(args, "hp_target", "current") == "final" else None
    # Historical games without Effects contribute no auxiliary labels: their steps teach policy and value, not the effect heads.
    no_effects = bool(game.get("NoEffects")) and config.effect_labels != 6
    replies = [{} if no_effects else reply_turn_deltas(events, config.effect_labels) for events in seat_events]
    eot_weight = getattr(args, "eot_vf_weight", 1.0)
    for kind, key, weight in ((0, "Steps", in_turn), (1, "EotSamples", eot_weight),
                              (2, "Turn0Samples", args.turn0_weight)):
        for step_index, sample in enumerate(game.get(key, ()) or ()):
            seat = sample["Seat"]
            cursor = sample.get("EventCursor", 0)
            if not 0 <= cursor <= len(seat_events[seat - 1]):
                raise ValueError(f"Invalid EventCursor in seed {game['Seed']}, seat {seat}")
            state = encode_state(sample, vocab, actions=kind == 0, privileged=privileged, config=config)
            if kind == 1 and config.mask_eot_dead_features:
                state = mask_eot_dead_features_row(state, version=config.eot_mask_version, strip_ids=eot_strip_ids)
            elif kind != 1 and (global_strip_ids or config.eot_mask_version == 3):
                state = strip_global_dead_tags_row(state, global_strip_ids, version=config.eot_mask_version)
            # After token compaction: supervision follows explicit slots, never positional guesses.
            if config.hand_prediction and kind == 0 and sample.get("OppHandIds"):
                labels = sample["OppHandIds"]
                tokens = [(i,int(state["tok_slot"][i])) for i,cid in enumerate(state["tok_ids"])
                          if cid == vocab[HAND]]
                if sorted(slot for _,slot in tokens) == list(range(len(labels))):
                    state["_hand_targets"] = [(i,vocab.get(labels[slot],0)) for i,slot in tokens
                                              if not state["tok_attrs"][i][13] and vocab.get(labels[slot],0)]
            for field, (dtype, _) in fields.items():
                if field in state:
                    state[field] = np.asarray(state[field], dtype=dtype)
            chosen, soft, delta6 = None, None, None
            search = (None, None, None)
            if kind == 0:
                q, visits, root = (sample.get(key) for key in ("SearchQ", "SearchVisits", "RootValueLogit"))
                n_actions = len(sample["Actions"])
                if q is not None and (len(q) != n_actions or not all(map(math.isfinite, q))):
                    raise ValueError(f"Invalid SearchQ in seed {game['Seed']}, seat {seat}")
                if visits is not None and (len(visits) != n_actions or
                                           any(type(n) is not int or n < 0 for n in visits)):
                    raise ValueError(f"Invalid SearchVisits in seed {game['Seed']}, seat {seat}")
                if root is not None and not math.isfinite(root):
                    raise ValueError(f"Invalid RootValueLogit in seed {game['Seed']}, seat {seat}")
                if q is not None and visits is not None and sum(visits) > 0 and root is None:
                    raise ValueError(f"Missing RootValueLogit in seed {game['Seed']}, seat {seat}")
                search = (q, visits, root)
            mulligan = kind == 0 and is_mulligan_step(sample)
            if kind == 1 and not no_effects and game.get("Turns", 0) >= sample.get("Turn", 1 << 30):
                # An end-of-turn sample is taken after the pass, so its Turn is already the opponent's turn: label it
                # with what that turn did (summed Delta6 of the opponent's events, read from our side).
                state["_reply6"] = replies[seat - 1].get(sample["Turn"], np.zeros(config.effect_labels, dtype=np.float32))
            if kind == 0 and len(state["act_info"]):
                chosen = sample["ChosenIdx"]
                events = seat_events[seat - 1]
                # A mulligan step has no event of its own: the event at its cursor belongs to the first turn.
                if cursor < len(events) and not mulligan and not no_effects:
                    event = events[cursor]
                    if 1 <= event["EventType"] <= 11 and event["IsOwn"] and event["Turn"] == sample["Turn"]:
                        delta6 = (event_effect(event, config.effect_labels)
                                  if histories is None or config.effect_labels != 6
                                  else histories[seat - 1]["ev_delta"][cursor])
                probs = sample.get("SoftProbs")
                if len(state["act_info"]) >= 2 and probs is not None:
                    if (len(probs) != len(state["act_info"]) or min(probs) < 0
                            or not math.isclose(sum(probs), 1, abs_tol=1e-5)):
                        raise ValueError("Invalid SoftProbs in expert record")
                    probs = np.asarray(probs, dtype=np.float32)
                    if probs.argmax() == chosen:
                        soft = probs
            outcome_labels = game.get("_outcomes", game.get("Outcomes"))
            if kind == 0 and chosen is not None and outcome_labels is not None and not mulligan:
                rules = rule_targets(outcome_labels[step_index], state, args)
                if isinstance(rules, dict):
                    rules["chosen"] = chosen
                state["_rules"] = rules
            hp = ((end_hp[seat] - end_hp[3 - seat]) if end_hp else (sample.get("OwnHp", 30) - sample.get("OppHp", 30))) / 30
            turns = math.log1p(max(0, game["Turns"] - sample["State"]["Turn"])) / 3
            offset = offsets(game, seat, sample) if offsets else 0
            rows.append((state, seat, cursor, outcome(game, seat), hp, turns, weight,
                         max(0, sample["State"].get("Turn", 0)),
                         offset, kind, step_index, chosen, soft, delta6, search))
    return histories, rows


RULE_MAX_CHANGE = 200
RULE_OUTCOME_VERSION = 2  # frozen / silenced mark a change since version 2
RULE_ZONES = {(0, 0): 1, (0, 1): 2, (2, 0): 3, (1, 0): 4, (1, 1): 5}  # (kind, side) -> token zone


def rule_targets(outcome, state, args):
    """Entity and count labels of one decision, or a skip reason. Rows whose token zone disagrees are dropped."""
    if outcome is None:
        return "missing"
    if outcome["EndTurn"] and not getattr(args, "rules_end_turn", True):
        return "end_turn"
    zones = state["tok_zone"]
    entities, dropped, invalid = [], 0, 0
    for row in outcome["Entities"]:
        pointer, kind, side = row[0], row[1], row[2]
        if not 1 <= pointer <= len(zones) or zones[pointer - 1] != RULE_ZONES.get((kind, side)):
            dropped += 1
            continue
        died, deathrattle, shield, frozen, silenced, attack, health, cost, present = row[3:12]
        binary = (died, deathrattle, shield, frozen, silenced, present if kind < 2 else -1)
        stats = present == 1
        if max(abs(attack), abs(health), abs(cost)) > RULE_MAX_CHANGE:
            # The engine reports sentinel values (e.g. int.MaxValue) for a few transformed entities.
            invalid += 1
            stats = False
        regress = (attack if stats and kind < 2 else None, health if stats and kind < 2 else None,
                   cost if stats and kind == 2 else None)
        entities.append((pointer, kind, binary, regress))
    quiet = not any(outcome["Counts"]) and all(
        row[3] != 1 and row[4] != 1 and row[5] != 0 and row[6] != 1 and row[7] != 1 and row[11] != 0
        and not any(row[8:11]) for row in outcome["Entities"])
    return dict(entities=entities, counts=outcome["Counts"], dropped=dropped, invalid_changes=invalid,
                end_turn=outcome["EndTurn"], quiet=quiet)


def signed_log(x):
    return torch.sign(x) * torch.log1p(x.abs())


def trajectory_batch(games, vocab, device, args, offsets=None, privileged=False, config=AutoConfig()):
    encoded = (encode_trajectory(game, vocab, args, offsets, privileged, config) for game in games)
    return pack_trajectories(encoded, device, privileged, config)


def encode_games(games, vocab, args, privileged=False, config=AutoConfig()):
    """encode_trajectory for each game, kept for repeated packing: pack_trajectories(encoded[i] for i in batch)
    equals trajectory_batch(games[i] for i in batch). Encoding does not depend on the parameters, so PPO encodes
    once per update instead of once per epoch (the per-game Python encoding is about half of an update)."""
    return [encode_trajectory(game, vocab, args, None, privileged, config) for game in games]


def eot_history_batch(inputs, targets, rows):
    """Build one causal history prefix per EOT state row."""
    state, history, history_rows, cursors = inputs
    rows = torch.as_tensor(rows, dtype=torch.long, device=history["ev_src"].device)
    state_batch = {key: value.index_select(0, rows) if torch.is_tensor(value) and value.ndim else value
                   for key, value in state.items()}
    source_rows = history_rows.index_select(0, rows)
    source_cursors = cursors.index_select(0, rows).clamp_min(0).clamp_max(history["ev_src"].shape[1])
    width = int(source_cursors.max().item()) if len(source_cursors) else 0
    if width:
        indices = torch.arange(width, device=history["ev_src"].device)[None, :]
        indices = torch.minimum(indices, source_cursors[:, None].clamp_min(1) - 1)
        prefix = {key: history[key][source_rows[:, None], indices] for key in EVENT_FIELDS}
    else:
        prefix = {key: history[key].new_empty((len(rows), 0, *history[key].shape[2:]))
                  for key in EVENT_FIELDS}
    prefix["ev_lengths"] = source_cursors
    prefix["ev_mask"] = (torch.arange(width, device=source_cursors.device)[None, :] < source_cursors[:, None])
    return state_batch, prefix


def build_enemy_damage_counterfactuals(eot_state, eot_history, state_turns, *, max_events,
                                       include_hero_attack, dmg_values=(1, 2), feature_layout=1):
    """Create paired EOT views with a small, armor-first enemy damage perturbation.

    Layout 1 keeps enemy life in dense 3/5/35/37 (and own lethal overflow in 30) as well as on the enemy hero token;
    layout 2 keeps it on the token only."""
    dense = eot_state["dense"]
    tok_attrs = eot_state.get("tok_attrs")
    tok_zone = eot_state.get("tok_zone")
    if feature_layout == 1:
        enemy_life = torch.round(dense[:, 3].float() * 10).to(torch.long)
    else:
        if tok_attrs is None or tok_zone is None:
            raise ValueError("Layout 2 counterfactuals need the enemy hero token")
        hero = tok_attrs[torch.arange(len(dense), device=dense.device), tok_zone.eq(2).to(torch.long).argmax(dim=1)]
        enemy_life = torch.round(hero[:, 0].float() * 10).to(torch.long) + torch.round(hero[:, 1].float() * 10).to(torch.long)
    eligible = torch.nonzero(enemy_life.ge(4), as_tuple=False).flatten()
    if not len(eligible):
        empty_state = {key: value[:0] if torch.is_tensor(value) and value.ndim else value
                       for key, value in eot_state.items()}
        empty_history = {key: value[:0] if torch.is_tensor(value) and value.ndim else value
                         for key, value in eot_history.items()}
        return empty_state, empty_history, eligible, dense.new_empty((0,), dtype=torch.long)

    values = tuple(int(value) for value in dmg_values)
    if values == (1, 2):
        choices = (torch.rand(len(eligible), device=dense.device) >= 0.70).to(torch.long)
    else:
        choices = torch.randint(len(values), (len(eligible),), device=dense.device)
    damages = torch.as_tensor(values, device=dense.device, dtype=torch.long).index_select(0, choices)
    cf_state = {key: value.clone() if torch.is_tensor(value) else value for key, value in eot_state.items()}
    cf_dense = cf_state["dense"]
    selected_dense = cf_dense.index_select(0, eligible)
    if feature_layout == 1:
        armor = torch.round(selected_dense[:, 35].float() * 10).to(torch.long).clamp_min(0)
    else:
        armor = torch.round(hero.index_select(0, eligible)[:, 1].float() * 10).to(torch.long).clamp_min(0)
    armor_hit = torch.minimum(armor, damages)
    hp_hit = damages - armor_hit
    if feature_layout == 1:
        new_life = enemy_life.index_select(0, eligible) - damages
        own_ready = torch.round(selected_dense[:, 31].float() * 5).to(torch.long)
        selected_dense[:, 3] -= damages.to(selected_dense.dtype) / 10
        selected_dense[:, 35] -= armor_hit.to(selected_dense.dtype) / 10
        selected_dense[:, 37] -= hp_hit.to(selected_dense.dtype) / 10
        selected_dense[:, 5] = torch.clamp(12 - new_life, min=0).to(selected_dense.dtype) / 10
        selected_dense[:, 30] = torch.clamp(own_ready - new_life + 1, min=0).to(selected_dense.dtype) / 5
        cf_dense[eligible] = selected_dense

    tok_attrs = cf_state.get("tok_attrs")
    tok_zone = cf_state.get("tok_zone")
    if tok_attrs is not None and tok_zone is not None:
        enemy_mask = tok_zone.index_select(0, eligible).eq(2)
        enemy_index = enemy_mask.to(torch.long).argmax(dim=1)
        attrs = tok_attrs[eligible, enemy_index]
        attrs[:, 1] -= armor_hit.to(attrs.dtype) / 10
        attrs[:, 0] -= hp_hit.to(attrs.dtype) / 10
        tok_attrs[eligible, enemy_index] = attrs

    history = {key: value.index_select(0, eligible).clone() for key, value in eot_history.items()
               if torch.is_tensor(value)}
    if include_hero_attack:
        old_width = history["ev_src"].shape[1]
        target_width = min(max_events, old_width + 1)
        for key in EVENT_FIELDS:
            values_tensor = history[key]
            history[key] = values_tensor.new_zeros((len(eligible), target_width, *values_tensor.shape[2:]))
        old = {key: eot_history[key].index_select(0, eligible) for key in EVENT_FIELDS}
        old_lengths = eot_history["ev_lengths"].index_select(0, eligible).clamp_min(0).clamp_max(old_width)
        if old_width:
            last_is_end = old_lengths.gt(0) & old["ev_meta"][:, :, 0].gather(
                1, (old_lengths.clamp_min(1) - 1)[:, None]).squeeze(1).eq(6)
        else:
            last_is_end = torch.zeros_like(old_lengths, dtype=torch.bool)
        insert_at = torch.where(last_is_end, old_lengths - 1, old_lengths)
        source_start = (old_lengths - (target_width - 1)).clamp_min(0)
        kept_length = (old_lengths - source_start).clamp_max(target_width - 1)
        insert = (insert_at - source_start).clamp_min(0).minimum(kept_length)
        if old_width:
            positions = torch.arange(target_width, device=dense.device)[None, :]
            source = (source_start[:, None] + positions - positions.gt(insert[:, None]).to(torch.long))
            source = source.clamp_max(old_width - 1)
            valid = positions.le(kept_length[:, None]) & positions.ne(insert[:, None])
            for key in EVENT_FIELDS:
                values_tensor = old[key]
                gather_index = source.view(len(eligible), target_width, *([1] * (values_tensor.ndim - 2)))
                history[key] = values_tensor.gather(1, gather_index.expand(-1, -1, *values_tensor.shape[2:]))
                history[key].masked_fill_(~valid.view(len(eligible), target_width, *([1] * (values_tensor.ndim - 2))), 0)
        row_indices = torch.arange(len(eligible), device=dense.device)
        zones = cf_state["tok_zone"][eligible]
        ids = cf_state["tok_ids"][eligible]
        own_ids = ids.gather(1, zones.eq(1).to(torch.long).argmax(dim=1)[:, None]).squeeze(1)
        enemy_ids = ids.gather(1, zones.eq(2).to(torch.long).argmax(dim=1)[:, None]).squeeze(1)
        turns = (torch.as_tensor(state_turns, device=dense.device, dtype=torch.long)[eligible] - 1).clamp(0, 63)
        history["ev_src"][row_indices, insert] = own_ids
        history["ev_tgt"][row_indices, insert] = enemy_ids
        history["ev_meta"][row_indices, insert] = torch.stack((
            turns.new_full(turns.shape, 3), turns.new_full(turns.shape, 1),
            turns.new_full(turns.shape, 2), turns.new_zeros(turns.shape), turns), dim=1)
        history["ev_delta"][row_indices, insert, 2] = -damages.to(history["ev_delta"].dtype) / 10
        history["ev_lengths"] = kept_length + 1
        history["ev_mask"] = (torch.arange(target_width, device=dense.device)[None, :]
                              < history["ev_lengths"][:, None])
    else:
        history["ev_lengths"] = eot_history["ev_lengths"].index_select(0, eligible)
        history["ev_mask"] = eot_history["ev_mask"].index_select(0, eligible)
    cf_state = {key: value.index_select(0, eligible) if torch.is_tensor(value) and value.ndim else value
                for key, value in cf_state.items()}
    return cf_state, history, eligible, damages


def eot_mask_settings(config):
    return config.mask_eot_dead_features, config.eot_mask_version


def reference_trajectory_inputs(reference, config, inputs, games, vocab, args, *, privileged=False):
    if (eot_mask_settings(reference.config) == eot_mask_settings(config)
            and (inputs[1] is not None or reference.config.history_mode == "none")):
        return inputs
    if games and games[0]["Steps"] and "State" not in games[0]["Steps"][0]:
        raise RuntimeError("A reference model needs re-encoded states; run with --encode-procs 0")
    return trajectory_batch(games, vocab, args.device, args, privileged=privileged, config=reference.config)[0]


def pack_trajectories(games, device, privileged=False, config=AutoConfig()):
    rows, histories, history_rows, cursors = [], [], [], []
    targets, hp, turns, state_turns, weights, offsets_by_row, kinds = [], [], [], [], [], [], []
    step_rows, eot_rows, policy_rows, chosen, soft_targets, private_rows = [], [], [], [], [], []
    turn0_rows = []
    searches = []
    delta_rows, delta_chosen, delta_targets = [], [], []
    row_offsets = [0]
    for game_index, (game_histories, game_rows) in enumerate(games):
        if game_index == 0 and game_histories is None and config.history_mode == "none":
            histories = None
        if (histories is None) != (game_histories is None):
            raise ValueError("Mixed or missing event histories for trajectory batch")
        if histories is not None:
            history_base = len(histories)
            histories.extend(game_histories)
        for (state, seat, cursor, target, hp_target, turn_target, weight, state_turn, offset, kind,
             step_index, action, soft, delta6, search) in game_rows:
            index = len(rows)
            rows.append(state)
            if histories is not None:
                cursors.append(cursor)
                history_rows.append(history_base + seat - 1)
            targets.append(target)
            hp.append(hp_target)
            turns.append(turn_target)
            state_turns.append(state_turn)
            weights.append(weight)
            offsets_by_row.append(offset)
            kinds.append(kind)
            if kind == 0:
                step_rows.append((index, game_index, step_index))
                if privileged and "priv_hand" in state:
                    private_rows.append(index)
                if action is not None and len(state["act_info"]) >= 2:
                    policy_rows.append(index)
                    chosen.append(action)
                    soft_targets.append(soft)
                    searches.append(search)
                if delta6 is not None:
                    delta_rows.append(index)
                    delta_chosen.append(action)
                    delta_targets.append(delta6)
            elif kind == 1:
                eot_rows.append((index, game_index, step_index))
            elif kind == 2:
                turn0_rows.append((index, game_index, step_index))
        row_offsets.append(len(rows))

    def tensor(values, dtype=torch.float32):
        return torch.as_tensor(values, dtype=dtype, device=device)

    batch = pack_states(rows, device, privileged, config)
    soft = np.zeros((len(policy_rows), batch["act_mask"].shape[1]), dtype=np.float32)
    search_q = np.zeros_like(soft)
    search_visits = np.zeros(soft.shape, dtype=np.int64)
    root_v_logit = np.zeros(len(policy_rows), dtype=np.float32)
    has_search_q = np.zeros(len(policy_rows), dtype=bool)
    for i, probs in enumerate(soft_targets):
        if probs is not None:
            soft[i, :len(probs)] = probs
    for i, (q, visits, root) in enumerate(searches):
        if q is not None:
            search_q[i, :len(q)] = q
        if visits is not None:
            search_visits[i, :len(visits)] = visits
            has_search_q[i] = q is not None and sum(visits) > 0
        if root is not None:
            root_v_logit[i] = root
    hand_targets = [(i,j,cid) for i,row in enumerate(rows) for j,cid in row.get("_hand_targets", ())]
    reply_rows = [i for i, row in enumerate(rows) if "_reply6" in row]
    reply_targets = np.asarray([rows[i]["_reply6"] for i in reply_rows], dtype=np.float32).reshape(
        -1, config.effect_labels)
    rule_entities, rule_binary, rule_regress, rule_regress_mask, rule_rows, rule_counts = [], [], [], [], [], []
    rule_quiet = []
    rule_stats = Counter()
    for i, row in enumerate(rows):
        rules = row.get("_rules")
        if rules is None:
            continue
        if isinstance(rules, str):
            rule_stats["skipped_" + rules] += 1
            continue
        action = rules["chosen"]
        rule_stats["steps"] += 1
        rule_stats["dropped_rows"] += rules["dropped"]
        rule_stats["invalid_changes"] += rules["invalid_changes"]
        rule_rows.append((i, action))
        rule_counts.append(rules["counts"])
        rule_quiet.append(rules["quiet"])
        rule_stats["quiet_steps"] += rules["quiet"]
        source, target = (int(v) for v in row["act_info"][action][1:3])
        for pointer, kind, binary, regress in rules["entities"]:
            rule_entities.append((i, pointer, action, kind, int(pointer == source), int(pointer == target),
                                  int(rules["quiet"])))
            rule_binary.append(binary)
            rule_regress.append([0 if v is None else v for v in regress])
            rule_regress_mask.append([v is not None for v in regress])
    inputs = ((batch, None, None, None) if histories is None else
              (batch, pack_history(histories, device), tensor(history_rows, torch.long), tensor(cursors, torch.long)))
    return inputs, {
        "hand_targets": tensor(hand_targets, torch.long).reshape(-1, 3),
        "reply_rows": tensor(reply_rows, torch.long), "reply6": tensor(reply_targets),
        "outcome": tensor(targets), "hp": tensor(hp), "turns": tensor(turns),
        "state_turns": tensor(state_turns, torch.long), "weights": tensor(weights),
        "offsets": tensor(offsets_by_row), "kind": tensor(kinds, torch.long),
        "step_rows": step_rows, "eot_rows": eot_rows, "turn0_rows": turn0_rows, "policy_rows": tensor(policy_rows, torch.long),
        "row_offsets": row_offsets,
        "chosen": tensor(chosen, torch.long),
        "soft": tensor(soft), "private_rows": tensor(private_rows, torch.long),
        "search_q": tensor(search_q), "search_visits": tensor(search_visits, torch.long),
        "root_v_logit": tensor(root_v_logit), "has_search_q": tensor(has_search_q, torch.bool),
        "delta_rows": tensor(delta_rows, torch.long), "delta_chosen": tensor(delta_chosen, torch.long),
        "delta6": tensor(np.asarray(delta_targets, dtype=np.float32).reshape(-1, config.effect_labels)),
        "rule_entities": tensor(rule_entities, torch.long).reshape(-1, 7),
        "rule_quiet": tensor(rule_quiet, torch.bool),
        "rule_binary": tensor(rule_binary, torch.long).reshape(-1, len(RULE_BINARY)),
        "rule_regress": tensor(rule_regress).reshape(-1, len(RULE_REGRESS)),
        "rule_regress_mask": tensor(rule_regress_mask, torch.bool).reshape(-1, len(RULE_REGRESS)),
        "rule_rows": tensor(rule_rows, torch.long).reshape(-1, 2),
        "rule_counts": tensor(rule_counts).reshape(-1, len(RULE_COUNTS)),
        "rule_stats": rule_stats,
    }


def weighted_mean(values, weights):
    return (values * weights).sum() / weights.sum().clamp_min(1e-8)


def policy_log_probs(logits, mask, temperature=1.0):
    log_probs = (logits / temperature).log_softmax(-1)
    return log_probs.masked_fill(~mask, 0)


CHOICE_ACTION = 4  # an open choice: Discover, Assemble, "choose one of these" after a card was played


def choice_uniform(info, mask):
    """The reference of the zero-avoiding term: uniform over what to do (action type, source, Choose One mode), then
    over the legal targets and positions of that choice, so that a spell with 14 targets does not weigh 14 times.
    Every option of an open choice is a choice of its own. info: act_info of N decisions [N, A, 5]."""
    kind, source, _, _, mode = info.unbind(-1)
    key = (kind * 1024 + source + 1) * 8 + mode + 1
    key = torch.where(kind == CHOICE_ACTION, 2**20 + torch.arange(key.shape[1], device=key.device), key)
    ordered, order = torch.where(mask, key, -1).sort(-1)
    valid = mask.gather(-1, order)
    first = valid & torch.cat((torch.ones_like(valid[:, :1]), ordered[:, 1:] != ordered[:, :-1]), -1)
    group = first.long().cumsum(-1)
    counts = torch.zeros(len(key), key.shape[1] + 1, device=key.device).scatter_add(-1, group, valid.float())
    prob = valid.float() / counts.gather(-1, group).clamp_min(1) / first.sum(-1, keepdim=True).clamp_min(1)
    return torch.zeros_like(prob).scatter(-1, order, prob)


def uniform_kl(logp, info, mask):
    """KL(choice_uniform || policy) of each decision. Its gradient on a logit is policy - reference, so it still
    lifts an action whose probability is practically zero, where the pull of the entropy bonus vanishes."""
    reference = choice_uniform(info, mask)
    return (torch.xlogy(reference, reference) - reference * logp).sum(-1)


def choose_one_terms(logp, info, mask):
    """The part of a decision that picks the mode of a Choose One card: per decision, summed over the cards with two or
    more modes, P(card) times (entropy of the mode given the card, KL(uniform || mode given the card)). P(card) has no
    gradient: the terms must not make such cards themselves more attractive. Returns (entropy, KL, P(those cards))."""
    kind, source, _, _, mode = info.unbind(-1)
    play = mask & (kind == 0) & (source >= 0)
    width, modes = int(info[..., 1].max()) + 1, int(info[..., 4].max()) + 2
    zero = logp.new_zeros(len(logp))
    if width < 1 or modes < 2:
        return zero, zero, zero
    slot = torch.where(play, source * modes + mode + 1, 0)
    offered = torch.zeros(len(logp), width * modes, device=logp.device).scatter_add(-1, slot, play.float())
    offered = offered.view(-1, width, modes) > 0
    several = offered.sum(-1) > 1
    if not bool(several.any()):
        return zero, zero, zero
    joint = logp.new_zeros(len(logp), width * modes).scatter_add(-1, slot, logp.exp() * play).view(-1, width, modes)
    card = joint.sum(-1)
    given = torch.where(offered, joint.clamp_min(1e-30).log() - card.clamp_min(1e-30).log()[..., None], 0.)
    entropy = -(given.exp() * offered * given).sum(-1)
    count = offered.sum(-1).clamp_min(1)
    kl = -(given.sum(-1) / count) - count.log()
    weight = card.detach() * several
    return (weight * entropy).sum(-1), (weight * kl).sum(-1), weight.sum(-1)


def exploration_coefs(args, iteration=None):
    """Coefficients of (entropy bonus, zero-avoiding term), each for (ordinary decisions, open choices, mulligan, mode of
    a Choose One or either-side card). None when every decision has the entropy bonus of --entropy-coef and nothing else,
    unless --uniform-kl-coef-mull is given (0 keeps the metrics of each kind in the log)."""
    table = []
    for name in ("entropy_coef", "uniform_kl_coef"):
        base = getattr(args, name, 0.) or 0.
        choice, mull, mode = (getattr(args, f"{name}_{kind}", None) for kind in ("choice", "mull", "mode"))
        choice = base if choice is None else choice
        table.append([base, choice, base if mull is None else mull, choice if mode is None else mode])
    boost = uniform_kl_boost(args, iteration)
    table[1] = [boost * value for value in table[1]]
    asked = getattr(args, "uniform_kl_coef_mull", None) is not None
    return None if len(set(table[0])) == 1 and not any(table[1]) and not asked else table


def uniform_kl_boost(args, iteration):
    """--uniform-kl-boost F A B: factor on all zero-avoiding coefficients, F in round A, falling by the same ratio every
    round to 1 in round B, and 1 from there on (before round A: F)."""
    setting = getattr(args, "uniform_kl_boost", None)
    if not setting or iteration is None:
        return 1.
    factor, first, last = setting
    return factor ** (1 - min(1., max(0., (iteration - first) / (last - first))))


def slot_entropy_shift(logp, info, mask):
    """Zero, with a gradient: the entropy of a card's slots counts P(card) times, and that P(card) is made a constant here,
    so that the bonus does not favour a card for having many slots."""
    slotted = mask & (info[..., 3] >= SLOT_CODE)
    if not bool(slotted.any()):
        return logp.new_zeros(len(logp))
    row, col = slotted.nonzero(as_tuple=True)
    first = info[row, col, 3] // SLOT_CODE - 1 == info[row, col, 3] % SLOT_CODE
    group = first.long().cumsum(0) - 1
    chosen, size = logp[row, col], int(first.sum())
    peak = logp.new_full((size,), -torch.inf).scatter_reduce(0, group, chosen.detach(), "amax")
    card = logp.new_zeros(size).index_add(0, group, (chosen - peak[group]).exp()).log() + peak
    given = chosen - card[group]
    entropy = logp.new_zeros(size).index_add(0, group, -given.exp() * given)
    return logp.new_zeros(len(logp)).index_add(0, row[first], (card.exp().detach() - card.exp()) * entropy)


def exploration_terms(logp, info, mask, coefs):
    """(what the loss gains per decision [N], metrics) for the coefficients of exploration_coefs. The metrics are sums
    over the decisions divided by their number: finish_exploration_metrics turns them into means per kind."""
    entropy = -((logp.exp() * mask) * logp).sum(-1)
    entropy = entropy + slot_entropy_shift(logp, info, mask)
    kl = uniform_kl(logp, info, mask)
    kind = torch.where(info[:, 0, 0] == CHOICE_ACTION, 1, torch.where(info[:, 0, 0] == MULLIGAN_ACTION, 2, 0))
    of_entropy, of_kl = (logp.new_tensor(row) for row in coefs)
    gain = of_entropy[kind] * entropy - of_kl[kind] * kl
    mode_entropy, mode_kl, mode_share = choose_one_terms(logp, info, mask)
    ordinary = kind == 0
    gain = gain + ordinary * ((coefs[0][3] - coefs[0][0]) * mode_entropy - (coefs[1][3] - coefs[1][0]) * mode_kl)
    parts = {"_kl_play": kl * ordinary, "_n_play": ordinary, "_h_play": entropy * ordinary,
             "_h_mode": mode_entropy * ordinary, "_n_mode": mode_share * ordinary, "_kl_mode": mode_kl * ordinary}
    for name, index in (("choice", 1), ("mull", 2)):
        mine = kind == index
        parts.update({f"_h_{name}": entropy * mine, f"_kl_{name}": kl * mine, f"_n_{name}": mine})
    return gain, torch.stack([parts[key].detach().float().mean() for key in EXPLORATION_PARTS])


EXPLORATION_KINDS = ("play", "choice", "mull", "mode")
EXPLORATION_PARTS = tuple(f"_{part}_{kind}" for kind in EXPLORATION_KINDS for part in ("n", "h", "kl"))


def finish_exploration_metrics(metrics):
    for name in EXPLORATION_KINDS:
        count = metrics.pop(f"_n_{name}")
        for short, long in (("h", "entropy"), ("kl", "uniform_kl")):
            total = metrics.pop(f"_{short}_{name}")
            metrics[f"{long}_{name}"] = total / count if count > 0 else None


@torch.no_grad()
def completed_q_target(prior_logits, mask, search_q, search_visits, root_v_logit, c_visit=10.0, c_scale=0.5,
                       q_norm="none", q_norm_eps=0.01):
    prior_logits = prior_logits.float().masked_fill(~mask, -torch.inf)
    prior_probs = prior_logits.softmax(-1)
    visits = search_visits.masked_fill(~mask, 0)
    visited = visits > 0
    q_prob = search_q.float().sigmoid()
    v_root = root_v_logit.float().reshape(-1, 1).sigmoid()
    sum_visits = visits.sum(-1, keepdim=True).float()
    visited_priors = prior_probs * visited
    visited_pi_sum = visited_priors.sum(-1, keepdim=True)
    weighted_q = (visited_priors * q_prob).sum(-1, keepdim=True) / visited_pi_sum.clamp_min(1e-6)
    v_mix = torch.where(visited_pi_sum > 1e-5, (v_root + sum_visits * weighted_q) / (1 + sum_visits), v_root)
    completed_q = torch.where(visited, q_prob, v_mix.clamp(0, 1))
    max_n = visits.max(-1, keepdim=True).values.float()
    if q_norm == "minmax":
        q_min = completed_q.masked_fill(~mask, torch.inf).amin(-1, keepdim=True)
        q_max = completed_q.masked_fill(~mask, -torch.inf).amax(-1, keepdim=True)
        scale = (q_max - q_min).clamp_min(q_norm_eps)
        norm_q = ((completed_q - q_min) / scale).masked_fill(~mask, 0.0)
        sigma = (c_visit + max_n) * c_scale * norm_q
    else:
        sigma = (c_visit + max_n) * c_scale * completed_q
    return (prior_logits + sigma).masked_fill(~mask, -torch.inf).softmax(-1)


def hand_label_sample(targets, limit=512):
    """The hand labels a step trains on: all of them, or a random `limit` to bound the full-vocabulary softmax."""
    labels = targets["hand_targets"]
    if len(labels) > limit:
        labels = labels[torch.randperm(len(labels), device=labels.device)[:limit]]
    return labels


def hand_aux_loss(model, output, targets):
    if "hand_pred_logits" in output:  # computed inside forward (forward_game_trajectory(hand_labels=...))
        logits, ids = output["hand_pred_logits"], output["hand_pred_ids"]
        if model.config.hand_groups:
            return F.cross_entropy(logits, ids - 1, ignore_index=-1, reduction="sum") / ids.ne(0).sum().clamp_min(1)
        return F.cross_entropy(logits, ids - 1)
    labels = hand_label_sample(targets)
    if not len(labels):
        return output["value_logit"].new_zeros(())
    rows, positions, ids = labels.unbind(1)
    logits = model.hand_logits(output["tok_rep"][rows, positions], output["hand_table"])
    if model.config.hand_groups:
        logits = model.hand_candidates(logits, output["hand_public"], rows, positions)
        # Never use a hidden label to modify a candidate set.
        ids = ids.masked_fill(~model.hand_candidates.masks[0,ids], 0)
        return F.cross_entropy(logits, ids - 1, ignore_index=-1, reduction="sum") / ids.ne(0).sum().clamp_min(1)
    return F.cross_entropy(logits, ids - 1)


def parse_horizon_gammas(text):
    gammas = tuple(float(part) for part in text.split(","))
    if len(set(gammas)) != len(gammas) or not all(0 < g <= 1 for g in gammas):
        raise argparse.ArgumentTypeError("Use distinct discounts in (0, 1]")
    return gammas


def horizon_targets(games, targets, gammas):
    """Use the original seat result, never a GAE/TD value. Packed rows remain grouped by game after slicing."""
    outcome = targets["outcome"]
    # A negative end turn marks a draw or missing result, even if its outcome was encoded as a loss.
    ends = [game["Turns"] if game.get("Winner") in (1, 2) else -1 for game in games]
    end = torch.as_tensor(np.repeat(ends, np.diff(targets["row_offsets"])), device=outcome.device)
    turns = (end - targets["state_turns"]).clamp_min(0)
    sign = (2 * outcome - 1).masked_fill(end < 0, 0)
    return sign[:, None] * outcome.new_tensor(gammas).pow(turns[:, None])


def horizon_loss(pred, target, weights):
    """Mean across horizons. Carry weighted moments through DDP and minibatch reduction before taking Pearson r."""
    w = weights[:, None]
    error = (pred - target).square()
    loss = weighted_mean(error.mean(1), weights)
    with torch.no_grad():
        stats = torch.stack([(w * x).sum(0) for x in
                             (error, pred, target, pred.square(), target.square(), pred * target)])
    return loss, torch.cat((weights.sum().view(1), stats.flatten()))


def finish_horizon_metrics(metrics, gammas):
    # All raw sums were reduced with the same divisor, which cancels here.
    if "_hz0" not in metrics:
        return
    weight = max(metrics.pop("_hz0"), 1e-8)
    moments = np.array([metrics.pop(f"_hz{i+1}") for i in range(6 * len(gammas))]).reshape(6, -1) / weight
    for g, (mse, x, y, xx, yy, xy) in zip(gammas, moments.T):
        metrics[f"horizon_loss_g{g}"] = float(mse)
        denom = math.sqrt(max(0., xx - x*x) * max(0., yy - y*y))
        metrics[f"horizon_corr_g{g}"] = float(np.clip((xy - x*y) / denom, -1, 1)) if denom else 0.


def auxiliary_loss(output, targets, hp_weight=1.0, turns_weight=1.0):
    return (hp_weight * F.smooth_l1_loss(output["aux_hp_diff"], targets["hp"], reduction="none") +
            turns_weight * F.smooth_l1_loss(output["aux_turns_left"], targets["turns"], reduction="none"))


def reply_aux_loss(output, targets, quantile=None):
    """Opponent-reply head: smooth L1 on the mean half; with `quantile`, also a pinball loss on the other half."""
    rows = targets["reply_rows"]
    pred, y = output["reply6"][rows], targets["reply6"]
    width = y.shape[1]
    loss = F.smooth_l1_loss(pred[:, :width], y)
    if quantile:
        error = y - pred[:, width:]
        loss = loss + torch.maximum(quantile * error, (quantile - 1) * error).mean()
    return loss


def online_aux_weights(args):
    """PPO auxiliary weights: --hp-aux-weight / --turns-aux-weight override --aux-weight for their own target."""
    hp, turns = getattr(args, "hp_aux_weight", None), getattr(args, "turns_aux_weight", None)
    return (args.aux_weight if hp is None else hp), (args.aux_weight if turns is None else turns)


def delta_aux_loss(output, targets, item_weights=None):
    """item_weights: one factor per value of the head (--delta6-item-weights); None counts them equally."""
    predicted = output["pred_delta6"][targets["delta_rows"], targets["delta_chosen"]]
    if item_weights is None:
        return F.smooth_l1_loss(predicted, targets["delta6"])
    if len(item_weights) != predicted.shape[1]:
        raise ValueError(f"{len(item_weights)} item weights for {predicted.shape[1]} values")
    loss = F.smooth_l1_loss(predicted, targets["delta6"], reduction="none")
    return (loss * loss.new_tensor(item_weights)).mean()


def parse_item_weights(text):
    values = [float(part) for part in text.split(",")]
    if not all(math.isfinite(value) and value >= 0 for value in values):
        raise argparse.ArgumentTypeError("weights must be finite and not negative")
    return values


def bc_policy(output, batch, targets, args):
    rows, chosen = targets["policy_rows"], targets["chosen"]
    logits = output["policy_logits"][rows]
    mask = batch["act_mask"][rows]
    logp = policy_log_probs(logits, mask)
    nll = -logp.gather(1, chosen[:, None]).squeeze(1)
    smooth = (1 - args.label_smoothing) * nll - args.label_smoothing * logp.sum(1) / mask.sum(1)
    soft = targets["soft"]
    kl = (torch.xlogy(soft, soft) - soft * logp).sum(dim=1)
    blend = args.soft_kl_weight * soft.sum(1).gt(0)
    return logits, nll, (1 - blend) * smooth + blend * kl


def binary_auc(targets, scores):
    order = np.argsort(scores, kind="stable")
    scores = np.asarray(scores)[order]
    labels = np.asarray(targets)[order]
    wins, losses = int((labels == 1).sum()), int((labels == 0).sum())
    if not wins or not losses:
        return 0.5
    starts = np.flatnonzero(np.r_[True, scores[1:] != scores[:-1]])
    positives = np.add.reduceat((labels == 1).astype(int), starts)
    negatives = np.add.reduceat((labels == 0).astype(int), starts)
    return float((positives * (np.cumsum(negatives) - 0.5 * negatives)).sum() / (wins * losses))


@torch.no_grad()
def validate_bc(model, games, args):
    model.eval()
    sums, counts = defaultdict(float), defaultdict(int)
    labels, scores = [], []
    for group in batches(games, args.batch_games):
        inputs, targets = pack_trajectories(group, args.device, config=model.config)
        with autocast(args):
            output = model.forward_game_trajectory(*inputs)
        ce_rows = targets["policy_rows"]
        if len(ce_rows):
            logits, nll, _ = bc_policy(output, inputs[0], targets, args)
            chosen = targets["chosen"][:, None]
            top = logits.topk(min(3, logits.shape[1]), dim=-1).indices
            sums["ce"] += nll.sum().item()
            sums["top1"] += (top[:, :1] == chosen).sum().item()
            sums["top3"] += (top == chosen).any(1).sum().item()
            for key in ("ce", "top1", "top3"):
                counts[key] += len(top)
        logits = output["value_logit"] + targets["offsets"]
        vf = F.binary_cross_entropy_with_logits(logits, targets["outcome"], reduction="none")
        for kind, key in enumerate(("step_vf", "eot_vf", "turn0_vf")):
            select = targets["kind"] == kind
            sums[key] += vf[select].sum().item()
            counts[key] += select.sum().item()
            if kind == 1:
                labels.extend(targets["outcome"][select].tolist())
                scores.extend(logits[select].tolist())
    if not all(counts[key] for key in ("ce", "eot_vf", "turn0_vf")):
        raise ValueError("Validation requires non-forced decisions, EotSamples, and Turn0Samples")
    metrics = {f"val_{key}": total / counts[key] for key, total in sums.items()}
    metrics["val_eot_auc"] = binary_auc(labels, scores)
    metrics["joint_score"] = metrics["val_ce"] + 1.5 * metrics["val_eot_vf"]
    return metrics


def batches(items, size):
    for start in range(0, len(items), size):
        yield items[start:start + size]


def private_row_values(model, encoded, args, chunk=32, packed_round=None, chunk_rows=8192):
    """Central critic (priv_residual): the privileged value probability of every decision row that has the
    opponent's hand and deck, per game in encoded row order, NaN elsewhere. One no-grad pass of the current
    (pre-update) model over the round, so decision-level minibatches can use it as the GAE baseline.
    With packed_round (prepack), whole games of about chunk_rows rows are cut out of it instead of packed again."""
    was_training = model.training
    model.eval()
    out = []
    if packed_round is not None:
        groups, rows = [[]], 0
        for g, (_, game_rows) in enumerate(encoded):
            if groups[-1] and rows + len(game_rows) > chunk_rows:
                groups.append([])
                rows = 0
            groups[-1].append(g)
            rows += len(game_rows)
        groups = [group for group in groups if group]
    else:
        groups = [list(range(start, min(start + chunk, len(encoded)))) for start in range(0, len(encoded), chunk)]
    try:
        with torch.no_grad(), autocast(args):
            for group in groups:
                part = [encoded[g] for g in group]
                inputs, targets = (packed_round.subset([(g, range(len(encoded[g][1]))) for g in group])
                                   if packed_round is not None else
                                   pack_trajectories(part, args.device, True, model.config))
                values = torch.full((len(targets["outcome"]),), float("nan"))
                rows = targets["private_rows"]
                if len(rows):
                    logits = model.forward_game_trajectory(*inputs, privileged=True)["priv_value_logit"]
                    values[rows.cpu()] = logits[rows].float().sigmoid().cpu()
                offset = 0
                for _, game_rows in part:
                    out.append(values[offset:offset + len(game_rows)].numpy())
                    offset += len(game_rows)
    finally:
        model.train(was_training)
    return out


def ppo_row_targets(games, encoded, args, chunk=256, private=None):
    """PPO value targets and advantages of every encoded row, per game, from whole trajectories (the recorded
    sampling values and log-probs only, so a game's targets do not depend on what else is in its minibatch).
    private: per game, the privileged values of its rows (private_row_values), used as the advantage baseline.
    Returns one (fair, advantage) pair of float32 arrays per game, in its encoded row order."""
    cpu_args = copy.copy(args)
    cpu_args.device = "cpu"
    out = []
    for start in range(0, len(games), chunk):
        part_games, part = games[start:start + chunk], encoded[start:start + chunk]
        outcome, step_rows, eot_rows, turn0_rows, offsets = [], [], [], [], [0]
        for game_index, (_, game_rows) in enumerate(part):
            for row in game_rows:
                index = len(outcome)
                if isinstance(row, PackedRowInfo):
                    kind, step_index = row.kind, row.step_index
                    outcome.append(row.outcome)
                else:
                    kind, step_index = row[9], row[10]
                    outcome.append(row[3])
                (step_rows if kind == 0 else eot_rows if kind == 1 else turn0_rows).append(
                    (index, game_index, step_index))
            offsets.append(len(outcome))
        light = dict(outcome=torch.as_tensor(outcome, dtype=torch.float32), step_rows=step_rows,
                     eot_rows=eot_rows, turn0_rows=turn0_rows)
        private_values = {}
        if private is not None:
            for game_index, values in enumerate(private[start:start + chunk]):
                base = offsets[game_index]
                private_values.update((base + i, float(v)) for i, v in enumerate(values) if not np.isnan(v))
        fair, advantage = prepare_online_targets(part_games, light, cpu_args, np.zeros(len(part_games)),
                                                 private_values)
        fair, advantage = fair.numpy(), advantage.numpy()
        out.extend((fair[a:b], advantage[a:b]) for a, b in zip(offsets, offsets[1:]))
    return out


def ppo_policy_row(game, row):
    """A row the PPO policy loss trains on: a recorded decision with a choice (online_update's own filter)."""
    if isinstance(row, PackedRowInfo):
        return row.policy
    state, kind, step_index, action = row[0], row[9], row[10], row[11]
    return (kind == 0 and action is not None and len(state["act_info"]) >= 2
            and game["Steps"][step_index].get("OldLogProb") is not None)


def decision_minibatches(games, encoded, target, rng, team=None, whole_games=False):
    """Decision-level shuffle: this epoch's minibatches as lists of (game index, row indices). Policy rows are
    shuffled over the whole round and split into K equal parts, K = round(all ranks' policy rows / target);
    the other rows (value-only decisions, end of turn, turn 0, mulligan teacher steps) are shuffled and split the
    same way. Every row is used once; both ranks get the same K.
    whole_games: shuffle the games instead and cut the same K steps between games, so that all rows of a game are in
    one step. Shuffled rows show the value head one game's result over many steps, and it learns to recognize games."""
    if whole_games:
        counts = [sum(ppo_policy_row(game, row) for row in rows) for game, (_, rows) in zip(games, encoded)]
        total, least_games = team.decision_counts(sum(counts), len(games)) if team else (sum(counts), len(games))
        steps = max(1, min(round(total / target), least_games))
        order = list(range(len(games)))
        rng.shuffle(order)
        parts, done = [[] for _ in range(steps)], 0
        for place, g in enumerate(order):
            # By policy rows; every step gets at least one game.
            k = min(steps - 1, int(steps * (done + counts[g] / 2) / max(1, sum(counts))))
            now = max((i for i, part in enumerate(parts) if part), default=-1)
            k = max(now, min(k, now + 1), steps - (len(order) - place))
            parts[k].append((g, list(range(len(encoded[g][1])))))
            done += counts[g]
        return parts
    policy, other = [], []
    for g, (game, (_, game_rows)) in enumerate(zip(games, encoded)):
        for i, row in enumerate(game_rows):
            (policy if ppo_policy_row(game, row) else other).append((g, i))
    total = len(policy) + len(other)
    if team:
        global_policy, least_total = team.decision_counts(len(policy), total)
    else:
        global_policy, least_total = len(policy), total
    steps = max(1, round((global_policy or least_total) / target))
    steps = max(1, min(steps, least_total))
    rng.shuffle(policy)
    rng.shuffle(other)
    parts = []
    for k in range(steps):
        chosen = defaultdict(list)
        for items in (policy, other):
            lo, hi = len(items) * k // steps, len(items) * (k + 1) // steps
            for g, i in items[lo:hi]:
                chosen[g].append(i)
        parts.append([(g, sorted(rows)) for g, rows in chosen.items()])
    return parts


def split_minibatches(games, encoded, target, rng, team=None):
    """--decision-shuffle split: per step (parts for the value and auxiliary losses, parts for the policy losses). The value
    parts keep every game in one step (all its rows); the policy parts are the same round's policy rows shuffled one by one, so
    a step's advantages come from thousands of games instead of about a hundred. Every row is used once by its own losses."""
    value = decision_minibatches(games, encoded, target, rng, team, True)
    rows = [(g, i) for g, (game, (_, game_rows)) in enumerate(zip(games, encoded))
            for i, row in enumerate(game_rows) if ppo_policy_row(game, row)]
    rng.shuffle(rows)
    policy = []
    for k in range(len(value)):
        chosen = defaultdict(list)
        for g, i in rows[len(rows) * k // len(value):len(rows) * (k + 1) // len(value)]:
            chosen[g].append(i)
        policy.append([(g, sorted(own)) for g, own in chosen.items()])
    return list(zip(value, policy))


def minibatch_rng(args, iteration, epoch, rng, team=None):
    """Generator for one epoch's decision_minibatches. Under DDP the ranks shuffle lists of different lengths, so
    drawing from the shared rng would leave each rank with its own state, and the next round's opponent draw
    (opponent_shards, one global plan that Team.shard splits) would differ between the ranks: seeds at the split would
    be played twice or not at all. Each rank therefore shuffles with a generator of its own."""
    return random.Random(f"minibatch/{args.seed}/{iteration}/{epoch}/{team.rank}") if team else rng


# Row-keyed target groups of pack_trajectories: (row key, column of the row in it, fields aligned with it).
PACK_ROW_GROUPS = (
    ("policy_rows", None, ("chosen", "root_v_logit", "has_search_q", "soft", "search_q", "search_visits")),
    ("private_rows", None, ()),
    ("delta_rows", None, ("delta_chosen", "delta6")),
    ("reply_rows", None, ("reply6",)),
    ("hand_targets", 0, ()),
    ("rule_entities", 0, ("rule_binary", "rule_regress", "rule_regress_mask")),
    ("rule_rows", 0, ("rule_quiet", "rule_counts")),
)
PACK_ROW_TENSORS = ("outcome", "hp", "turns", "state_turns", "weights", "offsets", "kind")
PACK_REF_LISTS = ("step_rows", "eot_rows", "turn0_rows")
PACK_ACT_WIDTH = ("soft", "search_q", "search_visits")


def pack_round_numpy(entries, privileged, config):
    """pack_trajectories(entries) on the CPU as compact numpy (64-bit integers stored as int32, dtypes kept to restore
    them), with each row's length per state field and per-row rule statistics: the input of PackedRound. Rollout
    encoder processes make one per game (AUTOSTONE_PREPACK_WORKERS=1); merge_round_numpy joins them."""
    inputs, targets = pack_trajectories(entries, torch.device("cpu"), privileged, config)
    rows = [row[0] for _, game_rows in entries for row in game_rows]
    dtypes = {}
    def compact(name, value):
        dtypes[name] = value.dtype
        value = value.numpy()
        return value.astype(np.int32) if value.dtype == np.int64 else value
    batch = {key: compact("batch." + key, value) for key, value in inputs[0].items()}
    tensors = {key: compact("targets." + key, value) for key, value in targets.items() if torch.is_tensor(value)}
    refs = {key: np.asarray(targets[key], dtype=np.int64).reshape(-1, 3) for key in PACK_REF_LISTS}
    lengths = {key: np.asarray([len(row.get(key, ())) for row in rows], dtype=np.int32)
               for key in state_fields(config, privileged)}
    stats = defaultdict(lambda: np.zeros(len(rows), dtype=np.int64))
    for i, row in enumerate(rows):
        rules = row.get("_rules")
        if isinstance(rules, str):
            stats["skipped_" + rules][i] += 1
        elif rules is not None:
            for key, value in (("steps", 1), ("dropped_rows", rules["dropped"]),
                               ("invalid_changes", rules["invalid_changes"]), ("quiet_steps", rules["quiet"])):
                stats[key][i] += value
    return dict(rows=len(rows), batch=batch, targets=tensors, refs=refs, lengths=lengths, stats=dict(stats),
                dtypes=dtypes)


def complete_worker_packs(packs, encoded, privileged, config):
    # A small opponent shard may use a single C# process and skip the encoder pool.
    # Pack just those games locally; compact rows cannot be encoded a second time.
    if any(p is not None for p in packs):
        for i, pack in enumerate(packs):
            if pack is None:
                packs[i] = pack_round_numpy([encoded[i]], privileged, config)


def merge_threads():
    """Threads that merge a round's packs (AUTOSTONE_MERGE_THREADS): one thread took 11 s for a card's 5500 games."""
    return int(os.environ.get("AUTOSTONE_MERGE_THREADS") or min(8, max(1, (os.cpu_count() or 2) // 4)))


def fill_padded(out, arrays, starts, low, high):
    """out = rows low..high of the arrays one below the other, each padded with zeros to out's width."""
    first = int(np.searchsorted(starts, low, side="right")) - 1
    for i in range(first, len(arrays)):
        begin = int(starts[i])
        if begin >= high:
            break
        a = arrays[i][max(0, low - begin):high - begin]
        if not len(a):
            continue
        rows = out[max(begin, low) - low:][:len(a)]
        rows[:, :a.shape[1]] = a
        if a.shape[1] < out.shape[1]:
            rows[:, a.shape[1]:] = 0


def fill_in_threads(pool, threads, out, arrays, starts, low, high):
    edges = np.linspace(low, high, threads + 1).astype(int)
    for task in [pool.submit(fill_padded, out[a - low:b - low], arrays, starts, a, b)
                 for a, b in zip(edges, edges[1:]) if b > a]:
        task.result()


class GpuJoin:
    """Joins padded fields straight into GPU memory through two small pinned buffers, instead of building the whole
    round in ordinary memory first."""

    def __init__(self, device, megabytes=128):
        self.device = device
        self.buffers = [torch.empty(megabytes * 2**20, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.sent = [None, None]

    def __call__(self, pool, threads, arrays, starts, shape):
        dtype = arrays[0].dtype
        out = torch.empty(shape, dtype=torch.from_numpy(np.empty(0, dtype)).dtype, device=self.device)
        row_bytes = int(np.prod(shape[1:], dtype=np.int64)) * dtype.itemsize
        step = max(1, self.buffers[0].numel() // max(1, row_bytes))
        if row_bytes > self.buffers[0].numel():
            raise ValueError("One row is larger than the pinned buffer")
        for turn, low in enumerate(range(0, shape[0], step)):
            high, side = min(shape[0], low + step), turn % 2
            if self.sent[side] is not None:
                self.sent[side].synchronize()
            part = self.buffers[side][:(high - low) * row_bytes].view(out.dtype).view(high - low, *shape[1:])
            fill_in_threads(pool, threads, part.numpy(), arrays, starts, low, high)
            out[low:high].copy_(part, non_blocking=True)
            self.sent[side] = torch.cuda.Event()
            self.sent[side].record()
        for i, event in enumerate(self.sent):
            if event is not None:
                event.synchronize()
                self.sent[i] = None  # the next field starts with the first buffer again
        return out


def merge_round_numpy(packs, gpu_join=None):
    """One pack_round_numpy result for several, as if all their games had been packed together: fields padded to the
    widest row, row references shifted, game indices renumbered in order. gpu_join (GpuJoin): the padded fields, nearly
    all of the data, come back as GPU tensors."""
    with ThreadPoolExecutor(merge_threads()) as pool:
        return _merge_round(packs, pool, gpu_join)


def _merge_round(packs, pool, gpu_join):
    if len(packs) == 1:
        return packs[0]
    offsets = np.cumsum([0] + [pack["rows"] for pack in packs])
    def join(arrays, pad_axis=None):
        if pad_axis is None:
            return np.concatenate(arrays)
        width = max(a.shape[pad_axis] for a in arrays)
        starts = np.cumsum([0] + [len(a) for a in arrays])
        shape = (int(starts[-1]), width, *arrays[0].shape[2:])
        if gpu_join is not None and all(shape):
            return gpu_join(pool, merge_threads(), arrays, starts[:-1], shape)
        out = np.empty(shape, dtype=arrays[0].dtype)
        fill_in_threads(pool, merge_threads(), out, arrays, starts[:-1], 0, shape[0])
        return out
    first = packs[0]
    batch = {key: join([p["batch"][key] for p in packs], None if first["batch"][key].ndim == 1 or key == "dense"
                       else 1) for key in first["batch"]}
    row_keys = {key: col for key, col, _ in PACK_ROW_GROUPS}
    targets = {}
    for key in first["targets"]:
        arrays = [p["targets"][key] for p in packs]
        if key in row_keys:
            shifted = []
            for a, off in zip(arrays, offsets):
                a = a.copy()
                if row_keys[key] is None:
                    a += off
                else:
                    a[:, row_keys[key]] += off
                shifted.append(a)
            arrays = shifted
        targets[key] = join(arrays, 1 if key in PACK_ACT_WIDTH else None)
    refs = {}
    for key in PACK_REF_LISTS:
        parts = []
        for g, (p, off) in enumerate(zip(packs, offsets)):
            a = p["refs"][key].copy()
            a[:, 0] += off
            a[:, 1] = g
            parts.append(a)
        refs[key] = np.concatenate(parts)
    lengths = {key: np.concatenate([p["lengths"][key] for p in packs]) for key in first["lengths"]}
    stat_keys = sorted({key for p in packs for key in p["stats"]})
    stats = {key: np.concatenate([p["stats"].get(key, np.zeros(p["rows"], dtype=np.int64)) for p in packs])
             for key in stat_keys}
    return dict(rows=int(offsets[-1]), batch=batch, targets=targets, refs=refs, lengths=lengths, stats=stats,
                dtypes=first["dtypes"], game_rows=offsets)


class PackedRound:
    """AUTOSTONE_PREPACK=cpu|gpu: a whole round packed once (pack_round_numpy over all games, or the per-game packs of
    the rollout encoder processes merged), and each decision minibatch cut out of it: rows taken by index, padding
    trimmed to the minibatch's widest row, row/game references renumbered, int32 restored to the packed dtype. Gives
    the tensors pack_trajectories would give for the same minibatch (AUTOSTONE_PREPACK_CHECK=1 compares every one).
    Models without history only."""

    def __init__(self, pack, device, store, privileged=False, config=None, game_rows=None):
        self.device, self.privileged, self.config = torch.device(device), privileged, config
        self.store_device = torch.device(self.device if store == "gpu" else "cpu")
        self.rows, self.dtypes = pack["rows"], pack["dtypes"]
        self.starts = np.asarray(game_rows if game_rows is not None else pack["game_rows"], dtype=np.int64)
        self.game_starts = self.starts.tolist()
        pin = store == "cpu" and torch.cuda.is_available()
        def place(value):
            if torch.is_tensor(value):  # already there (GpuJoin)
                return value
            value = torch.from_numpy(np.ascontiguousarray(value)).to(self.store_device)
            return value.pin_memory() if pin else value
        self.batch = {key: place(value) for key, value in pack["batch"].items()}
        self.targets = {key: place(value) for key, value in pack["targets"].items()}
        self.bytes = sum(t.numel() * t.element_size() for d in (self.batch, self.targets) for t in d.values())
        self.lengths, self.refs, self.stats = pack["lengths"], pack["refs"], pack["stats"]
        # Entries of each row-keyed group sit in row order: row r owns [first[r], first[r + 1]).
        self.first = {}
        for key, col, _ in PACK_ROW_GROUPS:
            rows = pack["targets"][key] if col is None else pack["targets"][key][:, col]
            self.first[key] = np.searchsorted(rows, np.arange(self.rows + 1))
        for key in PACK_REF_LISTS:
            self.first[key] = np.searchsorted(self.refs[key][:, 0], np.arange(self.rows + 1))

    @classmethod
    def from_encoded(cls, encoded, device, store, privileged, config):
        entries = [slice_encoded(entry, range(len(entry[1])), True) for entry in encoded]
        if any(histories is not None and any(len(h["ev_src"]) for h in histories) for histories, _ in entries):
            raise ValueError("PackedRound needs rows without event histories")
        starts = np.cumsum([0] + [len(rows) for _, rows in entries])
        return cls(pack_round_numpy(entries, privileged, config), device, store, privileged, config, starts)

    @classmethod
    def from_game_packs(cls, packs, device, store, privileged, config):
        gpu = store == "gpu" and torch.device(device).type == "cuda"
        return cls(merge_round_numpy(packs, GpuJoin(torch.device(device)) if gpu else None), device, store, privileged, config,
                   np.cumsum([0] + [p["rows"] for p in packs]))

    def _value(self, store, name, index, width=None):
        value = store if width is None else store[:, :width]
        value = value.index_select(0, index).to(self.device, non_blocking=True)
        return value.to(self.dtypes[name]) if value.dtype != self.dtypes[name] else value

    def row_indices(self, parts):
        # In a shuffled batch most games contribute just one decision. Avoid a tiny
        # numpy allocation per game and reuse this index for the fixed PPO targets.
        starts = self.game_starts
        return np.fromiter((starts[g] + row for g, rows in parts for row in rows),
                           dtype=np.int64, count=sum(len(rows) for _, rows in parts))

    def subset(self, parts, *, policy_only=False, index=None):
        """parts: [(game index, row indices)] as decision_minibatches gives them."""
        if index is None:
            index = np.concatenate([self.starts[g] + np.asarray(rows, dtype=np.int64) for g, rows in parts])
        sizes = [len(rows) for _, rows in parts]
        part_of_game = np.full(len(self.starts), -1, dtype=np.int64)
        part_of_game[[g for g, _ in parts]] = np.arange(len(parts))
        if len(set(g for g, _ in parts)) != len(parts):
            raise ValueError("A game appears twice in one minibatch")
        to_store = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(self.store_device, non_blocking=True)
        idx = to_store(index)

        batch = {}
        for key, value in self.batch.items():
            if key in self.lengths:
                width = int(self.lengths[key][index].max()) if len(index) else 0
                batch[key] = self._value(value, "batch." + key, idx, width)
        for field, mask in (("tok_ids", "tok_mask"), ("act_info", "act_mask")):
            batch[mask] = self._value(self.batch[mask], "batch." + mask, idx, batch[field].shape[1])
        batch["dense"] = self._value(self.batch["dense"], "batch.dense", idx)
        act_width = batch["act_mask"].shape[1]

        def entries(key):
            """Indices of key's entries for the minibatch rows, in minibatch row order, and their new rows."""
            first = self.first[key]
            starts, counts = first[index], first[index + 1] - first[index]
            total = int(counts.sum())
            new_rows = np.repeat(np.arange(len(index)), counts)
            order = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts) + np.repeat(starts, counts)
            return order, new_rows

        t = self.targets
        # Split policy batches only need action labels (including search teachers).
        # Keep hand_targets for the random subsample draw, so later value batches see the same RNG.
        fields = ("weights",) if policy_only else PACK_ROW_TENSORS
        targets = {key: self._value(t[key], "targets." + key, idx) for key in fields}
        for key, col, aligned in PACK_ROW_GROUPS:
            if policy_only and key not in ("policy_rows", "private_rows", "hand_targets"):
                continue
            order, new_rows = entries(key)
            order_t = to_store(order)
            rows_t = torch.from_numpy(new_rows).to(self.device, non_blocking=True)
            if col is None:
                targets[key] = rows_t
            else:
                value = self._value(t[key], "targets." + key, order_t)
                value[:, col] = rows_t
                targets[key] = value
            for name in aligned:
                targets[name] = self._value(t[name], "targets." + name, order_t,
                                            act_width if name in PACK_ACT_WIDTH else None)
        for key in PACK_REF_LISTS:
            order, new_rows = entries(key)
            refs = self.refs[key][order]
            targets[key] = list(zip(new_rows.tolist(), part_of_game[refs[:, 1]].tolist(), refs[:, 2].tolist()))
        if not policy_only:
            targets["row_offsets"] = [0, *np.cumsum(sizes).tolist()]
            targets["rule_stats"] = Counter({key: int(value[index].sum()) for key, value in self.stats.items()})
        return (batch, None, None, None), targets


def same_packed(left, right, path="packed"):
    """Exact equality of two pack_trajectories results (tensors, lists, dicts, Counters)."""
    if isinstance(left, Counter) or isinstance(right, Counter):
        if Counter(left) != Counter(right):
            raise AssertionError(f"{path}: {left!r} != {right!r}")
    elif isinstance(left, dict):
        if set(left) != set(right):
            raise AssertionError(f"{path}: keys {sorted(set(left) ^ set(right))}")
        for key in left:
            same_packed(left[key], right[key], f"{path}.{key}")
    elif isinstance(left, (tuple, list)):
        if len(left) != len(right):
            raise AssertionError(f"{path}: length {len(left)} != {len(right)}")
        for i, (a, b) in enumerate(zip(left, right)):
            same_packed(a, b, f"{path}[{i}]")
    elif torch.is_tensor(left):
        if (not torch.is_tensor(right) or left.shape != right.shape or left.dtype != right.dtype
                or not torch.equal(left.cpu(), right.cpu())):
            raise AssertionError(f"{path}: tensors differ {tuple(left.shape)} {tuple(getattr(right, 'shape', ()))}")
    elif left != right:
        raise AssertionError(f"{path}: {left!r} != {right!r}")


def slice_encoded(entry, rows, drop_history):
    """One game's encoded rows restricted to `rows`; histories emptied when the model reads none."""
    histories, game_rows = entry
    if drop_history and histories is not None:
        histories = [{key: value[:0] for key, value in history.items()} for history in histories]
    return histories, [game_rows[i] for i in rows]


_LOADER = {}


def _loader_init(vocab, args, config):
    torch.set_num_threads(1)
    _LOADER.update(vocab=vocab, args=args, config=config)


def _slim_game(game):
    """The game without encoded model inputs, for targets computed after encoding (value-ft)."""
    game = dict(game)
    for key in ("Steps", "EotSamples"):
        if key in game:
            game[key] = [{k: v for k, v in sample.items() if k != "State"} for sample in game[key]]
    return game


def _loader_build(entries, outcomes, privileged=False, keep_games=False):
    """Read, parse and encode one batch of indexed games into CPU tensors (runs in a loader process)."""
    games = load_indexed_games(entries)
    if outcomes is not None:
        games = attach_outcomes(games, outcomes)
    batch = trajectory_batch(games, _LOADER["vocab"], "cpu", _LOADER["args"], privileged=privileged,
                             config=_LOADER["config"])
    return (*batch, [_slim_game(game) for game in games]) if keep_games else batch


def _delta_chunk(games, args, aux_teacher, keep_traj):
    groups = [group for game in games for group in delta_groups(game, args)]
    aux_groups = ([group for game in games for group in delta_groups(game, args, teacher=aux_teacher)]
                  if aux_teacher else [])
    # Trajectory games are encoded again by the trainer, so they keep their states.
    traj = [game for game in games if has_trajectory(game)] if keep_traj else []
    return traj, groups, aux_groups


def _delta_build(entries, aux_teacher, keep_traj):
    """Read one chunk of indexed games and cut its sibling groups (delta-ft; shuffling stays in the trainer)."""
    return _delta_chunk(load_indexed_games(entries), _LOADER["args"], aux_teacher, keep_traj)


def to_device(value, device):
    if torch.is_tensor(value):
        return value.to(device, non_blocking=True)
    if isinstance(value, dict):
        return {key: to_device(item, device) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(to_device(item, device) for item in value)
    return value


def raise_open_file_limit():
    """Lift the soft open-file limit to the hard one (POSIX). Every tensor a loader process sends back holds a file
    descriptor here until it is freed: 16 workers with two batches each ahead pass the usual 1024, the result cannot
    be received, and the pool reports only that "a child process terminated abruptly"."""
    try:
        import resource
    except ImportError:  # Windows has no such limit
        return
    _, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (hard, hard))
    except (ValueError, OSError):  # an unlimited hard limit above the kernel's own maximum
        pass


class BatchLoader:
    """Builds trajectory batches ahead of the training step in worker processes.

    Batches come back in order and equal what trajectory_batch builds inline (encoding uses no randomness).
    workers=0 builds them inline. outcome_keys maps an index entry to its rule-label key.
    """

    def __init__(self, vocab, args, config, workers, *, outcomes=None, outcome_keys=None, privileged=False,
                 keep_games=False):
        self.vocab, self.args, self.config = vocab, args, config
        self.outcomes, self.outcome_keys = outcomes, outcome_keys
        self.privileged, self.keep_games = privileged, keep_games
        self.workers, self.pool = workers, None
        if workers > 0:
            from concurrent.futures import ProcessPoolExecutor
            import multiprocessing
            raise_open_file_limit()  # before the workers start: they inherit it
            self.pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn"),
                                            initializer=_loader_init, initargs=(vocab, args, config))

    def _labels(self, group):
        if not self.outcomes:
            return None
        if self.outcome_keys is None:
            return self.outcomes
        keys = (self.outcome_keys.get(entry) for entry in group)
        return {key: self.outcomes[key] for key in keys if key in self.outcomes}

    def map(self, function, calls):
        """Yield function(*call) for each call in order, computed ahead in the worker processes."""
        from concurrent.futures.process import BrokenProcessPool
        calls = list(calls)
        ahead = deque()
        position = 0
        while position < len(calls) or ahead:
            while position < len(calls) and len(ahead) < 2 * self.workers:
                try:
                    ahead.append(self.pool.submit(function, *calls[position]))
                except BrokenProcessPool:
                    # submit() does not say why the pool broke; the calls that were waiting carry the cause.
                    for future in ahead:
                        future.result()
                    raise
                position += 1
            yield ahead.popleft().result()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.close(failed=exc_type is not None)

    def __call__(self, groups, device, *, privileged=None, keep_games=None):
        privileged = self.privileged if privileged is None else privileged
        keep_games = self.keep_games if keep_games is None else keep_games
        groups = list(groups)
        if self.pool is None:
            for group in groups:
                games = load_indexed_games(group)
                if self.outcomes is not None:
                    games = attach_outcomes(games, self.outcomes)
                batch = trajectory_batch(games, self.vocab, device, self.args, privileged=privileged,
                                         config=self.config)
                yield (*batch, games) if keep_games else batch
            return
        calls = ((group, self._labels(group), privileged, keep_games) for group in groups)
        for result in self.map(_loader_build, calls):
            if keep_games:
                *batch, games = result
                yield (*to_device(tuple(batch), device), games)
            else:
                yield to_device(result, device)

    def delta_chunks(self, chunks, aux_teacher, keep_traj):
        """(trajectory games, groups, aux_groups) per chunk of indexed games, for delta-ft."""
        chunks = list(chunks)
        if self.pool is None:
            for entries in chunks:
                yield _delta_chunk(load_indexed_games(entries), self.args, aux_teacher, keep_traj)
            return
        yield from self.map(_delta_build, ((entries, aux_teacher, keep_traj) for entries in chunks))

    def close(self, failed=False):
        if self.pool is not None:
            if failed:
                # A worker that dies abruptly can leave the task queue's lock held, and shutdown(wait=True) then
                # waits forever on the remaining workers. Stop the workers so the exception reaches the caller.
                for process in list((self.pool._processes or {}).values()):
                    process.kill()
                self.pool.shutdown(wait=False, cancel_futures=True)
            else:
                self.pool.shutdown(cancel_futures=True)
            self.pool = None


def autocast(args):
    return torch.autocast(torch.device(args.device).type, dtype=torch.bfloat16, enabled=args.bf16)


def train_bc(args):
    if getattr(args, "init", None):
        if args.config or args.omniscient_critic is not None:
            raise ValueError("BC --init uses the architecture from the checkpoint")
        model, vocab = load_checkpoint(args.init, args.device, eot_mask_version=args.eot_mask_version,
                                       mask_eot_dead_features=args.mask_eot_dead_features or None)
        config = model.config
    else:
        vocab, semantic = load_semantic(args.embeddings)
        settings = json.loads(args.config.read_text()) if args.config else {}
        settings.setdefault("sem_dim", semantic.shape[1])
        if args.omniscient_critic is not None:
            settings["use_omniscient_critic"] = args.omniscient_critic
        eot_mask_version = getattr(args, "eot_mask_version", None)
        if eot_mask_version is not None:
            settings["eot_mask_version"] = eot_mask_version
        if getattr(args, "mask_eot_dead_features", None) or eot_mask_version in (2, 3):
            settings["mask_eot_dead_features"] = True
        config = model_config(settings)
        model = AutoStoneNet(len(vocab) + 1, config, semantic).to(args.device)
    train, val = [], []
    for game in read_games(args.expert_dirs):
        (val if game["Seed"] % 20 == 0 else train).append(game)
    if not train or not val or not any(game.get("EotSamples") for game in train):
        raise ValueError("BC requires training and Seed % 20 == 0 holdout games with EotSamples")
    set_dense_stats(model, train)
    offsets = compute_hierarchical_matchup_offsets(train) if args.use_matchup_offset else None
    privileged = model.priv_critic is not None
    train = [encode_trajectory(game, vocab, args, offsets, privileged, config) for game in train]
    val = [encode_trajectory(game, vocab, args, offsets, config=config) for game in val]
    decay = ("value_head.", "value_menu.", "card_delta.")
    optimizer = torch.optim.AdamW([
        {"params": [p for name, p in model.named_parameters() if not name.startswith(decay)]},
        {"params": [p for name, p in model.named_parameters() if name.startswith(decay)], "weight_decay": 0.05},
    ], lr=args.lr, weight_decay=args.wd)
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=0.1 * args.lr)
    history = []
    best = math.inf
    rng = random.Random(args.seed)
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train)
        model.train()
        losses, delta_losses = [], []
        for group in batches(train, args.batch_games):
            inputs, targets = pack_trajectories(group, args.device, privileged, config)
            use_delta = model.delta_head is not None and args.delta_aux_weight > 0 and len(targets["delta_rows"]) > 0
            with autocast(args):
                hand_weight = getattr(args, "hand_aux_weight", 0.05) if config.hand_prediction else 0.
                output = model.forward_game_trajectory(*inputs, privileged=privileged, return_aux=use_delta,
                                                       predict_hand=bool(hand_weight))
            loss = output["value_logit"].sum() * 0
            if len(targets["policy_rows"]):
                loss = loss + bc_policy(output, inputs[0], targets, args)[2].mean()
            if use_delta:
                delta_loss = delta_aux_loss(output, targets)
                delta_losses.append(delta_loss.detach().item())
                loss = loss + args.delta_aux_weight * delta_loss
            vf = F.binary_cross_entropy_with_logits(output["value_logit"] + targets["offsets"],
                                                    targets["outcome"], reduction="none")
            loss = loss + weighted_mean(vf + args.aux_weight * auxiliary_loss(output, targets), targets["weights"])
            private = targets["private_rows"]
            if len(private):
                loss = loss + args.priv_vf_weight * F.binary_cross_entropy_with_logits(
                    output["priv_value_logit"][private], targets["outcome"][private])
            if hand_weight:
                loss = loss + hand_weight * hand_aux_loss(model, output, targets)
            losses.append(optimize(model, optimizer, loss))
        lr_scheduler.step()
        metrics = dict(epoch=epoch, train_loss=float(np.mean(losses)), **validate_bc(model, val, args))
        if delta_losses:
            metrics["train_delta_loss"] = float(np.mean(delta_losses))
        history.append(metrics)
        if metrics["joint_score"] < best:
            best = metrics["joint_score"]
            best_epoch = epoch
            save_checkpoint(args.out / "best.pt", model, vocab, epoch=epoch)
        summary = dict(train_games=len(train), val_games=len(val), best_epoch=best_epoch,
                       **history[best_epoch - 1], epochs=history)
        (args.out / "bc-summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        print(json.dumps(metrics, allow_nan=False), flush=True)


class UpdateProfile:
    """AUTOSTONE_UPDATE_PROFILE=1: seconds per section of the PPO update, each boundary after a CUDA sync (the syncs
    slow the update a little). mark(name) charges the time since the previous mark to name."""
    enabled = os.environ.get("AUTOSTONE_UPDATE_PROFILE") == "1"

    def __init__(self):
        self.totals, self.counts, self.last = defaultdict(float), defaultdict(int), None

    def start(self):
        if self.enabled:
            self.totals.clear()
            self.counts.clear()
            self.last = self._now()

    def _now(self):
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        return time.perf_counter()

    def count(self, name, value):
        if self.enabled:
            self.counts[name] += value

    def mark(self, name):
        if self.enabled and self.last is not None:
            now = self._now()
            self.totals[name] += now - self.last
            self.last = now

    def report(self):
        if not self.enabled:
            return None
        report = {name: round(value, 2) for name, value in self.totals.items()}
        for field in ("tok", "act"):
            if self.counts[f"{field}_padded"]:
                report[f"{field}_fill"] = round(self.counts[f"{field}_valid"] / self.counts[f"{field}_padded"], 4)
        report.update({name: value for name, value in self.counts.items() if not name.endswith(("_valid", "_padded"))})
        return report


UPROF = UpdateProfile()


def finish_optimizer_step(model, optimizer, device):
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    if sys.platform == "win32" and device.type == "cuda" and torch.cuda.memory_reserved(device) > 2 * 1024**3:
        torch.cuda.empty_cache()


def optimize(model, optimizer, loss, part=0, parts=0, team=None):
    """Backward and step. In accumulated_update only the last part steps, on the sum of all parts' gradients."""
    if part == 0:
        optimizer.zero_grad(set_to_none=True)
    loss.backward()
    UPROF.mark("backward")
    if part + 1 < parts:
        return loss.detach().item()
    if team and parts:
        team.average_gradients(model)  # The parts ran on the bare model, without DDP's own reduction.
    finish_optimizer_step(model, optimizer, loss.device)
    UPROF.mark("optimizer_step")
    return loss.detach().item()


def worker_command(args, mode, **options):
    return [str(args.dotnet), str(args.worker.resolve()), mode, *(f"{key}={value}" for key, value in options.items())]


def run_worker(command, timeout=3600):
    result = subprocess.run(command, cwd=EXP, capture_output=True, text=True, encoding="utf-8",
                            errors="replace", timeout=timeout)
    if result.stderr:
        print(result.stderr, file=sys.stderr, end="")
    if result.returncode:
        raise RuntimeError(f"{command[2]} exited with {result.returncode}\n{result.stdout}\n{result.stderr}")
    for line in reversed(result.stdout.splitlines()):
        if line.startswith("{"):
            stats = json.loads(line)
            decks = parse_worker_decks(result.stdout)
            if decks is not None:
                stats["decks"] = decks
            return stats
    raise RuntimeError(f"{command[2]} did not report JSON metrics\n{result.stdout}")


@contextmanager
def gpu_server(args, ckpt0, ckpt1=None):
    """Start the inference server and yield its port. With args.inference_servers above 1, start that many
    server processes on the same device (each has its own GIL) and yield an autostone_gpu_server.ServerPorts:
    the first port, with .all listing them; build C# specs with gpu_spec and send reloads with control_all."""
    from autostone_gpu_server import ServerPorts

    count = getattr(args, "inference_servers", 1) or 1
    command = [sys.executable, "-u", str(EXP / "autostone_gpu_server.py"),
               "--device", args.device, "--ckpt0", str(ckpt0.resolve())]
    if ckpt1 is not None:
        command.extend(("--ckpt1", str(ckpt1.resolve())))
    if args.bf16:
        command.append("--bf16")
    if args.compile:
        command.append("--compile")
    if getattr(args, "single_copy_pack", False):
        command.append("--single-copy-pack")
    if getattr(args, "mask_eot_dead_features", None):
        command.append("--mask-eot-dead-features")
    if getattr(args, "eot_mask_version", None) is not None:
        command.extend(("--eot-mask-version", str(args.eot_mask_version)))
    command.extend(getattr(args, "server_flags", ()))  # e.g. --profile from exp/profile_sampling.py
    with ExitStack() as stack:
        # Start every process first so that they load the checkpoints in parallel; --port names the first one.
        waits = [stack.enter_context(_server_process(command + ["--port", str(args.port if index == 0 else 0)]))
                 for index in range(count)]
        ports = [wait() for wait in waits]
        yield ports[0] if count == 1 else ServerPorts(ports)


@contextmanager
def _server_process(command):
    """One autostone_gpu_server process; yields a function that waits for its READY port."""
    from autostone_gpu_server import control_rpc

    with subprocess.Popen(command, cwd=EXP, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8", errors="replace") as process:
        messages = Queue()

        def read_output():
            for line in process.stdout:
                if line.startswith("READY "):
                    messages.put(int(line.split()[1]))
                else:
                    print(line, file=sys.stderr, end="")
            messages.put(None)

        reader = Thread(target=read_output, daemon=True)
        reader.start()
        port = None

        def wait():
            nonlocal port
            try:
                port = messages.get(timeout=120)
            except Empty as error:
                raise RuntimeError("AutoStone GPU server startup timed out") from error
            if port is None:
                raise RuntimeError(f"AutoStone GPU server exited during startup ({process.poll()})")
            return port

        try:
            yield wait
        finally:
            if port is not None and process.poll() is None:
                try:
                    control_rpc(port, "shutdown")
                    process.wait(timeout=10)
                except (OSError, RuntimeError, subprocess.TimeoutExpired):
                    pass
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            reader.join(timeout=5)


def grouped_advantages(games, group_k):
    groups = defaultdict(list)
    for i, game in enumerate(games):
        groups[(game["Seed"], game["Seat"])].append(i)
    result = np.zeros(len(games), dtype=np.float32)
    deviations = []
    for indices in groups.values():
        if group_k < 2 or len(indices) < 2:
            continue
        rewards = np.array([outcome(games[i], games[i]["Seat"]) for i in indices])
        std = float(rewards.std())
        result[indices] = (rewards - rewards.mean()) / max(std, 0.25)
        deviations.append(std)
    return result, deviations


def turn_gae(steps, baselines, final_reward, lam_turn, pbrs_coef):
    rewards = np.zeros(len(steps), dtype=np.float32)
    rewards[-1] = final_reward
    boundaries = [step["Actions"][step["ChosenIdx"]]["ActionType"] == END_TURN for step in steps]
    if pbrs_coef:
        potential = 0.0
        for i, step in enumerate(steps):
            if boundaries[i] and step.get("PbrsEotValue") is not None:
                logit = max(-20.0, min(20.0, float(step["PbrsEotValue"])))
                new_potential = 1.0 / (1.0 + math.exp(-logit))
                rewards[i] += pbrs_coef * (new_potential - potential)
                potential = new_potential
        rewards[-1] -= pbrs_coef * potential
    next_value = running = 0.0
    advantages = np.zeros_like(rewards)
    for i in reversed(range(len(steps))):
        delta = rewards[i] + next_value - baselines[i]
        running = delta + (lam_turn if boundaries[i] else 1.0) * running
        advantages[i] = running
        next_value = baselines[i]
    return advantages


def decision_gae(baselines, final_reward, gamma, lam):
    """Standard GAE over one seat's decisions; the only reward is the final outcome, and the state after the last
    decision is terminal (value 0)."""
    advantages = np.zeros(len(baselines), dtype=np.float32)
    running, next_value = 0.0, 0.0
    for i in reversed(range(len(baselines))):
        reward = final_reward if i == len(baselines) - 1 else 0.0
        delta = reward + gamma * next_value - baselines[i]
        running = delta + gamma * lam * running
        advantages[i] = running
        next_value = baselines[i]
    return advantages


def value_phase(model, args, team, optimizer, iteration, rng, games, encoded, call):
    """--value-phase N: after the round's normal update, N more passes over whole games that train the value head alone, on the
    trunk as the update left it. Every other parameter is frozen, so the policy stays exactly as it is."""
    flags = [(param, param.requires_grad) for param in model.parameters()]
    for name, param in model.named_parameters():
        param.requires_grad_(param.requires_grad and name.startswith(("value_head.", "value_menu.")))
    losses = []
    try:
        for epoch in range(args.value_phase):
            own = []
            step_rng = minibatch_rng(args, iteration, 1000 + epoch, rng, team)
            for parts in decision_minibatches(games, encoded, args.batch_decisions, step_rng, team, True):
                calls = [call(piece) for piece in split_rows(parts, max(1, getattr(args, "accumulate", 1)))]
                own.append(accumulated_update([lambda k, n, one=one: one(piece=k, pieces=n) for one in calls],
                                              args.adv_norm, team))
            if team:
                team.reduce_epoch(own)
            losses.append(float(np.mean([u["vf_loss"] for u in own])))
    finally:
        for param, flag in flags:
            param.requires_grad_(flag)
        optimizer.zero_grad(set_to_none=True)
    return {f"value_phase_loss{k + 1}": loss for k, loss in enumerate(losses)}


def turn_scale_advantages(steps, baselines, final_reward, lam):
    """GAE whose decay counts the seat's turns, not its decisions: lambda 1 inside a turn, lam into the next one (--turn-gae)."""
    advantages = np.zeros(len(steps), dtype=np.float32)
    running, next_value = 0.0, final_reward  # the outcome stands behind the last decision
    for i in reversed(range(len(steps))):
        crosses = i + 1 < len(steps) and steps[i + 1]["Turn"] != steps[i]["Turn"]
        running = next_value - baselines[i] + (lam if crosses else 1.0) * running
        advantages[i], next_value = running, baselines[i]
    return advantages


def apply_eot_td_targets(fair, games, eot_rows, old_values, args):
    by_game_seat = defaultdict(list)
    for row, game_index, sample_index in eot_rows:
        sample = games[game_index]["EotSamples"][sample_index]
        by_game_seat[game_index, sample["Seat"]].append((row, sample))
    rows, eot_targets = [], []
    for (game_index, seat), entries in by_game_seat.items():
        reward = outcome(games[game_index], seat)
        td = reward
        for row, _ in sorted(entries, key=lambda entry: (entry[1]["Turn"], entry[1]["EventCursor"]),
                             reverse=True):
            rows.append(row)
            eot_targets.append((1 - args.td_weight) * reward + args.td_weight * td)
            td = (1 - args.lam_turn) * old_values[row] + args.lam_turn * td
    fair[rows] = fair.new_tensor(eot_targets).clamp(0, 1)


def apply_ppo_state_targets(fair, games, targets, decisions, args):
    """Lambda returns for the value-only rows (end of turn, turn 0), bootstrapped from the seat's next decision:
    G = gamma * ((1 - lambda) * V(next) + lambda * G(next)); the final outcome when the seat has no later decision."""
    rows, values = [], []
    for key, rows_key in (("EotSamples", "eot_rows"), ("Turn0Samples", "turn0_rows")):
        for row, game_index, sample_index in targets.get(rows_key, ()):
            sample = games[game_index][key][sample_index]
            seat = sample["Seat"]
            reward = outcome(games[game_index], seat)
            steps, base, returns = decisions.get((game_index, seat), ((), (), ()))
            later = next((j for j, step in enumerate(steps) if key == "Turn0Samples"
                          or (step["Turn"], step["EventCursor"]) >= (sample["Turn"], sample["EventCursor"])), None)
            value = reward if later is None else args.gamma * (
                (1 - args.gae_lambda) * base[later] + args.gae_lambda * returns[later])
            rows.append(row)
            values.append((1 - args.td_weight) * reward + args.td_weight * value)
    if rows:
        fair[rows] = fair.new_tensor(values).clamp(0, 1)


def prepare_online_targets(games, targets, args, group_adv, private_values, rollout_value_logits=None):
    is_exit = getattr(args, "mode", "grpo") == "exit"
    fair = targets["outcome"].clone()
    policy = np.zeros(len(fair), dtype=np.float32)
    by_game_seat = defaultdict(list)
    ppo_decisions = {}
    for row, game_index, step_index in targets["step_rows"]:
        step = games[game_index]["Steps"][step_index]
        by_game_seat[game_index, step["Seat"]].append((row, step))
    for (game_index, seat), entries in by_game_seat.items():
        game = games[game_index]
        rows, steps = zip(*entries)
        reward = outcome(game, seat)
        base = np.array([0.5 if step.get("OldValueProb") is None else step["OldValueProb"]
                         for step in steps], dtype=np.float32)
        baseline = np.array([private_values.get(row, value) for row, value in zip(rows, base)], dtype=np.float32)
        if args.mode == "ppo":
            # Value target: the GAE (lambda) return under the sampling model's values; policy: plain GAE.
            returns = decision_gae(base, reward, args.gamma, args.gae_lambda) + base
            ppo_decisions[game_index, seat] = (steps, base, returns)
            fair[list(rows)] = torch.as_tensor((1 - args.td_weight) * reward + args.td_weight * returns,
                                             device=args.device).clamp(0, 1)
            recorded = [i for i, step in enumerate(steps) if step.get("OldLogProb") is not None]
            if recorded:
                gae = decision_gae(baseline, reward, args.gamma, args.gae_lambda)
                if getattr(args, "turn_gae", 0):  # plays only; the value targets above and the mulligan stay as they are
                    gae = np.where([is_mulligan_step(step) for step in steps], gae,
                                   turn_scale_advantages(steps, baseline, reward, args.turn_gae))
                policy[[rows[i] for i in recorded]] = gae[recorded]
            continue
        unshaped = turn_gae(steps, base, reward, args.lam_turn, 0.0) + base
        fair[list(rows)] = torch.as_tensor((1 - args.td_weight) * reward + args.td_weight * unshaped,
                                         device=args.device).clamp(0, 1)
        recorded = [i for i, step in enumerate(steps) if step.get("OldLogProb") is not None]
        if recorded and not is_exit:
            paired_adv = group_adv[game_index] if seat == game["Seat"] else -group_adv[game_index]
            shaped = turn_gae(
                steps, baseline, reward, args.lam_turn, args.pbrs_coef)
            policy[[rows[i] for i in recorded]] = paired_adv + args.gae_weight * shaped[recorded]
    if args.mode == "ppo":
        apply_ppo_state_targets(fair, games, targets, ppo_decisions, args)
    if is_exit and rollout_value_logits is not None and targets["eot_rows"]:
        old_values = rollout_value_logits.detach().float().sigmoid().tolist()
        apply_eot_td_targets(fair, games, targets["eot_rows"], old_values, args)
    return fair, torch.from_numpy(policy).to(args.device)


def schedule(start, end, fraction):
    return end + (start - end) * (1 + math.cos(math.pi * fraction)) / 2


def lr_fraction(args, iteration):
    """Position of a round in the cosine of the learning rate: 0 in round --lr-first-iter, 1 in round --total-iters."""
    first = getattr(args, "lr_first_iter", 1)
    return max(0, iteration - first) / max(1, args.total_iters - first)


def read_lr_plan(text):
    """--lr-plan "802:2.5e-5 806:1e-4:linear 831:2.5e-5": [(round, rate, linear)], rounds rising."""
    plan = [(int(part[0]), float(part[1]), part[2:] == ["linear"]) for part in (item.split(":") for item in text.replace(",", " ").split())]
    if not plan or any(rate <= 0 for _, rate, _ in plan) or any(a[0] >= b[0] for a, b in zip(plan, plan[1:])):
        raise ValueError(f"Expected rising rounds and positive rates: {text}")
    return plan


def round_lr(args, iteration):
    """(learning rate of a round, the one the slot head's multiple applies to, the same for the table of enemy archetypes). Without --lr-plan all are the
    one cosine. With it the rate goes from point to point (cosine, or linear to a point marked so); the slot head is not raised above --lr times its
    multiple, but falls with the trunk below --lr; the table stays at --lr times its multiple."""
    if not getattr(args, "lr_plan", None):
        lr = schedule(args.lr, args.lr * args.lr_min_frac, lr_fraction(args, iteration))
        return lr, lr, lr
    plan = read_lr_plan(args.lr_plan)
    lr = plan[0][1] if iteration <= plan[0][0] else plan[-1][1]
    for (first, start, _), (last, end, linear) in zip(plan, plan[1:]):
        if first <= iteration <= last:
            part = (iteration - first) / (last - first)
            lr = start + (end - start) * part if linear else schedule(start, end, part)
    return lr, min(lr, args.lr), args.lr


def bc_anchor_weight(args, iteration, fraction):
    if args.anchor_mode == "self":
        return 0.0
    if args.anchor_mode == "decay":
        if iteration >= args.kl_bc_zero_iter:
            return 0.0
        return args.kl_bc_start * (args.kl_bc_zero_iter - iteration) / (args.kl_bc_zero_iter - 1)
    return schedule(args.kl_bc_start, args.kl_bc_end, fraction)


def split_own_games(games, *, by_seed=False):
    if by_seed or len(games) >= 20:
        train = [game for game in games if game["Seed"] % 10]
        val = [game for game in games if game["Seed"] % 10 == 0]
        if by_seed or all(any(game.get("EotSamples") for game in group) for group in (train, val)):
            return train, val
    return games, []


@torch.no_grad()
def collector_rollout_outputs(group, prior_keys, prior_models, inputs, targets, vocab, args, config):
    by_prior = defaultdict(list)
    for game_index, prior_key in enumerate(prior_keys):
        by_prior[prior_key].append(game_index)
    with autocast(args):
        if len(by_prior) == 1:
            prior = prior_models[prior_keys[0]]
            if prior.config == config:
                return prior.forward_game_trajectory(*inputs)

        offsets = targets["row_offsets"]
        mask = inputs[0]["act_mask"]
        values = torch.zeros(offsets[-1], device=mask.device, dtype=torch.float32)
        policy = torch.full(mask.shape, -torch.inf, device=mask.device, dtype=torch.float32)
        for prior_key, indices in by_prior.items():
            indices = [i for i in indices if offsets[i] != offsets[i + 1]]
            if not indices:
                continue
            prior = prior_models[prior_key]
            sub_inputs, sub_targets = trajectory_batch([group[i] for i in indices], vocab, args.device,
                                                       args, config=prior.config)
            sub = prior.forward_game_trajectory(*sub_inputs)
            sub_offsets = sub_targets["row_offsets"]
            for j, i in enumerate(indices):
                dest = slice(offsets[i], offsets[i + 1])
                src = slice(sub_offsets[j], sub_offsets[j + 1])
                values[dest] = sub["value_logit"][src]
                policy[dest, :sub["policy_logits"].shape[1]] = sub["policy_logits"][src]
    return {"value_logit": values, "policy_logits": policy}


@torch.no_grad()
def validate_own_games(model, rollout_policy, games, vocab, args, *, prior_models=None, init_policy=None):
    if games:
        model.eval()
    if init_policy is None:
        init_policy = rollout_policy
    delta_enabled = getattr(args, "delta_w_adv", 0.0) > 0
    aux_teacher = delta_aux_teacher(args)
    measure_siblings = model.delta_adv_head is not None and (delta_enabled or prior_models is not None)
    anchor_enabled = getattr(args, "value_anchor_weight", 0.0) > 0
    measure_anchor = anchor_enabled or measure_siblings
    labels, scores = [], []
    value_loss = policy_kl = 0.0
    turn0_labels, turn0_scores = [], []
    turn0_loss = 0.0
    policy_count = 0
    list_sum = list_weight_sum = top1 = pair_hits = pairs = group_count = 0
    aux_list_sum = aux_weight_sum = aux_hits = aux_pairs = 0
    anchor_sum = anchor_count = 0
    for items in batches(games, args.batch_games):
        group = items if prior_models is None else load_indexed_games(items)
        inputs, targets = trajectory_batch(group, vocab, args.device, args, config=model.config)
        with autocast(args):
            output = model.forward_game_trajectory(*inputs)
        is_eot = targets["kind"] == 1
        eot_values = output["value_logit"][is_eot]
        eot_outcomes = targets["outcome"][is_eot]
        value_loss += F.binary_cross_entropy_with_logits(eot_values, eot_outcomes, reduction="sum").item()
        labels.extend(eot_outcomes.tolist())
        scores.extend(eot_values.tolist())
        is_turn0 = targets["kind"] == 2
        turn0_values = output["value_logit"][is_turn0]
        turn0_outcomes = targets["outcome"][is_turn0]
        turn0_loss += F.binary_cross_entropy_with_logits(turn0_values, turn0_outcomes, reduction="sum").item()
        turn0_labels.extend(turn0_outcomes.tolist())
        turn0_scores.extend(turn0_values.tolist())
        select = targets["has_search_q"]
        rows = targets["policy_rows"][select]
        reference = output if model is init_policy else None
        if len(rows):
            if prior_models is not None:
                prior_keys = [entry.prior_key for entry in items]
                rollout = (output if all(prior_models[key] is model for key in prior_keys) else
                           collector_rollout_outputs(group, prior_keys, prior_models, inputs, targets,
                                                     vocab, args, model.config))
                if measure_anchor and all(prior_models[key] is init_policy for key in prior_keys):
                    reference = rollout
            else:
                with autocast(args):
                    rollout = (output if model is rollout_policy else rollout_policy.forward_game_trajectory(
                        *reference_trajectory_inputs(rollout_policy, model.config, inputs, group, vocab, args)))
                if rollout_policy is init_policy:
                    reference = rollout
            target = search_policy_target(rollout, inputs[0], targets, select, args)
            logp = policy_log_probs(output["policy_logits"][rows], inputs[0]["act_mask"][rows])
            policy_kl += (torch.xlogy(target, target) - target * logp).sum().item()
            policy_count += len(rows)
        if measure_anchor:
            if reference is None:
                with autocast(args):
                    reference = init_policy.forward_game_trajectory(
                        *reference_trajectory_inputs(init_policy, model.config, inputs, group, vocab, args))
            value = output["value_logit"].float()
            anchor_sum += F.mse_loss(value, reference["value_logit"].float(), reduction="sum").item()
            anchor_count += value.numel()
        if measure_siblings:
            groups = [sibling for game in group for sibling in delta_groups(game, args)]
            for chunk in batches(groups, args.delta_max_groups_per_step):
                list_loss, top, hits, count = delta_sibling_loss(model, chunk, vocab, args, metrics=True)
                chunk_weight = sum(g.weight for g in chunk)
                list_sum += chunk_weight * list_loss.item()
                list_weight_sum += chunk_weight
                top1 += top
                pair_hits += hits
                pairs += count
                group_count += len(chunk)
        if aux_teacher:
            groups = [sibling for game in group for sibling in delta_groups(game, args, teacher=aux_teacher)]
            for chunk in batches(groups, args.delta_max_groups_per_step):
                aux_loss, _, hits, count = delta_sibling_loss(model, chunk, vocab, args, metrics=True,
                                                             teacher_tau=args.delta_aux_tau)
                chunk_weight = sum(g.weight for g in chunk)
                aux_list_sum += chunk_weight * aux_loss.item()
                aux_weight_sum += chunk_weight
                aux_hits += hits
                aux_pairs += count
    metrics = dict(val_eot_vf=value_loss / len(labels) if labels else None,
                   val_eot_auc=binary_auc(labels, scores) if labels else None,
                   val_turn0_vf=turn0_loss / len(turn0_labels) if turn0_labels else None,
                   val_turn0_auc=binary_auc(turn0_labels, turn0_scores) if turn0_labels else None,
                   val_policy_kl=policy_kl / policy_count if policy_count else None)
    if delta_enabled or group_count:
        metrics.update(val_list_loss=list_sum / list_weight_sum if list_weight_sum else None,
                       val_top1_acc=top1 / group_count if group_count else None,
                       val_pair_acc=pair_hits / pairs if pairs else None)
    if delta_enabled or group_count or anchor_enabled:
        metrics["val_value_anchor_mse"] = anchor_sum / anchor_count if anchor_count else None
    if aux_teacher:
        metrics.update(delta_aux_validation_metrics(args, metrics.get("val_list_loss"), aux_list_sum,
                                                    aux_weight_sum, aux_hits, aux_pairs))
    return metrics


def teach_loss(logp, mask, targets, select):
    """--teach-share: KL(target || policy) of the decisions a search labelled while sampling, summed and divided by ALL
    policy rows of the step (so that parts and ranks add up), and the share of labelled rows. The target's log weights
    are complete in search_q (AutoStoneTeacher.cs: log policy at sampling time + searched win probability / tau)."""
    labelled = targets["has_search_q"][select]
    if not labelled.any():
        return logp.new_zeros(()), 0.0
    weights = targets["search_q"][select][labelled].float()
    allowed, logp = mask[labelled], logp[labelled]
    target = weights[:, :mask.shape[1]].masked_fill(~allowed, -torch.inf).log_softmax(-1).masked_fill(~allowed, 0)
    kl = (target.exp() * allowed * (target - logp)).sum()
    return kl / len(select), float(labelled.sum()) / len(select)


def search_policy_target(rollout_output, batch, targets, select, args):
    rows = targets["policy_rows"][select]
    return completed_q_target(rollout_output["policy_logits"][rows], batch["act_mask"][rows],
                              targets["search_q"][select], targets["search_visits"][select],
                              targets["root_v_logit"][select], args.gumbel_cvisit, args.gumbel_cscale,
                              args.q_norm, args.q_norm_eps)


@torch.no_grad()
def dry_run_target_kl(entries, prior_models, vocab, args, config):
    kls = []
    for items in batches(entries, args.batch_games):
        group = load_indexed_games(items)
        inputs, targets = trajectory_batch(group, vocab, args.device, args, config=config)
        select = targets["has_search_q"]
        rows = targets["policy_rows"][select]
        if not len(rows):
            continue
        output = collector_rollout_outputs(group, [entry.prior_key for entry in items], prior_models,
                                           inputs, targets, vocab, args, config)
        target = search_policy_target(output, inputs[0], targets, select, args)
        logp = policy_log_probs(output["policy_logits"][rows], inputs[0]["act_mask"][rows])
        kls.extend((torch.xlogy(target, target) - target * logp).sum(-1).tolist())
    return dict(games=len(entries), steps=len(kls), q_norm=args.q_norm, q_norm_eps=args.q_norm_eps,
                gumbel_cvisit=args.gumbel_cvisit, gumbel_cscale=args.gumbel_cscale,
                target_kl_mean=float(np.mean(kls)) if kls else None,
                target_kl_median=float(np.median(kls)) if kls else None,
                target_kl_p90=float(np.percentile(kls, 90)) if kls else None)


def reverse_policy_kl(logp, anchor_logp, mask):
    return (logp.exp() * mask * (logp - anchor_logp)).sum(-1).mean()


def _online_update_steps(model, anchor, rollout_policy, optimizer, group, vocab, args, group_adv, kl_weight,
                  bc_weight, expert_game, *, prior_keys=None, prior_models=None, init_policy=None, epochs=None,
                  value_only=False, encoded=None, team=None, learner=None, fixed_targets=None, packed=None,
                  piece=0, pieces=0, only=None):
    """encoded: encode_games(group) made with this model's privileged flag and config, to skip re-encoding.
    fixed_targets: (value target, advantage) per packed row, precomputed from whole games (ppo_row_targets), for
    minibatches that hold only some rows of each game (decision-level shuffle).
    only: "value" / "policy", this part's rows count for those losses only (split_minibatches); needs pieces.
    A generator that stops once, before the first forward pass: it yields this part's (advantages of the policy rows,
    value weight, teacher rows, privileged rows) and is sent (normalized advantages, loss scales, mean, std). Returns
    the metrics. See online_update, and accumulated_update for piece / pieces."""
    scaled = team or pieces  # pieces == 0: the whole step at once, not called by accumulated_update
    privileged = model.priv_critic is not None and args.omniscient_critic is not False
    inputs, targets = (packed if packed is not None else
                       pack_trajectories(encoded, args.device, privileged, model.config) if encoded is not None
                       else trajectory_batch(group, vocab, args.device, args, privileged=privileged,
                                             config=model.config))
    UPROF.mark("pack_to_gpu")
    if UPROF.enabled:
        for field, mask in (("tok", "tok_mask"), ("act", "act_mask")):
            UPROF.count(f"{field}_valid", int(inputs[0][mask].sum()))
            UPROF.count(f"{field}_padded", inputs[0][mask].numel())
    if args.mode == "ppo":
        # Every value row (decision, end of turn, turn 0) counts the same.
        targets["weights"] = torch.ones_like(targets["weights"])
    horizon_weight = getattr(args, "horizon_aux_weight", 0.) if args.mode == "ppo" and not value_only else 0.
    policy_part = only == "policy"
    if horizon_weight and not policy_part:
        horizon_y = horizon_targets(group, targets, model.config.horizon_gammas)
    batch = inputs[0]
    model.eval()  # Match the sampling model's dropout-free probabilities.
    policy_proposals = {row: (group[g], group[g]["Steps"][i]) for row, g, i in targets["step_rows"]}
    private_rows = targets["private_rows"][:0] if policy_part else targets["private_rows"]
    is_exit = args.mode == "exit"
    delta_weight = getattr(args, "delta_w_adv", 0.0) if is_exit else 0.0
    value_anchor_weight = getattr(args, "value_anchor_weight", 0.0) if is_exit else 0.0
    vf_weight = getattr(args, "exit_vf_weight", 1.0) if is_exit else getattr(args, "vf_coef", 1.0)
    v_mono_weight = getattr(args, "v_mono_weight", 0.0) if is_exit else 0.0
    v_mono_margin = getattr(args, "v_mono_margin", 0.010)
    v_mono_max_rows = getattr(args, "v_mono_max_rows", 32)
    sibling_groups = [sibling for game in group for sibling in delta_groups(game, args)] if delta_weight else []
    aux_teacher = delta_aux_teacher(args) if is_exit else None
    aux_groups = [sibling for game in group for sibling in delta_groups(game, args, teacher=aux_teacher)] if aux_teacher else []
    if init_policy is None:
        init_policy = rollout_policy
    search_flags = targets["has_search_q"].tolist() if is_exit else [False] * len(targets["policy_rows"])
    eligible = []
    searched = []
    policy_indices = targets["policy_rows"].tolist()
    for output_idx, (row, has_search_q) in enumerate(zip(policy_indices, search_flags)):
        game, step = policy_proposals[row]
        if has_search_q or (step.get("OldLogProb") is not None and (not is_exit or game["Winner"] == step["Seat"])):
            eligible.append(output_idx)
            searched.append(has_search_q)
    # No PPO ratios, entropy or KL reference forwards on the value half. Mulligan
    # teachers are separate from eligible decisions and still train here.
    zero_policy = only == "value" and bool(eligible)
    if zero_policy:
        eligible, searched = [], []
    select = torch.as_tensor(eligible, dtype=torch.long, device=args.device)
    rows, chosen = targets["policy_rows"][select], targets["chosen"][select]
    mask = batch["act_mask"][rows]
    search_idx = [i for i, has_q in enumerate(searched) if has_q]
    legacy_idx = [i for i, has_q in enumerate(searched) if not has_q]
    proposals = [policy_proposals[policy_indices[i]] for i in eligible]
    # Mulligan distillation: per-card steps recorded from the value mulligan (mull_record=1, no OldLogProb).
    mull_teacher = [i for i, row in enumerate(policy_indices)
                    if policy_proposals[row][1].get("OldLogProb") is None and is_mulligan_step(policy_proposals[row][1])]
    mull_weight = getattr(args, "mull_distill_weight", 0.0) if mull_teacher else 0.0
    mull_select = torch.as_tensor(mull_teacher, dtype=torch.long, device=args.device)

    def reference_forward(reference, use_private=False):
        ref_inputs = reference_trajectory_inputs(reference, model.config, inputs, group, vocab, args,
                                                 privileged=privileged)
        return reference.forward_game_trajectory(*ref_inputs, privileged=use_private)

    use_eot_consist = (is_exit and getattr(args, "eot_hist_consist_coef", 0.0) > 0
                       and bool(targets["eot_rows"]))
    use_v_mono = is_exit and v_mono_weight > 0 and bool(targets["eot_rows"])
    if use_eot_consist or use_v_mono:
        eot_indices = torch.as_tensor([row for row, _, _ in targets["eot_rows"]],
                                      dtype=torch.long, device=args.device)
        eot_state, eot_history = eot_history_batch(inputs, targets, eot_indices)
        if use_eot_consist:
            eot_turns = (targets["state_turns"].index_select(0, eot_indices) - 1).clamp(0, 63)
            eot_history = mask_own_current_turn_actions(eot_history, eot_turns)

    UPROF.mark("python_index")
    with torch.no_grad(), autocast(args):
        if prior_models is None:
            rollout = (reference_forward(rollout_policy, not is_exit and len(private_rows) > 0)
                       if rollout_policy is not None and only != "value" else {})
            self_logits = rollout.get("policy_logits")
            rollout_policy_output = rollout
        else:
            rollout = collector_rollout_outputs(group, prior_keys, prior_models, inputs, targets,
                                                vocab, args, model.config)
            self_logits = None
            rollout_policy_output = None
            if ((len(rows) and (args.kl_self_weight or (kl_weight and anchor is rollout_policy)))
                    or (value_anchor_weight and init_policy is rollout_policy)):
                # Offline regularization stays fixed at the learner's initialization.
                rollout_policy_output = (rollout if all(prior_models[key] is rollout_policy for key in prior_keys)
                                         else reference_forward(rollout_policy))
                self_logits = rollout_policy_output["policy_logits"]
        anchor_logits = None
        if len(rows) and kl_weight:
            anchor_logits = (self_logits if anchor is rollout_policy
                             else reference_forward(anchor)["policy_logits"])
        anchor_value = None
        if value_anchor_weight:
            reference = (rollout_policy_output if init_policy is rollout_policy
                         else reference_forward(init_policy))
            anchor_value = reference["value_logit"].float()
            if use_eot_consist:
                if eot_mask_settings(init_policy.config) == eot_mask_settings(model.config):
                    ref_eot_state, ref_eot_history = eot_state, eot_history
                else:
                    ref_inputs = reference_trajectory_inputs(
                        init_policy, model.config, inputs, group, vocab, args, privileged=privileged)
                    ref_eot_state, ref_eot_history = eot_history_batch(ref_inputs, targets, eot_indices)
                    ref_eot_history = mask_own_current_turn_actions(ref_eot_history, eot_turns)
                init_eot_prev = init_policy({**ref_eot_state, **ref_eot_history})["value_logit"].float()
                anchor_value = anchor_value.clone()
                anchor_value[eot_indices] = init_eot_prev
    private = rollout.get("priv_value_logit")
    private_values = (dict(zip(private_rows.tolist(), private[private_rows].sigmoid().tolist()))
                      if private is not None else {})
    if fixed_targets is not None:
        fair_target, advantage = (torch.as_tensor(t, dtype=torch.float32, device=args.device) for t in fixed_targets)
    else:
        fair_target, advantage = prepare_online_targets(group, targets, args, group_adv, private_values,
                                                        rollout.get("value_logit"))

    def selected_log_probs(logits):
        logits = logits[rows]
        if search_idx and args.temperature != 1.0:
            # Keep legacy AWR at its sampling temperature in mixed batches.
            logits = logits.clone()
            logits[legacy_idx] /= args.temperature
            return policy_log_probs(logits, mask)
        return policy_log_probs(logits, mask, args.temperature)

    anchor_logp = selected_log_probs(anchor_logits) if anchor_logits is not None else None
    self_logp = (selected_log_probs(self_logits)
                 if len(rows) and args.kl_self_weight else None)
    pi_target = search_policy_target(rollout, batch, targets, select[search_idx], args) if search_idx else None
    if is_exit:
        old_values = [proposals[i][1].get("OldValueProb") for i in legacy_idx]
        awr = mask.new_tensor([1 - (0.5 if value is None else value) for value in old_values], dtype=torch.float32)
        awr = (awr / args.awr_temperature).exp().clamp_max(20)
    else:
        old_logp = torch.tensor([step["OldLogProb"] for _, step in proposals], device=args.device)
    expert_inputs, expert_targets = (trajectory_batch([expert_game], vocab, args.device, args, config=model.config)
                                     if expert_game is not None else (None, None))
    UPROF.mark("reference_and_targets")
    adv_rows = None
    if only:
        assert pieces and args.mode == "ppo" and not value_only
        # Accumulation reduces gradients once on the bare model, after both branches.
        adv_rows, scales, global_mean, global_std = yield (
            advantage[rows] if policy_part else advantage[:0], 0. if policy_part else float(targets["weights"].sum()),
            0 if policy_part else len(mull_teacher), 0 if policy_part else len(private_rows))
    elif scaled:
        adv_rows, scales, global_mean, global_std = yield (
            advantage[rows], float(targets["weights"].sum()), len(mull_teacher), len(private_rows))
    else:
        yield None
    if not scaled and len(rows) and args.mode in ("grpo", "ppo"):
        adv_rows = advantage[rows]
        if args.mode == "ppo" and args.adv_norm and len(adv_rows) > 1:
            adv_rows = (adv_rows - adv_rows.mean()) / (adv_rows.std() + 1e-8)
    metrics = []
    explore = exploration_coefs(args, getattr(args, "_iteration", None)) if args.mode == "ppo" else None
    UPROF.mark("adv_norm_team_batch")
    for _ in range(epochs or args.update_epochs):
        clip_frac = None
        with autocast(args):
            hand_weight = getattr(args, "hand_aux_weight", 0.05) if model.config.hand_prediction else 0.
            delta6_weight = getattr(args, "delta6_aux_weight", 0.0) if model.delta_head is not None else 0.
            forward = learner if team and learner is not None else model.forward_game_trajectory
            # Hand labels go into forward: the hand head then runs inside it, which DDP needs.
            hand_labels = hand_label_sample(targets) if hand_weight else None
            rules_weight = getattr(args, "rules_aux_weight", 0.0) if model.rule_head is not None else 0.
            if policy_part:
                hand_labels = None
                hand_weight = delta6_weight = rules_weight = 0.
            rule_labels = ((targets["rule_entities"], targets["rule_rows"])
                           if rules_weight and len(targets["rule_entities"]) else None)
            output = forward(*inputs, privileged=privileged and not policy_part, predict_hand=bool(hand_weight),
                             return_aux=bool(delta6_weight), hand_labels=hand_labels, rule_labels=rule_labels,
                             **({"policy_only": True} if policy_part else {"horizon": True} if horizon_weight else {}))
        UPROF.mark("forward")
        if policy_part:
            zero = output["policy_logits"].new_zeros(())
            vf_loss = aux = delta6_loss = reply_loss = rules_loss = zero
            reply_weight = 0.
        else:
            value = output["value_logit"]
            vf = F.binary_cross_entropy_with_logits(value, fair_target, reduction="none")
            vf_loss = weighted_mean(vf, targets["weights"])
            hp_weight, turns_weight = online_aux_weights(args)
            aux = weighted_mean(auxiliary_loss(output, targets, hp_weight, turns_weight), targets["weights"])
            delta6_loss = (delta_aux_loss(output, targets, getattr(args, "delta6_item_weights", None)).float()
                           if delta6_weight and len(targets["delta_rows"]) else value.new_zeros(()))
            reply_weight = getattr(args, "reply_aux_weight", 0.0) if model.reply_head is not None else 0.
            reply_loss = (reply_aux_loss(output, targets, getattr(args, "reply_quantile", None))
                          if reply_weight and len(targets["reply_rows"]) else value.new_zeros(()))
            rules_weight = getattr(args, "rules_aux_weight", 0.0) if model.rule_head is not None else 0.
            rules_loss = value.new_zeros(())
            if rules_weight and "rule_entity_pred" in output:
                parts, *_ = rule_losses(model, output, targets, **rule_options(args))
                rules_loss = torch.stack(list(parts.values())).mean().float() if parts else rules_loss
            zero = value.new_zeros(())
        eot_hist_consist = zero
        v_mono_loss = v_mono_viol_hp = v_mono_viol_attack = zero
        priv_loss = pg = kl_bc = kl_self = target_kl = approx = entropy = bc = mull_bc = bonus = zero
        explore_parts = zero.new_zeros(len(EXPLORATION_PARTS))
        teach_weight = getattr(args, "teach_weight", 0.0) if args.mode == "ppo" and getattr(args, "teach_share", 0) else 0.0
        teach, taught = zero, 0.0
        if zero_policy:
            # Preserve zero (vs None) gradients for conditional heads that only
            # fired on this half. An empty sum avoids touching masked -inf logits.
            pg = output["policy_logits"][:0].sum()
        if mull_weight:
            mull_rows = targets["policy_rows"][mull_select]
            mull_bc = F.cross_entropy(output["policy_logits"][mull_rows].float(), targets["chosen"][mull_select])
        if use_eot_consist:
            with autocast(args):
                previous = model({**eot_state, **eot_history})["value_logit"]
            previous_vf = F.binary_cross_entropy_with_logits(previous, fair_target[eot_indices],
                                                             reduction="none")
            vf = vf.clone()
            vf[eot_indices] = previous_vf
            vf_loss = weighted_mean(vf, targets["weights"])
            eot_full = value[eot_indices].float()
            eot_prev_target = previous.detach().float()
            eot_hist_consist = (F.mse_loss(eot_full, eot_prev_target)
                                + 0.25 * F.smooth_l1_loss(eot_full, eot_prev_target, beta=0.01))
        if len(private_rows):
            priv_loss = F.binary_cross_entropy_with_logits(output["priv_value_logit"][private_rows],
                                                           fair_target[private_rows])
        if len(rows):
            logp = selected_log_probs(output["policy_logits"])
            new = logp.gather(1, chosen[:, None]).squeeze(1)
            if anchor_logp is not None:
                kl_bc = reverse_policy_kl(logp, anchor_logp, mask)
            if self_logp is not None:
                kl_self = reverse_policy_kl(logp, self_logp, mask)
            entropy = -((logp.exp() * mask) * logp).sum(-1).mean()
            if explore is not None:
                gain, explore_parts = exploration_terms(logp, batch["act_info"][rows], mask, explore)
                bonus = gain.mean()
            if args.mode in ("grpo", "ppo"):
                delta = (new - old_logp).clamp(-20, 20)
                ratio = delta.exp()
                adv = adv_rows
                pg = -torch.minimum(ratio * adv, ratio.clamp(1 - args.clip, 1 + args.clip) * adv).mean()
                approx = (ratio - 1 - delta).mean()
                if teach_weight:
                    teach, taught = teach_loss(logp, mask, targets, select)
                clip_frac = ((ratio - 1).abs() > args.clip).float().mean().item()
            else:
                if search_idx:
                    target_logp = pi_target * logp[search_idx]
                    pg = -target_logp.sum()
                    target_kl = (torch.xlogy(pi_target, pi_target) - target_logp).sum(-1).mean()
                if legacy_idx:
                    pg = pg + len(legacy_idx) * weighted_mean(-new[legacy_idx], awr)
                pg = pg / len(rows)
        if expert_inputs is not None:
            with autocast(args):
                expert_output = model.forward_game_trajectory(*expert_inputs)
            bc = F.cross_entropy(expert_output["policy_logits"][expert_targets["policy_rows"]],
                                 expert_targets["chosen"])
        if scaled:
            policy_scale, value_scale, teacher_scale, private_scale = scales.unbind()
            pg, entropy, approx = pg * policy_scale, entropy * policy_scale, approx * policy_scale
            kl_bc, kl_self = kl_bc * policy_scale, kl_self * policy_scale
            teach, taught = teach * policy_scale, taught * policy_scale.item()
            bonus = bonus * policy_scale
            explore_parts = explore_parts * policy_scale
            vf_loss, aux = vf_loss * value_scale, aux * value_scale
            delta6_loss, reply_loss = delta6_loss * value_scale, reply_loss * value_scale
            rules_loss = rules_loss * value_scale
            mull_bc = mull_bc * teacher_scale
            priv_loss = priv_loss * private_scale
        # aux already carries --hp-aux-weight / --turns-aux-weight (default --aux-weight).
        pg_weight = getattr(args, "pg_coef", 1.0) if args.mode == "ppo" else 1.0
        if vf_weight == 1.0:
            loss = (pg if pg_weight == 1.0 else pg_weight * pg) + vf_loss + aux
        else:
            loss = (pg if pg_weight == 1.0 else pg_weight * pg) + vf_weight * (vf_loss + aux)
        if teach_weight and not value_only:
            loss = loss + teach_weight * teach
        if horizon_weight and policy_part:
            # Horizon moments, like the loss, belong to value rows only.
            hz_stats = zero.new_zeros(1 + 6 * len(model.config.horizon_gammas))
        elif horizon_weight:
            hz_loss, hz_stats = horizon_loss(output["horizon"], horizon_y, targets["weights"])
            loss = loss + horizon_weight * (hz_loss * value_scale if scaled else hz_loss)
        if delta6_weight and not value_only:
            loss = loss + delta6_weight * delta6_loss
        if reply_weight and not value_only:
            loss = loss + reply_weight * reply_loss
        if rules_weight and not value_only:
            loss = loss + rules_weight * rules_loss
        if value_only:
            # Value warmup: no policy gradient or entropy bonus; only the value head has gradients.
            loss = vf_loss + args.priv_vf_weight * priv_loss
        else:
            loss = (loss + args.priv_vf_weight * priv_loss + kl_weight * kl_bc +
                    args.kl_self_weight * kl_self + bc_weight * bc
                    - (args.entropy_coef * entropy if explore is None else bonus)
                    + mull_weight * mull_bc)
        hand_loss = hand_aux_loss(model, output, targets) if hand_weight else zero
        if scaled and hand_weight:
            hand_loss = hand_loss * value_scale
        if hand_weight:
            loss = loss + hand_weight * hand_loss
        loss = loss + getattr(args, "eot_hist_consist_coef", 0.0) * eot_hist_consist
        if anchor_value is not None:
            if use_eot_consist:
                anchor_pred = value.float().clone()
                anchor_pred[eot_indices] = previous.float()
            else:
                anchor_pred = value.float()
            anchor_mse = F.mse_loss(anchor_pred, anchor_value)
        else:
            anchor_mse = zero
        if anchor_value is not None:
            loss = loss + value_anchor_weight * anchor_mse
        if use_v_mono:
            with torch.enable_grad():
                cf_attack_state, cf_attack_history, eligible, _ = build_enemy_damage_counterfactuals(
                    eot_state, eot_history,
                    targets["state_turns"].index_select(0, eot_indices),
                    max_events=model.config.max_events,
                    include_hero_attack=True, feature_layout=getattr(model.config, "feature_layout", 1))
                count = min(v_mono_max_rows, len(eligible))
                if count:
                    chosen_rows = torch.randperm(len(eligible), device=args.device)[:count]
                    cf_attack_state = {key: value.index_select(0, chosen_rows)
                                       if torch.is_tensor(value) and value.ndim else value
                                       for key, value in cf_attack_state.items()}
                    cf_attack_history = {key: value.index_select(0, chosen_rows)
                                         if torch.is_tensor(value) and value.ndim else value
                                         for key, value in cf_attack_history.items()}
                    selected_eot = eligible.index_select(0, chosen_rows)
                    base_rows = eot_indices.index_select(0, selected_eot)
                    base_value = value.index_select(0, base_rows).float()
                    hp_history = {key: value.index_select(0, selected_eot)
                                  if torch.is_tensor(value) and value.ndim else value
                                  for key, value in eot_history.items()}
                    attack_width = cf_attack_history["ev_src"].shape[1]
                    hp_width = hp_history["ev_src"].shape[1]
                    hp_lengths = hp_history["ev_lengths"]
                    if hp_width > attack_width:
                        start = (hp_lengths - attack_width).clamp_min(0)
                        indices = (start[:, None] + torch.arange(attack_width, device=args.device)) \
                            .clamp_max(hp_width - 1)
                        row = torch.arange(count, device=args.device)
                        for key in EVENT_FIELDS:
                            hp_history[key] = hp_history[key][row[:, None], indices]
                        hp_history["ev_lengths"] = hp_lengths.clamp_max(attack_width)
                        hp_history["ev_mask"] = (torch.arange(attack_width, device=args.device)[None, :]
                                                  < hp_history["ev_lengths"][:, None])
                    elif hp_width < attack_width:
                        for key in EVENT_FIELDS:
                            values_tensor = hp_history[key]
                            padded = values_tensor.new_zeros((count, attack_width, *values_tensor.shape[2:]))
                            padded[:, :hp_width] = values_tensor
                            hp_history[key] = padded
                        hp_history["ev_mask"] = (torch.arange(attack_width, device=args.device)[None, :]
                                                  < hp_history["ev_lengths"][:, None])
                    hp_state = cf_attack_state
                    cf_state = {}
                    for key, attack_value in cf_attack_state.items():
                        if torch.is_tensor(attack_value) and attack_value.ndim:
                            cf_state[key] = torch.cat((hp_state[key], attack_value), dim=0)
                        else:
                            cf_state[key] = attack_value
                    cf_history = {}
                    for key, attack_value in cf_attack_history.items():
                        if torch.is_tensor(attack_value) and attack_value.ndim:
                            cf_history[key] = torch.cat((hp_history[key], attack_value), dim=0)
                        else:
                            cf_history[key] = attack_value
                    with autocast(args):
                        v_cf = model({**cf_state, **cf_history})["value_logit"].float()
                    v_base_pair = torch.cat((base_value, base_value), dim=0)
                    v_mono_loss = F.relu(v_base_pair - v_cf + v_mono_margin).mean()
                    v_mono_viol_hp = (v_cf[:count] < base_value).float().mean()
                    v_mono_viol_attack = (v_cf[count:] < base_value).float().mean()
                    loss = loss + v_mono_weight * v_mono_loss
        UPROF.mark("losses")
        grad_report = {}
        if getattr(args, "_aux_grad_report", False) and args.mode == "ppo" and not scaled and loss.requires_grad:
            # Once per iteration: each weighted term's gradient on the shared trunk and the cosines between them.
            args._aux_grad_report = False
            terms = dict(policy=pg, value=vf_weight * vf_loss, aux_hp_turns=aux, delta6=delta6_weight * delta6_loss,
                         hand=hand_weight * hand_loss, reply=reply_weight * reply_loss, rules=rules_weight * rules_loss)
            params = trunk_parameters(model)
            grads = {}
            for name, term in terms.items():
                if torch.is_tensor(term) and term.requires_grad:
                    parts = torch.autograd.grad(term, params, retain_graph=True, allow_unused=True)
                    flat = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten().float()
                                      for g, p in zip(parts, params)])
                    if flat.norm() > 0:
                        grads[name] = flat
            grad_report = {f"grad_{name}": g.norm().item() for name, g in grads.items()}
            names = sorted(grads)
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    grad_report[f"grad_cos_{a}_{b}"] = F.cosine_similarity(grads[a], grads[b], dim=0).item()
        UPROF.mark("grad_report")
        delta_list_loss = aux_list_loss = 0.0
        if sibling_groups or aux_groups:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            delta_list_loss = backward_delta_groups(model, sibling_groups, vocab, args, delta_weight)
            if aux_groups:
                aux_list_loss = backward_delta_groups(model, aux_groups, vocab, args, args.delta_aux_weight,
                                                     teacher_tau=args.delta_aux_tau)
            finish_optimizer_step(model, optimizer, loss.device)
        else:
            optimize(model, optimizer, loss, *((piece, pieces, team) if pieces else ()))
        metrics.append(dict(pg_loss=pg.item(), vf_loss=vf_loss.item(), priv_vf_loss=priv_loss.item(),
                            eot_hist_consist=eot_hist_consist.item(),
                            kl_bc=kl_bc.item(), kl_self=kl_self.item(), target_kl=target_kl.item(),
                            search_policy_steps=len(search_idx),
                            search_policy_losing_steps=sum(proposals[i][0]["Winner"] not in (0, proposals[i][1]["Seat"])
                                                           for i in search_idx),
                            approx_kl=approx.item(), entropy=entropy.item(),
                            policy_steps=0 if only == "value" else len(rows), bc_aux_loss=bc.item(), hand_loss=float(hand_loss.item()),
                            mull_distill_loss=float(mull_bc.item()), mull_distill_steps=len(mull_teacher),
                            aux_loss=float(aux.item()), delta6_loss=float(delta6_loss.item()),
                            reply_loss=float(reply_loss.item()), rules_loss=float(rules_loss.item())))
        if teach_weight:
            metrics[-1].update(teach_loss=float(teach), teach_rows=taught)  # KL per labelled decision = loss / rows
        if horizon_weight:
            metrics[-1].update({f"_hz{i}": v for i, v in enumerate(hz_stats.tolist())})
        if explore is not None:
            metrics[-1].update(zip(EXPLORATION_PARTS, explore_parts.tolist()))
        if grad_report:
            metrics[-1]["_grad_report"] = grad_report
        if args.mode == "ppo" and not scaled:
            metrics[-1].update(clip_frac=clip_frac or 0.0,
                               adv_raw_mean=float(advantage[rows].mean()) if len(rows) else 0.0,
                               adv_raw_std=float(advantage[rows].std()) if len(rows) > 1 else 0.0)
        if scaled:
            metrics[-1].update(clip_frac=(clip_frac or 0.) * policy_scale.item(),
                               adv_raw_mean=global_mean.item(), adv_raw_std=global_std.item())
        if use_v_mono:
            metrics[-1].update(v_mono_loss=v_mono_loss.item(),
                               v_mono_viol_hp=v_mono_viol_hp.item(),
                               v_mono_viol_attack=v_mono_viol_attack.item())
        if delta_weight or value_anchor_weight or vf_weight != 1.0:
            metrics[-1].update(delta_list_loss=delta_list_loss, value_anchor_mse=anchor_mse.item())
        if aux_teacher:
            metrics[-1]["delta_aux_list_loss"] = aux_list_loss
        UPROF.mark("metrics_items")
    return metrics


def online_update(*args, team=None, **kwargs):
    """One optimizer step (or epochs of them) on one minibatch; returns a list of metrics. See _online_update_steps."""
    run = _online_update_steps(*args, team=team, **kwargs)
    stats = next(run)
    reply = None
    if team:
        advantages, values, teachers, private = stats
        reply = team.batch(advantages, values, teachers, args[6].adv_norm, private)
    return _finish(run, reply)


def _finish(run, reply):
    try:
        run.send(reply)
    except StopIteration as stop:
        return stop.value
    raise AssertionError("online_update stopped twice")


def split_rows(parts, count):
    """A minibatch [(game, rows)] cut into count lists with equally many rows (count is lowered for tiny ones)."""
    flat = [(g, row) for g, rows in parts for row in rows]
    count = max(1, min(count, len(flat)))
    result = []
    for k in range(count):
        chosen = defaultdict(list)
        for g, row in flat[len(flat) * k // count:len(flat) * (k + 1) // count]:
            chosen[g].append(row)
        result.append(list(chosen.items()))
    return result


def accumulated_update(calls, adv_norm, team=None):
    """One optimizer step whose minibatch is computed in several smaller parts to save memory. calls: per part, a
    function (piece, pieces) -> _online_update_steps generator. Loss terms are weighted over all parts and ranks as
    Team.batch weights ranks: N parts on each of R cards give the step of N * R cards. Returns one metrics dict."""
    runs = [call(part, len(calls)) for part, call in enumerate(calls)]
    stats = [next(run) for run in runs]
    size = team.size if team else 1
    joined = torch.cat([part[0].detach().double() for part in stats])
    local = joined.new_tensor([[len(part[0]), *part[1:]] for part in stats])
    totals = torch.cat((local.sum(0), joined.sum().view(1), joined.square().sum().view(1)))
    if team:
        totals = team.sum_tensor(totals)
    n, total, squares = totals[0], totals[4], totals[5]
    mean = total / n.clamp_min(1)
    std = ((squares - total * mean).clamp_min(0) / (n - 1).clamp_min(1)).sqrt()
    results = []
    for index, run in enumerate(runs):
        adv = stats[index][0]
        if adv_norm:
            adv = torch.where(n > 1, (adv - mean.float()) / (std.float() + 1e-8), adv)
        scales = (size * local[index] / totals[:4].clamp_min(1)).float()
        (metrics,), runs[index] = _finish(run, (adv, scales, mean, std)), None
        results.append(metrics)
    # Every metric is a share already scaled to the whole step, except the statistics of the whole step itself.
    return {key: (value if key in ("adv_raw_mean", "adv_raw_std") else sum(m[key] for m in results))
            for key, value in results[0].items()}

LEGACY_RULES = dict(placement_rule=0, quest_keep="all")  # the original author's play rules (r12a)
V2_RULES = dict(placement_rule=1, quest_keep="v2")        # what our runs train with up to feature layout 4
LAYOUT5_RULES = dict(placement_rule=4, quest_keep="v2")   # layout 5 names what a Soldier of Cho'gall eats, rule 3 offers the choice; 4 also both sides of either-side cards
LAYOUT8_RULES = dict(placement_rule=5, quest_keep="v2")   # the slot head


@functools.lru_cache(maxsize=None)
def checkpoint_rules(path):
    """Play rules a checkpoint was trained with. The original author's checkpoints (r12a) carry no feature vocabulary;
    every checkpoint of ours does."""
    stored = torch.load(path, map_location="cpu", weights_only=False)
    if "feature_vocab" not in stored:
        return LEGACY_RULES
    layout = stored["config"].get("feature_layout", 1)
    return LAYOUT8_RULES if layout >= 8 else LAYOUT5_RULES if layout >= 5 else V2_RULES


@functools.lru_cache(maxsize=None)
def checkpoint_mull_policy(path):
    """Whether a checkpoint learned to mulligan (config mull_policy); older ones mulligan by value enumeration.
    A missing file reads as False here; loading it as an opponent fails later with its own error."""
    if not Path(path).is_file():
        return False
    return bool(torch.load(path, map_location="cpu", weights_only=False)["config"].get("mull_policy", False))


def opponent_shards(args, pool, rng):
    # An empty pool (fresh start: the start checkpoint is not a historical policy) hands its share to self-play.
    choices = [("self", args.self_weight + (0 if pool else args.pool_weight)), ("pool", args.pool_weight if pool else 0),
               ("v6fast", args.v6fast_weight), ("v5", args.v5_weight)]
    mixed = getattr(args, "ema_weight", 0) or getattr(args, "r12a_weight", 0)
    if mixed:
        choices.extend([("ema", args.ema_weight), ("r12a", args.r12a_weight)])
    enabled = [(name, weight) for name, weight in choices if weight > 0]
    names, weights = zip(*enabled)
    counts = defaultdict(int)
    for name in rng.choices(names, weights=weights, k=args.rollout_seeds):
        counts[name] += 1
    neural = []
    for name, count in counts.items():
        historical = None
        if name in ("ema", "r12a"):
            # One shared reference per special slot, never inserted into the historical pool.
            path = args._ema_path if name == "ema" else args.r12a_ckpt
            neural.extend([[path, 0.0, 0, name]] * count)
            continue
        if name == "pool":
            # One historical opponent per seed (both seats), favouring the ones the learner beats least.
            rates = [(wins + 1) / (games + 2) for _, wins, games in pool]
            historical = rng.choices(pool, weights=[max(0.05, (1 - rate)**2) for rate in rates], k=count)
            if mixed:
                neural.extend(historical)
                continue
            # One rollout per mulligan mode: each snapshot mulligans the way it was trained (its mull_policy flag).
            for mode in ("value", "policy"):
                group = [entry for entry in historical if ("policy" if checkpoint_mull_policy(str(entry[0])) else "value") == mode]
                if group:
                    yield name, len(group), group_opponents(args, pool, group)
            continue
        yield name, count, historical
    if neural:
        rng.shuffle(neural)
        yield "pool", len(neural), group_opponents(args, pool, neural)


def group_opponents(args, pool, history):
    """--group-opponents: put the seeds of one opponent next to each other. Ranks, worker processes and their servers
    all take contiguous seed ranges, so each meets only a few opponent models and the inference batches get larger.
    Opponents and their shares stay as drawn; only which seed meets which opponent changes. A run of len(decks) seeds
    has every deck once as the learner's, so an opponent still meets all decks. The two special opponents are half the
    list apart, so that they usually land in different groups."""
    if not getattr(args, "group_opponents", False):
        return history
    half = (len(pool) + 1) // 2
    ids = [id(entry) for entry in pool]
    order = {"ema": -1, "r12a": half - 0.5}

    def key(entry):
        kind = opponent_kind(entry)
        return order[kind] if kind in order else ids.index(id(entry))

    return sorted(history, key=key)


def opponent_kind(entry):
    return entry[3] if len(entry) == 4 else "pool"


def opponent_rule(args, entry):
    if opponent_kind(entry) == "r12a":
        return "0:all:value"
    policy = (args._ema_policy if opponent_kind(entry) == "ema"
              else checkpoint_mull_policy(str(entry[0])))
    own = checkpoint_rules(str(entry[0]))["placement_rule"]
    rule = own if args.placement_rule in (5, 6) and own != 5 else args.placement_rule  # 5, 6: only with a slot head
    return f"{rule}:{args.quest_keep}:{'policy' if policy else 'value'}"


def worker_opponents(schedule, specs, rules):
    """Remap a worker's seed slice to its own dense model list, preserving paired seats."""
    indices = dict.fromkeys(schedule)
    local = {i: j for j, i in enumerate(indices)}
    return dict(opp_model="|".join(specs[i] for i in indices),
                opp_rules=",".join(rules[i] for i in indices),
                opp_schedule=",".join(str(local[i]) for i in schedule))


def pool_iteration(path):
    match = re.fullmatch(r"iter-(\d+)\.pt", Path(path).name)
    return int(match.group(1)) if match else None


def initial_opponent_pool(args):
    """Opponents a run starts with. --pool-ckpts names them; otherwise ppo inherits the pool of the run its --init comes
    from (the pool saved in <init>.state.pt, without the init checkpoint itself, which self-play already covers), so a
    continuation from a finished run keeps facing that run's history. --no-pool-from-init starts empty instead."""
    if args.pool_ckpts:
        seed = list(args.pool_ckpts)
    elif args.mode != "ppo":
        seed = [args.init]
    elif getattr(args, "pool_from_init", True) and args.init and training_state_path(args.init).exists():
        saved = torch.load(training_state_path(args.init), map_location="cpu", weights_only=False).get("pool", [])
        init = Path(args.init).resolve()
        seed = [Path(entry[0]) for entry in saved if Path(entry[0]).resolve() != init and Path(entry[0]).exists()]
        print(json.dumps(dict(pool_from_init=str(training_state_path(args.init)), opponents=[str(p) for p in seed])),
              flush=True)
    else:
        seed = []
    pinned = list(dict.fromkeys(Path(path).resolve() for path in getattr(args, "pool_pin", None) or ()))
    paths = [path for path in dict.fromkeys(Path(path).resolve() for path in seed) if path not in pinned]
    room = args.pool_size - len(pinned)
    return [[path, 0.0, 0] for path in pinned + (paths[-room:] if room else [])]


def update_opponent_pool(pool, path, iteration, args):
    """Add this iteration's checkpoint and trim the pool to --pool-size: the newest --pool-recent iterations stay and
    snapshots taken every --pool-every iterations fill the rest. Entries the run did not make itself (the starting
    checkpoint, --pool-ckpts, or a pool inherited from --init's run; anything that is not an iter-NNNN.pt in --out)
    only fill the pool early on and go first, oldest first, once it overflows; after that the snapshot closest to its
    neighbours goes, so the remaining ones stay spread over the whole run. --pool-pin entries always stay and count
    towards --pool-size."""
    pool.append([path, 0.0, 0])
    out = Path(args.out).resolve() if getattr(args, "out", None) else None

    def own(entry):
        return pool_iteration(entry[0]) if out is None or Path(entry[0]).resolve().parent == out else None

    numbered = sorted(((own(entry), entry) for entry in pool if own(entry) is not None), key=lambda item: item[0])
    recent = {n for n, _ in numbered[-args.pool_recent:]} if args.pool_recent else set()
    pins = {Path(p).resolve() for p in getattr(args, "pool_pin", None) or ()}
    pinned = [entry for entry in pool if pins and Path(entry[0]).resolve() in pins]
    held = {id(entry) for entry in pinned}
    fixed = [entry for entry in pool if own(entry) is None and id(entry) not in held]
    snapshots = [(n, entry) for n, entry in numbered if n not in recent and n % args.pool_every == 0]
    while fixed and len(pinned) + len(fixed) + len(recent) + len(snapshots) > args.pool_size:
        del fixed[0]
    room = args.pool_size - len(recent) - len(pinned)
    while len(snapshots) > max(0, room):
        if len(snapshots) <= 2 or getattr(args, "pool_newest", False):
            del snapshots[0]
            continue
        marks = [n for n, _ in snapshots]
        drop = min(range(1, len(snapshots) - 1), key=lambda i: (marks[i + 1] - marks[i - 1], marks[i]))
        del snapshots[drop]
    keep = held | {id(entry) for entry in fixed} | {id(entry) for _, entry in snapshots} | {
        id(entry) for n, entry in numbered if n in recent}
    pool[:] = [entry for entry in pool if id(entry) in keep]


def decay_pool_results(pool, decay):
    """Fade the opponents' win / game counts before a round adds its own, so that opponent_shards weighs them by recent
    results (about 1 / (1 - decay) rounds). An opponent that is not drawn drifts back to the 50% prior and gets tried
    again. The learner improves during a run: with plain totals, old results keep steering the draw."""
    for entry in pool:
        entry[1], entry[2] = entry[1] * decay, entry[2] * decay


def teach_options(args):
    """Worker options of --teach-share (AutoStoneTeacher.cs)."""
    if not getattr(args, "teach_share", 0):
        return {}
    return dict(teach_share=args.teach_share, teach_tau=args.teach_tau, teach_max_prob=args.teach_max_prob,
                teach_min_gain=args.teach_min_gain,
                **{"teach." + key: value for key, value in (option.split("=", 1) for option in args.teach_opt)})


class RolloutWaves:
    """The opponent kinds of one round (self-play, pool). One after the other as before; with overlap (--overlap-rollouts)
    the next kind starts when the running one has no more games waiting than overlap times its game slots, so that the
    processors do not idle while its last long games end. results() keeps the order of the calls."""

    def __init__(self, overlap=0.0):
        self.overlap, self.waves, self.processes = overlap, [], []
        self.threads = ThreadPoolExecutor(8, thread_name_prefix="rollout-wave") if overlap else None

    def play(self, run, tail, games, workers):
        """run(started) plays one kind; started collects its processes."""
        if self.threads is None:
            self.waves.append(run([]))
            return
        self.waves.append((self.threads.submit(run, self.processes), tail, games - self.overlap * workers))

    def wait_for_room(self):
        if self.threads is None or not self.waves:
            return
        future, tail, enough = self.waves[-1]
        while not future.done() and (tail is None or tail.finished_games() < enough):
            time.sleep(0.2)
        if future.done():
            future.result()  # raises what went wrong there

    def results(self):
        if self.threads is None:
            return self.waves
        futures = [future for future, *_ in self.waves]
        for future in wait_for_futures(futures, return_when=FIRST_EXCEPTION).done:
            future.result()  # raises what went wrong, without waiting for the others
        return [future.result() for future in futures]

    def __enter__(self):
        return self

    def __exit__(self, kind, error, trace):
        if self.threads is None:
            return
        if kind is not None:
            # One kind failed: do not play the others to their end.
            while not all(future.done() for future, *_ in self.waves):
                for process in list(self.processes):
                    if process.poll() is None:
                        process.kill()
                time.sleep(0.2)
        self.threads.shutdown()


def collect_online(args, iteration, port, pool, rng, *, hand_labels=False, encode=None, encoded=None, packs=None):
    """encode, encoded: append encode(game) for each returned game to the list encoded, in the order of games.
    Sharded rollouts parse and encode each game while the workers are still sampling (RolloutTail)."""
    from autostone_gpu_server import control_all, gpu_spec, server_share

    if (encode is None) != (encoded is None):
        raise ValueError("encode and encoded go together")

    seed = args.first + (iteration - 1) * args.rollout_seeds
    games = []
    results = defaultdict(list)
    started = time.perf_counter()
    search = {key: getattr(args, key) for key in ("search_mode", "gumbel_m", "gumbel_scale", "gumbel_cvisit",
              "gumbel_cscale", "lethal_k", "plan_reuse", "reply_w", "reply_top", "mull_draws")}
    search.update(nondefault_search_options(args))
    # Learnable mulligan: the first --mull-teacher-iters iterations keep the value mulligan and record its keep sets as
    # per-card steps for distillation; after that the policy mulligans (--mull-mode policy).
    if iteration <= getattr(args, "mull_teacher_iters", 0):
        search.update(mull_mode="value", mull_record=1)
    else:
        search["mull_mode"] = getattr(args, "mull_mode", "policy")
        if getattr(args, "mull_hide", 0):
            search["mull_hide"] = args.mull_hide
    # Historical opponents live in GPU slots 1..255, one per checkpoint, kept loaded across iterations.
    slots = args.__dict__.setdefault("_pool_slots", {})
    live_paths = {str(Path(entry[0]).resolve()) for entry in pool}
    for key in slots.keys() - live_paths:
        del slots[key]
    team = getattr(args, "_ddp_team", None)
    plan = list(opponent_shards(args, pool, rng))
    shards_plan = team.shard(plan) if team else ((None, *entry) for entry in plan)

    def prepare(seed, opponent, count, history):
        """One kind of opponents, ready to play: (play, its RolloutTail, what to do with its games afterwards)."""
        spec = opponent
        extra = {}
        schedule = None
        if history:
            distinct = list({id(entry): entry for entry in history}.values())
            opponent_slots, rules, loaded = [], [], []
            limit = 256 - bool(getattr(args, "ema_weight", 0)) - bool(getattr(args, "r12a_weight", 0))
            for entry in distinct:
                key = str(Path(entry[0]).resolve())
                kind = opponent_kind(entry)
                if kind == "ema":
                    # A fresh run without an EMA uses the already resident learner for its first frozen opponent.
                    slot = 0 if getattr(args, "_ema_bootstrap", False) else 255
                    if slot:
                        control_all(port, "reload", slot=slot, path=key)
                        loaded.append(slot)
                elif kind == "r12a":
                    slot = 255 - bool(args.ema_weight)
                    if getattr(args, "_loaded_r12a", None) != key:
                        control_all(port, "reload", slot=slot, path=key)
                        loaded.append(slot)
                        args._loaded_r12a = key
                elif key not in slots:
                    slot = min(set(range(1, limit)) - set(slots.values()))
                    control_all(port, "reload", slot=slot, path=key)
                    loaded.append(slot)
                    slots[key] = slot
                else:
                    slot = slots[key]
                opponent_slots.append(slot)
                rules.append(opponent_rule(args, entry))
            index = {id(entry): i for i, entry in enumerate(distinct)}
            schedule = [index[id(entry)] for entry in history]
            counts = Counter(schedule)
            print(json.dumps(dict(iteration=iteration, loaded_slots=loaded, opponent_slots=[
                dict(kind=opponent_kind(e), model=Path(e[0]).name, rule=r, seeds=counts[i])
                for i, (e, r) in enumerate(zip(distinct, rules))])), flush=True)
        if opponent == "v6fast":
            extra["opp_unistone"] = args.v6fast_unistone
        if args.pbrs_unistone:
            extra["pbrs_unistone"] = args.pbrs_unistone
        suffix = f"-rank{team.rank}" if team else ""
        path = args.out / f"rollout-{iteration:04d}-{opponent}{suffix}.jsonl"

        procs = min(args.rollout_procs, count, args.workers)
        # With grouped opponents each process also keeps to its own servers, so a server sees few models too.
        shares = ({start: server_share(port, index, procs)
                   for index, (start, _) in enumerate(split_seed_ranges(seed, count, procs))}
                  if schedule is not None and getattr(args, "group_opponents", False) else {})

        def command(first, seeds, workers, out, seed0=seed, schedule=schedule):
            servers = shares.get(first, port)
            opponents = (worker_opponents(schedule[first - seed0:first - seed0 + seeds],
                                          [gpu_spec(servers, slot) for slot in opponent_slots], rules)
                         if schedule is not None else dict(opp_model=spec))
            return worker_command(
                args, "autostone-rollout", first=first, seeds=seeds, workers=workers,
                group_k=args.group_k if args.mode == "grpo" else 1, temp=args.temperature, rollout_k=args.rollout_k,
                model=gpu_spec(servers, 0), **opponents, out=out.resolve(),
                # Hand labels and the privileged critic both read the opponent's hand; the critic adds the deck.
                include_privileged=int(args.omniscient_critic is True
                                       or (args.omniscient_critic is not False and not hand_labels)),
                include_hand_labels=int(hand_labels), placement_rule=args.placement_rule, quest_keep=args.quest_keep,
                **({"measure_missed_damage": int(getattr(args, "measure_missed_damage", False))}
                   if args.mode == "ppo" else {}),
                **({"outcomes": 1} if getattr(args, "rules_aux_weight", 0) else {}),
                **({"compact_events": 1} if getattr(args, "ppo_compact_events", False) else {}),
                **search, **extra, **worker_deck_options(args), **teach_options(args),
                **({"model_tag": args.model_tag} if getattr(args, "model_tag", None) else {}),
                **({"patch": args.patch_build} if getattr(args, "patch_build", None) else {}),
            )

        totals = ("games", "errors", "steps")
        tail = RolloutTail(encode) if encode is not None and procs > 1 else None

        def play(started):
            if procs == 1:
                return [run_worker(command(seed, count, args.workers, path), args.worker_timeout)]
            return run_sharded_workers(command, path, seed, count, procs, args.workers,
                                       time.perf_counter() + args.worker_timeout,
                                       required_stats=(*totals, "max_distinct_search_roots"), tail=tail,
                                       binary_merge=getattr(args, "ppo_lite", False),
                                       keep_shards=getattr(args, "ppo_keep_shards", False), started=started)

        return play, tail, functools.partial(finish, seed, opponent, history, path, tail, procs)

    def finish(seed, opponent, history, path, tail, procs, shards):
        """Take over the games of one kind and count its results."""
        if procs == 1:
            stats = shards[0]
        else:
            stats = {key: sum(shard[key] for shard in shards) for key in ("games", "errors", "steps")}
            stats.update(mull_draws=args.mull_draws,
                         max_distinct_search_roots=max(shard["max_distinct_search_roots"] for shard in shards))
        if tail is not None:
            pairs = tail.pairs()
            shard = [game for game, _ in pairs]
        else:
            shard = list(read_games([path]))
            pairs = [(game, encode(game)) for game in shard] if encode is not None else None
        for report in shards:
            verify_worker_decks(report.get("decks"), args, shard)
        hand_sources = [report.get("hand_sources") for report in shards]
        stats.pop("decks", None)
        stats.pop("hand_sources", None)
        if any(hand_sources):
            stats["hand_sources"] = merge_hand_sources(hand_sources)
        stats["decks_sha256"] = args.decks_info["sha256"]
        if team:
            stats["rollout_rank"] = team.rank
        print(json.dumps(dict(iteration=iteration, opponent=opponent, **stats)), flush=True)
        if not shard:
            raise RuntimeError(f"No usable trajectories from {opponent} rollout")
        games.extend(shard)
        if encoded is not None:
            encoded.extend(value for _, value in pairs)
        if packs is not None:
            # Per-game packs from the encoder processes (None where a game has none).
            packs.extend(getattr(tail, "packs", None) or [None] * len(pairs))
        rewards = [outcome(game, game["Seat"]) for game in shard]
        if not history:
            results[opponent].extend(rewards)
        else:
            for game, reward in zip(shard, rewards):
                entry = history[game["Seed"] - seed]
                kind = opponent_kind(entry)
                results[kind].append(reward)
                if kind != "pool":
                    continue
                entry[1] += reward
                entry[2] += 1
                results["pool_detail"].append((Path(entry[0]).name, reward))

    first = seed
    with RolloutWaves(getattr(args, "overlap_rollouts", 0) or 0) as waves:
        todo = []
        for offset, opponent, count, history in shards_plan:
            if team:
                seed = first + offset
            waves.wait_for_room()
            play, tail, done = prepare(seed, opponent, count, history)
            waves.play(play, tail, 2 * count * (args.group_k if args.mode == "grpo" else 1), args.workers)
            todo.append(done)
            if not waves.overlap:
                todo.pop()(waves.waves.pop())
            seed += count
        for done, shards in zip(todo, waves.results()):
            done(shards)
    return games, results, time.perf_counter() - started


def merge_hand_sources(reports):
    """Sum the worker's per-bucket opponent-hand source counters and recompute the rates."""
    merged = {}
    for report in reports:
        for bucket, counts in (report or {}).items():
            target = merged.setdefault(bucket, defaultdict(int))
            for key, value in counts.items():
                if key == "kinds":
                    for kind, n in value.items():
                        target[f"kind_{kind}"] += n
                elif not key.endswith("_rate"):
                    target[key] += value
    for counts in merged.values():
        for key in ("unknown_origin", "generated_no_creator"):
            counts[f"{key}_rate"] = counts[key] / counts["tokens"] if counts["tokens"] else 0.0
    return {bucket: dict(counts) for bucket, counts in merged.items()}


def load_online_expert(args):
    expert = []
    if args.bc_aux_weight:
        expert = [g for g in read_games(args.bc_aux_dirs)
                  if g["Seed"] % 20 != 0 and any(len(s["Actions"]) >= 2 for s in g["Steps"])]
        if not expert:
            raise ValueError("No non-forced training trajectories in --bc-aux-dirs")
    return expert


def online_optimizer(model, lr, wd=0.01):
    """The mulligan head, when present, gets a group of its own ("mull": True) so ppo can scale its learning rate."""
    decay = ("value_head.", "value_menu.", "card_delta.")
    strong_decay, standard_decay, mull, priv, horizon, options, slots = [], [], [], [], [], [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            if name.startswith("horizon_head."):
                horizon.append(parameter)
            elif name.startswith(("option_proj.", "half_proj.", "bound_proj.")):
                options.append(parameter)
            elif name.startswith("slot_head."):
                slots.append(parameter)
            elif name.startswith(("mull_head.", "mull_deck.")):
                mull.append(parameter)
            elif name.startswith("priv_critic."):
                priv.append(parameter)
            else:
                (strong_decay if name.startswith(decay) else standard_decay).append(parameter)
    groups = [{"params": standard_decay, "weight_decay": wd}, {"params": strong_decay, "weight_decay": 0.05}]
    if mull:
        groups.append({"params": mull, "weight_decay": wd, "mull": True})
    if priv:
        groups.append({"params": priv, "weight_decay": wd, "priv": True})
    if horizon:
        groups.append({"params": horizon, "weight_decay": wd, "horizon": True})
    if options:
        groups.append({"params": options, "weight_decay": wd, "options": True})
    if slots:
        groups.append({"params": slots, "weight_decay": wd, "slots": True})
    return torch.optim.AdamW(groups, lr=lr)


def set_weight_decay(optimizer, model, values=None):
    """--weight-decay MAIN VALUE_HEAD VALUE_MENU CARD_DELTA. The three share the second group of online_optimizer: the first
    two move to groups of their own at the end (once; Adam moments belong to the parameters and stay)."""
    if not any(group.get("decay_part") for group in optimizer.param_groups):
        strong = optimizer.param_groups[1]
        names = {id(param): name for name, param in model.named_parameters()}
        parts = {prefix: [param for param in strong["params"] if names[id(param)].startswith(prefix)]
                 for prefix in ("value_head.", "value_menu.")}
        moved = {id(param) for part in parts.values() for param in part}
        strong["params"] = [param for param in strong["params"] if id(param) not in moved]
        for prefix, params in parts.items():
            optimizer.add_param_group({**{key: value for key, value in strong.items() if key != "params"},
                                       "params": params, "decay_part": prefix})
    if values:
        main, head, menu, cards = values
        for index, group in enumerate(optimizer.param_groups):
            group["weight_decay"] = {"value_head.": head, "value_menu.": menu}.get(group.get("decay_part"), cards if index == 1 else main)


def add_slot_groups(optimizer, saved, model):
    """The state of a run before the slot head (exp/to_layout8.py), going on with it: the head's group and the weights of
    place_emb, which stands last in the first group, join without Adam moments."""
    if getattr(model, "slot_head", None) is None or any(group.get("slots") for group in saved["param_groups"]):
        return saved
    groups = [dict(group, params=list(group["params"])) for group in saved["param_groups"]]
    fresh = 1 + max(index for group in groups for index in group["params"])
    at, own = next((i, group) for i, group in enumerate(optimizer.param_groups) if group.get("slots"))
    count = len(own["params"])
    groups.insert(at, {**{key: value for key, value in groups[0].items()}, "slots": True, "params": list(range(fresh, fresh + count))})
    if optimizer.param_groups[0]["params"][-1] is not model.place_emb.weight:
        raise ValueError("place_emb is not the last weight of the first group")
    groups[0]["params"].append(fresh + count)
    return dict(saved, param_groups=groups)


def add_bound_weight(saved, model):
    """The state of a run before feature layout 9 (exp/to_layout9.py): bound_proj joins the "options" group without Adam moments."""
    if getattr(model, "bound_proj", None) is None:
        return saved
    groups = [dict(group, params=list(group["params"])) for group in saved["param_groups"]]
    options = [group for group in groups if group.get("options")]
    if options and len(options[0]["params"]) == 2:
        options[0]["params"].append(1 + max(index for group in groups for index in group["params"]))
    return dict(saved, param_groups=groups)


def split_mull_deck(optimizer, model):
    """The table of enemy archetypes leaves the mulligan head's group for one of its own at the end (--mull-deck-lr-mult): it starts at zero beside
    trained layers. Once; its Adam moments belong to the parameter and stay."""
    if getattr(model, "mull_deck", None) is None or any(group.get("mull_deck") for group in optimizer.param_groups):
        return
    mull, table = next(group for group in optimizer.param_groups if group.get("mull")), model.mull_deck.weight
    mull["params"] = [param for param in mull["params"] if param is not table]
    optimizer.add_param_group({**{key: value for key, value in mull.items() if key not in ("params", "mull")}, "params": [table], "mull_deck": True})


def add_mull_deck(saved, model):
    """The state of a run before the enemy's archetype (exp/to_mull_decks.py): mull_deck joins the mulligan head's group without Adam moments."""
    if getattr(model, "mull_deck", None) is None or any(group.get("mull_deck") for group in saved["param_groups"]):
        return saved
    groups = [dict(group, params=list(group["params"])) for group in saved["param_groups"]]
    mull = next(group for group in groups if group.get("mull"))
    if len(mull["params"]) == len(list(model.mull_head.parameters())):
        mull["params"].append(1 + max(index for group in groups for index in group["params"]))
    return dict(saved, param_groups=groups)


def restore_online_optimizer(optimizer, saved, model=None):
    if model is not None and any(group.get("decay_part") for group in saved["param_groups"]):
        set_weight_decay(optimizer, model)  # the groups of a run with --weight-decay
    if model is not None and any(group.get("mull_deck") for group in saved["param_groups"]):
        split_mull_deck(optimizer, model)
    saved = add_mull_deck(add_bound_weight(add_slot_groups(optimizer, saved, model), model), model)
    # An old run has no Adam moments for the new layers. Preserve all existing group IDs.
    new_groups = optimizer.state_dict()["param_groups"][len(saved["param_groups"]):]
    if new_groups and all(group.get("horizon") or group.get("options") for group in new_groups):
        saved = dict(saved, param_groups=[*saved["param_groups"], *new_groups])
    # --effect-labels on a resumed run: the two effect heads keep the moments of the rows they keep.
    names = {id(param): name for name, param in model.named_parameters()} if model is not None else {}
    params = [param for group in optimizer.param_groups for param in group["params"]]
    ids = [index for group in saved["param_groups"] for index in group["params"]]
    state, changed = dict(saved["state"]), []
    for index, param in zip(ids, params):
        entry = state.get(index, {})
        if "exp_avg" in entry and entry["exp_avg"].shape != param.shape:
            name = names.get(id(param), "")
            state[index] = {key: convert_effect_rows(value, name) if torch.is_tensor(value) and value.ndim else value
                            for key, value in entry.items()}
            changed.append(name)
    if changed:
        saved = dict(saved, state=state)
        print(json.dumps(dict(converted_optimizer_state=changed)), flush=True)
    optimizer.load_state_dict(saved)


def mull_head_lr_scale(args, iteration):
    """--mull-head-lr-mult for the mulligan head, decaying linearly to 1 over --mull-head-lr-decay-iters (0: constant)."""
    mult, span = getattr(args, "mull_head_lr_mult", 1.0), getattr(args, "mull_head_lr_decay_iters", 0)
    if span <= 0:
        return mult
    return 1.0 + (mult - 1.0) * max(0.0, 1.0 - (iteration - 1) / span)


def reference_policy_kl(init_logits, logits, mask):
    init_logp = policy_log_probs(init_logits, mask)
    init_probs = init_logp.exp() * mask
    logp = policy_log_probs(logits, mask)
    return torch.where(mask, init_probs * (init_logp - logp), 0.0).sum(-1)


def value_ft_targets(games, targets, init_value_logit, args):
    fair = targets["outcome"].clone()
    if not args.td_weight:
        return fair

    old_values = init_value_logit.detach().float().sigmoid().tolist()
    by_game_seat = defaultdict(list)
    for row, game_index, step_index in targets["step_rows"]:
        step = games[game_index]["Steps"][step_index]
        by_game_seat[game_index, step["Seat"]].append((row, step))
    for (game_index, seat), entries in by_game_seat.items():
        rows, steps = zip(*entries)
        reward = outcome(games[game_index], seat)
        base = np.array([old_values[row] if step.get("OldValueProb") is None else step["OldValueProb"]
                         for row, step in entries], dtype=np.float32)
        td = turn_gae(steps, base, reward, args.lam_turn, 0.0) + base
        fair[list(rows)] = fair.new_tensor((1 - args.td_weight) * reward + args.td_weight * td)

    if targets["eot_rows"]:
        apply_eot_td_targets(fair, games, targets["eot_rows"], old_values, args)
    return fair.clamp_(0, 1)


class ValueFeatures:
    """Everything value-ft needs of each game once the trunk is frozen: the value heads' inputs (state_rep, menu), the
    initial value logit and the row targets. The trunk then runs once per game instead of once per game and epoch.
    Games are looked up by shard and offset, so an epoch can still draw them in any order and batch them the same way."""

    def __init__(self, blocks, games, policy):
        self.blocks, self.games, self.policy = blocks, games, policy

    @staticmethod
    def name(entry):
        return entry.path.name, entry.offset

    def batch(self, entries, device):
        places = [self.games[self.name(entry)] for entry in entries]
        rows = {key: torch.cat([self.blocks[block][key][start:stop] for block, start, stop in places]).to(
            device, non_blocking=True) for key in self.blocks[0]}
        empty = rows["kind"].new_zeros(0)
        return dict(rows, policy_rows=empty, private_rows=empty)

    def bytes(self):
        return sum(value.numel() * value.element_size() for block in self.blocks for value in block.values())

    @classmethod
    @torch.no_grad()
    def extract(cls, model, train_index, val_index, args, loader):
        """One pass of the initial model over all games. policy holds the validation games' policy metric sums, which
        cannot change either."""
        model.eval()
        blocks, games, policy = [], {}, defaultdict(float)
        started = reported = time.time()
        total, need_games = len(train_index) + len(val_index), args.td_weight > 0
        for index, validation in ((val_index, True), (train_index, False)):
            groups = list(batches(index, args.batch_games))
            results = loader(groups, args.device, privileged=False, keep_games=need_games)
            for group, (inputs, targets, *rest) in zip(groups, results, strict=True):
                with autocast(args):
                    output = model.forward_game_trajectory(*inputs, predict_hand=True)
                rep = output["state_rep"]
                block = dict(rep=rep, init_logit=output["value_logit"],
                             target=value_ft_targets(rest[0] if rest else None, targets, output["value_logit"], args),
                             **{key: targets[key] for key in ("outcome", "weights", "hp", "turns", "kind")})
                if model.value_menu is not None:
                    menu = output.get("menu")
                    block["menu"] = rep.new_zeros(len(rep), model.config.policy_hidden) if menu is None else menu
                offsets = targets["row_offsets"]
                for entry, start, stop in zip(group, offsets[:-1], offsets[1:], strict=True):
                    games[cls.name(entry)] = (len(blocks), start, stop)
                blocks.append({key: value.cpu() for key, value in block.items()})
                if validation and len(targets["policy_rows"]):
                    logits, nll, _ = bc_policy(output, inputs[0], targets, args)
                    policy["val_policy_ce"] += nll.sum(dtype=torch.float64).item()
                    policy["val_policy_top1"] += (logits.argmax(-1) == targets["chosen"]).sum().item()
                    policy["rows"] += len(nll)
                if time.time() - reported > 60:
                    reported = time.time()
                    print(json.dumps(dict(feature_games=len(games), of=total, elapsed=round(reported - started, 1))),
                          flush=True)
        if len(games) != total:
            raise ValueError("Two data shards share a file name; the feature cache cannot tell their games apart")
        features = cls(blocks, games, dict(policy))
        print(json.dumps(dict(feature_games=len(games), rows=sum(len(block["kind"]) for block in blocks),
                              gb=round(features.bytes() / 1e9, 2), elapsed=round(time.time() - started, 1))), flush=True)
        return features

    @staticmethod
    def key(model, train_index, val_index, args):
        """What the cached values depend on. The learning rate, epochs, batch order and loss weights are not in it."""
        digest = hashlib.sha256()
        for index in (train_index, val_index):
            for entry in sorted(index, key=lambda entry: (str(entry.path), entry.offset)):
                digest.update(f"{entry.path}:{entry.offset}:{entry.seed};".encode())
            digest.update(b"|")
        options = ("bf16", "in_turn_vf_weight", "eot_vf_weight", "turn0_weight", "td_weight", "lam_turn",
                   "eot_mask_version", "mask_eot_dead_features", "label_smoothing", "soft_kl_weight")
        return dict(version=1, init=file_sha256(args.init), games=digest.hexdigest(),
                    value_menu=model.value_menu is not None, **{name: getattr(args, name, None) for name in options})

    def save(self, path, key):
        temporary = path.with_name(path.name + ".tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(dict(key=key, blocks=self.blocks, games=self.games, policy=self.policy), temporary)
            temporary.replace(path)
        except (OSError, RuntimeError) as error:  # a full disk must not cost the run its features
            temporary.unlink(missing_ok=True)
            print(json.dumps(dict(feature_cache_not_saved=str(path), error=str(error)[:300])), flush=True)

    @classmethod
    def load(cls, path, key):
        """The features saved at path, or None when there are none or they belong to other settings."""
        if not path.is_file():
            return None
        stored = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        changed = [name for name in key if stored["key"].get(name) != key[name]]
        print(json.dumps(dict(feature_cache=str(path), **(dict(rebuild_because=changed) if changed else {}))), flush=True)
        return None if changed else cls(stored["blocks"], stored["games"], stored["policy"])


@torch.no_grad()
def validate_value_ft(model, init_policy, val_index, args, loader, features=None):
    model.eval()
    sums, counts = defaultdict(float), defaultdict(int)
    labels, scores = [], []
    groups = batches(val_index, args.batch_games)
    for inputs, targets in (loader(groups, args.device, privileged=False, keep_games=False) if features is None else
                            ((None, features.batch(group, args.device)) for group in groups)):
        with autocast(args):
            if features is None:
                output = model.forward_game_trajectory(*inputs)
                init_out = init_policy.forward_game_trajectory(*inputs)
            else:
                output = model.value_outputs(targets["rep"], targets.get("menu"))
                init_out = dict(value_logit=targets["init_logit"])
        values = output["value_logit"]
        vf = F.binary_cross_entropy_with_logits(values, targets["outcome"], reduction="none")
        for kind, key in enumerate(("val_step_vf", "val_eot_vf", "val_turn0_vf")):
            select = targets["kind"] == kind
            losses = vf[select]
            sums[key] += losses.sum(dtype=torch.float64).item()
            counts[key] += len(losses)
            if kind == 1:
                eot_outcomes = targets["outcome"][select]
                eot_logits = values[select].float()
                labels.extend(eot_outcomes.tolist())
                scores.extend(eot_logits.tolist())
                drift = (eot_logits - init_out["value_logit"][select].float()).square()
                brier = (eot_logits.sigmoid() - eot_outcomes).square()
                for metric, errors in (("val_value_anchor_mse", drift), ("val_eot_brier", brier)):
                    sums[metric] += errors.sum(dtype=torch.float64).item()
                    counts[metric] += len(errors)
        rows = targets["policy_rows"]
        if len(rows):
            kl = reference_policy_kl(init_out["policy_logits"][rows], output["policy_logits"][rows],
                                     inputs[0]["act_mask"][rows])
            sums["val_policy_kl"] += kl.sum(dtype=torch.float64).item()
            logits, nll, _ = bc_policy(output, inputs[0], targets, args)
            sums["val_policy_ce"] += nll.sum(dtype=torch.float64).item()
            sums["val_policy_top1"] += (logits.argmax(-1) == targets["chosen"]).sum().item()
            for key in ("val_policy_kl", "val_policy_ce", "val_policy_top1"):
                counts[key] += len(rows)
    if features is not None:  # the frozen policy: KL 0, the rest measured once
        for key in ("val_policy_kl", "val_policy_ce", "val_policy_top1"):
            sums[key], counts[key] = features.policy.get(key, 0.0), features.policy.get("rows", 0)
    metrics = {key: sums[key] / counts[key] if counts[key] else None
               for key in ("val_step_vf", "val_eot_vf", "val_turn0_vf",
                           "val_value_anchor_mse", "val_eot_brier",
                           "val_policy_kl", "val_policy_ce", "val_policy_top1")}
    metrics["val_eot_auc"] = binary_auc(labels, scores)
    return metrics


def train_value_ft(args):
    train_index, val_index = index_value_games(args.data_dirs, args.val_mod, val_paths=args.val_dirs)
    eot_mask_version = getattr(args, "eot_mask_version", None)
    mask_override = True if eot_mask_version in (2, 3) or getattr(args, "mask_eot_dead_features", False) else None
    model, vocab = load_checkpoint(args.init, args.device,
                                   mask_eot_dead_features=mask_override,
                                   eot_mask_version=eot_mask_version, attach_value_menu=getattr(args, "value_menu", False))
    check_feature_layout(model.config, [*args.data_dirs, *(args.val_dirs or [])])
    if args.omniscient_critic is True and model.priv_critic is None:
        raise ValueError("--omniscient-critic requires a checkpoint with the auxiliary head")
    init_policy = deepcopy(model).eval().requires_grad_(False)
    metadata = checkpoint_metadata(args.init)  # without feature_vocab the result would play by r12a's rules
    if args.freeze_trunk:
        for name, parameter in model.named_parameters():
            if not name.startswith(("value_head.", "value_menu.", "priv_critic.")):
                parameter.requires_grad_(False)
    elif args.freeze_policy_delta:
        for name, parameter in model.named_parameters():
            if name.startswith(("pol_act.", "pol_head1.", "pol_head2.",
                                "delta_head.", "delta_adv_head.", "delta_xattn.")):
                parameter.requires_grad_(False)
    privileged = model.priv_critic is not None and args.omniscient_critic is not False
    use_policy_kl = not args.freeze_trunk and args.policy_kl_weight > 0
    use_value_reference = args.td_weight > 0 or args.value_anchor_weight > 0
    # Frozen trunk and no loss that needs more of the model than the value heads: compute their inputs once.
    cacheable = args.freeze_trunk and model.priv_critic is None and not args.policy_bc_weight
    if args.cache_features and not cacheable:
        raise ValueError("--cache-features needs --freeze-trunk, no privileged critic and no --policy-bc-weight")
    use_cache = cacheable if args.cache_features is None else args.cache_features
    features = cache_key = None
    if use_cache and args.feature_cache:
        cache_key = ValueFeatures.key(model, train_index, val_index, args)
        features = ValueFeatures.load(args.feature_cache, cache_key)
    optimizer = online_optimizer(model, args.lr, args.wd)
    rng = random.Random(args.seed)
    started = time.time()
    best = math.inf
    print(json.dumps(dict(train_games=len(train_index), val_games=len(val_index), loader_workers=args.loader_workers)),
          flush=True)
    with (args.out / "value-ft-log.jsonl").open("w", encoding="utf-8") as log, \
            BatchLoader(vocab, args, model.config, 0 if features else args.loader_workers, privileged=privileged,
                        keep_games=True) as loader:
        if use_cache and features is None:
            features = ValueFeatures.extract(model, train_index, val_index, args, loader)
            loader.close()
            if args.feature_cache:
                features.save(args.feature_cache, cache_key)
        pre = validate_value_ft(model, init_policy, val_index, args, loader, features)
        print(json.dumps(dict(epoch=0, elapsed=round(time.time() - started, 1), **pre)), flush=True)
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(train_index)
            fraction = (epoch - 1) / max(1, args.epochs - 1)
            lr = schedule(args.lr, args.lr * args.lr_min_frac, fraction)
            for group in optimizer.param_groups:
                group["lr"] = lr
            if args.freeze_trunk:
                model.eval()
                model.value_head.train()
                if model.priv_critic is not None:
                    model.priv_critic.train()
            else:
                model.train()

            sums = defaultdict(float)
            updates = 0
            groups = batches(train_index, args.batch_games)
            for inputs, targets, games in (loader(groups, args.device) if features is None else
                                           ((None, features.batch(group, args.device), None) for group in groups)):
                rows = targets["policy_rows"]
                batch_policy_kl = use_policy_kl and len(rows) > 0
                init_value_logit = None
                if features is not None:
                    init_value_logit, fair_target = targets["init_logit"], targets["target"]
                else:
                    if use_value_reference or batch_policy_kl:
                        with torch.no_grad(), autocast(args):
                            init_out = init_policy.forward_game_trajectory(*inputs)
                        init_value_logit = init_out["value_logit"]
                    fair_target = value_ft_targets(games, targets, init_value_logit, args)
                with autocast(args):
                    output = (model.forward_game_trajectory(*inputs, privileged=privileged) if features is None else
                              model.value_outputs(targets["rep"], targets.get("menu")))
                    vf = F.binary_cross_entropy_with_logits(output["value_logit"], fair_target,
                                                            reduction="none")
                    vf_loss = weighted_mean(vf, targets["weights"])
                    aux = weighted_mean(auxiliary_loss(output, targets), targets["weights"])
                    zero = vf_loss.new_zeros(())
                    private_rows = targets["private_rows"]
                    priv_loss = (F.binary_cross_entropy_with_logits(output["priv_value_logit"][private_rows],
                                                                   fair_target[private_rows])
                                 if len(private_rows) else zero)
                pol_kl = pol_bc = zero
                if batch_policy_kl:
                    pol_kl = reference_policy_kl(init_out["policy_logits"][rows], output["policy_logits"][rows],
                                                 inputs[0]["act_mask"][rows]).mean()
                loss = (vf_loss + args.aux_weight * aux + args.priv_vf_weight * priv_loss
                        + args.policy_kl_weight * pol_kl)
                anchor_mse = zero
                if args.value_anchor_weight > 0:
                    anchor_mse = F.mse_loss(output["value_logit"].float(), init_value_logit.float())
                    loss = loss + args.value_anchor_weight * anchor_mse
                if args.policy_bc_weight > 0 and len(rows):
                    pol_bc = bc_policy(output, inputs[0], targets, args)[2].mean()
                    loss = loss + args.policy_bc_weight * pol_bc
                optimize(model, optimizer, loss)
                for key, term in (("train_vf_loss", vf_loss), ("train_aux_loss", aux),
                                  ("train_priv_loss", priv_loss), ("train_policy_kl", pol_kl),
                                  ("train_policy_bc", pol_bc), ("train_value_anchor_mse", anchor_mse)):
                    sums[key] += term.item()
                updates += 1

            post = validate_value_ft(model, init_policy, val_index, args, loader, features)
            metrics = {key: total / updates for key, total in sums.items()}
            metrics.update(epoch=epoch, lr=lr, train_games=len(train_index), val_games=len(val_index),
                           time=time.strftime("%Y-%m-%dT%H:%M:%S"), elapsed=round(time.time() - started, 1))
            metrics.update({f"{phase}_{key}": value for phase, data in (("pre", pre), ("post", post))
                            for key, value in data.items()})
            line = json.dumps(metrics, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            save_checkpoint(args.out / f"epoch-{epoch:04d}.pt", model, vocab, epoch=epoch, **metadata)
            if post["val_eot_vf"] < best:
                best = post["val_eot_vf"]
                save_checkpoint(args.out / "best.pt", model, vocab, epoch=epoch, **metadata)
    save_checkpoint(args.out / "final.pt", model, vocab, epoch=args.epochs, **metadata)


DELTA_SCALE_BLENDS = {"blend_q_v63": ("v63_static", "search_q"),
                      "blend_v5_v63": ("v5_rollout", "v63_static"),
                      "blend_static_minimax": ("v63_static", "v63_minimax"),
                      "blend_static_reply_raw": ("v63_static", "v63_reply_raw"),
                      "blend_static_neural_reply": ("v63_static", "neural_reply"),
                      "blend_q_neural_reply": ("search_q", "neural_reply")}
DELTA_TEACHERS = ("search_q", "neural_h", "v63_static", "v63_deep", "blend_v_v63", "blend_q_v63",
                  "v63_minimax", "v63_reply_raw", "blend_static_minimax", "blend_static_reply_raw",
                  "neural_reply", "blend_static_neural_reply", "blend_q_neural_reply",
                  "v5_rollout", "blend_v5_v63")


def delta_aux_teacher(args):
    return getattr(args, "delta_aux_teacher", None) if getattr(args, "delta_aux_weight", 0) > 0 else None


def delta_teacher_score(cand, teacher, weight):
    if cand["IsTerminal"]:
        return None
    if teacher == "search_q":
        score = cand.get("SearchQ")
    else:
        field = {"neural_h": "TeacherH", "v63_static": "TeacherV63Static",
                 "v63_deep": "TeacherV63Deep", "blend_v_v63": "TeacherV63Static",
                 "v63_minimax": "TeacherV63Minimax", "v63_reply_raw": "TeacherV63ReplyRaw",
                 "neural_reply": "TeacherNeuralReply", "v5_rollout": "TeacherV5Rollout"}[teacher]
        score = cand.get(field)
        if score is not None and teacher in ("neural_h", "blend_v_v63"):
            score = cand["VLogit"] + weight * score
    return score if score is not None and math.isfinite(score) and abs(score) < 1e5 else None


class DeltaGroup(NamedTuple):
    root_state: dict
    events: list
    cursor: int
    candidates: list
    weight: float = 1.0


class DeltaGame(NamedTuple):
    path: Path
    offset: int
    seed: int
    n_groups: int


def delta_groups(game, args, *, teacher=None):
    teacher = args.delta_teacher if teacher is None else teacher
    weight = args.delta_teacher_lambda
    blend = DELTA_SCALE_BLENDS.get(teacher)
    if blend and not 0 <= weight <= 1:
        raise ValueError("--delta-teacher-lambda must be in [0, 1] for scale-matched blends")
    normalize = getattr(args, "delta_turn_normalize", False)
    valid_groups = []
    counts = defaultdict(int)
    for group in game.get("SiblingGroups") or ():
        seat, cursor = group["Seat"], group["RootEventCursor"]
        if seat not in (1, 2):
            raise ValueError(f"Invalid sibling seat in seed {game['Seed']}")
        events = game[f"EventsSeat{seat}"]
        if type(cursor) is not int or not 0 <= cursor <= len(events):
            raise ValueError(f"Invalid RootEventCursor in seed {game['Seed']}, seat {seat}")
        raw_weight = group.get("GroupWeight", 1.0)
        group_weight = 1.0 if raw_weight is None else float(raw_weight)
        if not math.isfinite(group_weight) or group_weight <= 0:
            raise ValueError(f"Invalid GroupWeight in seed {game['Seed']}, seat {seat}")
        if blend:
            first, second = blend
            matched = []
            for cand in group["Candidates"]:
                base = delta_teacher_score(cand, first, weight)
                other = delta_teacher_score(cand, second, weight)
                if base is not None and other is not None:
                    matched.append((cand, base, other))
            if len(matched) < 2:
                continue
            _, base_scores, other_scores = zip(*matched)
            base_std, other_std = pstdev(base_scores), pstdev(other_scores)
            if weight and min(base_std, other_std) > 1e-6:
                base_mean, other_mean = mean(base_scores), mean(other_scores)
                scale = base_std / other_std
                scores = [(cand, (1 - weight) * base + weight * (base_mean + (other - other_mean) * scale))
                          for cand, base, other in matched]
            else:
                scores = [(cand, base) for cand, base, _ in matched]
        else:
            scores = [(cand, delta_teacher_score(cand, teacher, weight)) for cand in group["Candidates"]]
        candidates = [(cand["EotState"], cand["DeltaEvents"], score) for cand, score in scores if score is not None]
        if len(candidates) >= 2:
            root = group["RootState"]
            sibling = DeltaGroup(root, events, cursor, candidates, weight=group_weight)
            if normalize:
                key = seat, group.get("Turn", root.get("Turn", 0))
                valid_groups.append((key, sibling))
                counts[key] += 1
            else:
                yield sibling
    for key, sibling in valid_groups:
        yield sibling._replace(weight=sibling.weight / counts[key])


def index_delta_games(paths, args):
    train, val = [], []
    aux_teacher = delta_aux_teacher(args)
    for path in map(Path, paths):
        is_dir = path.is_dir()
        files = game_directory_files(path) if is_dir else [path]
        found = False
        for file in files:
            with file.open("rb") as stream:
                while True:
                    offset = stream.tell()
                    raw = stream.readline()
                    if not raw:
                        break
                    line = raw.decode("utf-8-sig" if offset == 0 else "utf-8")
                    if not line.strip():
                        continue
                    game = json.loads(line)
                    if game["Winner"] in (0, 1, 2):
                        found = True
                        n_groups = sum(1 for _ in delta_groups(game, args))
                        if n_groups or (aux_teacher and any(delta_groups(game, args, teacher=aux_teacher))):
                            seed = game["Seed"]
                            (train if seed % 10 else val).append(DeltaGame(file, offset, seed, n_groups))
                    del game
        if not found and is_dir:
            raise ValueError(f"No game records found in {path} (expected games.jsonl or JSONL shards)")
    return train, val


def pack_delta_groups(groups, vocab, device, config):
    roots, candidates, root_histories, eot_histories = [], [], [], []
    teacher, offsets, indices = [], [0], []
    width = min(256, config.max_events)
    global_strip_ids, eot_strip_ids = eot_mask_tag_ids(vocab, config)
    for root_index, (root, events, cursor, siblings, _) in enumerate(groups):
        prefix = events[max(0, cursor - width):cursor]
        root_row = encode_state({"State": root}, vocab, actions=False, config=config)
        roots.append(strip_global_dead_tags_row(root_row, global_strip_ids, version=config.eot_mask_version))
        root_histories.append(encode_events(prefix, vocab))
        for state, delta, score in siblings:
            row = encode_state({"State": state}, vocab, actions=False, config=config)
            if config.mask_eot_dead_features:
                row = mask_eot_dead_features_row(row, version=config.eot_mask_version, strip_ids=eot_strip_ids)
            candidates.append(row)
            eot_histories.append(encode_events((prefix + delta)[-width:], vocab))
            teacher.append(score)
            indices.append(root_index)
        offsets.append(len(teacher))
    batch = pack_states(roots + candidates, device, config=config) | pack_history(root_histories + eot_histories, device)
    return batch, offsets, torch.as_tensor(indices, device=device), torch.as_tensor(teacher, device=device, dtype=torch.float32)


def delta_listwise(advantages, teacher, offsets, teacher_tau, student_tau, metrics=False, group_weights=None):
    losses = []
    top1 = pair_hits = pairs = 0
    for lo, hi in zip(offsets, offsets[1:]):
        a, t = advantages[lo:hi], teacher[lo:hi]
        p = F.softmax((t - t.max()) / teacher_tau, dim=0)
        losses.append(-(p * F.log_softmax(a / student_tau, dim=0)).sum())
        if metrics:
            top1 += int(a.argmax() == t.argmax())
            i, j = torch.triu_indices(len(t), len(t), offset=1, device=t.device)
            difference = t[i] - t[j]
            valid = difference.abs() > 1e-4
            pairs += int(valid.sum())
            pair_hits += int((valid & ((a[i] - a[j]) * difference > 0)).sum())
    losses = torch.stack(losses)
    if group_weights is None:
        loss = losses.mean()
    else:
        w = torch.as_tensor(group_weights, device=advantages.device, dtype=advantages.dtype)
        loss = (losses * w).sum() / w.sum()
    return loss, top1, pair_hits, pairs


def delta_sibling_loss(model, groups, vocab, args, metrics=False, *, teacher_tau=None):
    batch, offsets, root_indices, teacher = pack_delta_groups(groups, vocab, args.device, model.config)
    n_roots = len(groups)
    with autocast(args):
        out = model(batch, return_rep=True)
        rep = out["state_rep"]
        tokens = ()
        if model.delta_xattn is not None:
            tok, mask = out["tok_rep"], out["tok_mask"]
            tokens = (tok[:n_roots][root_indices], mask[:n_roots][root_indices], tok[n_roots:], mask[n_roots:])
        advantages = model.predict_delta_adv(rep[:n_roots][root_indices], rep[n_roots:], *tokens)
    tau = args.delta_teacher_tau if teacher_tau is None else teacher_tau
    group_weights = None
    if getattr(args, "delta_turn_normalize", False) or any(g.weight != 1.0 for g in groups):
        group_weights = [g.weight for g in groups]
    return delta_listwise(advantages, teacher, offsets, tau, args.delta_student_tau, metrics,
                          group_weights=group_weights)


def delta_aux_validation_metrics(args, primary_loss, loss_sum, weight_sum, hits, pairs):
    aux_loss = loss_sum / weight_sum if weight_sum else None
    weighted = [weight * loss for weight, loss in ((args.delta_w_adv, primary_loss),
                                                   (args.delta_aux_weight, aux_loss)) if weight and loss is not None]
    return dict(val_aux_list_loss=aux_loss, val_aux_pair_acc=hits / pairs if pairs else None,
                val_delta_loss=sum(weighted) if weighted else None)


def backward_delta_groups(model, groups, vocab, args, weight, *, teacher_tau=None):
    loss_sum = 0.0
    total_weight = sum(g.weight for g in groups)
    for chunk in batches(groups, args.delta_max_groups_per_step):
        loss, _, _, _ = delta_sibling_loss(model, chunk, vocab, args, teacher_tau=teacher_tau)
        chunk_weight = sum(g.weight for g in chunk)
        fraction = chunk_weight / total_weight
        (weight * fraction * loss).backward()
        loss_sum += fraction * loss.item()
        del loss
    return loss_sum


def has_trajectory(game):
    return bool(game.get("EotSamples") or game.get("Steps"))


def delta_trajectory_losses(model, init_policy, games, vocab, args, *, measure_anchor=False):
    inputs, targets = trajectory_batch(games, vocab, args.device, args, config=model.config)
    rows = targets["policy_rows"]
    use_kl = init_policy is not None and args.policy_kl_weight > 0 and not args.freeze_trunk and len(rows) > 0
    use_anchor = init_policy is not None and (args.value_anchor_weight > 0 or measure_anchor)
    with autocast(args):
        output = model.forward_game_trajectory(*inputs)
        vf = F.binary_cross_entropy_with_logits(output["value_logit"], targets["outcome"], reduction="none")
        vf_loss = weighted_mean(vf, targets["weights"])
        aux = weighted_mean(auxiliary_loss(output, targets), targets["weights"])
        if use_kl or use_anchor:
            with torch.no_grad():
                reference = init_policy.forward_game_trajectory(
                    *reference_trajectory_inputs(init_policy, model.config, inputs, games, vocab, args))
        val_anchor_mse = (F.mse_loss(output["value_logit"], reference["value_logit"], reduction="none")
                          if use_anchor else vf.new_empty(0))
        val_anchor_loss = val_anchor_mse.mean() if use_anchor else None
    kl = (reference_policy_kl(reference["policy_logits"][rows], output["policy_logits"][rows],
                              inputs[0]["act_mask"][rows]) if use_kl else vf.new_empty(0))
    eot = targets["kind"] == 1
    return vf_loss, aux, kl, val_anchor_loss, val_anchor_mse, (vf[eot], targets["outcome"][eot], output["value_logit"][eot])


@torch.no_grad()
def validate_delta_ft(model, init_policy, val_index, vocab, args, total_val_groups):
    model.eval()
    aux_teacher = delta_aux_teacher(args)
    list_sum = list_weight_sum = top1 = pair_hits = pairs = 0
    aux_list_sum = aux_weight_sum = aux_hits = aux_pairs = 0
    labels, scores = [], []
    eot_vf = kl_sum = kl_count = 0
    anchor_sum = anchor_count = 0
    groups, aux_groups, games = [], [], []
    chunk_size = max(args.batch_games * 4, 32)
    for start in range(0, len(val_index), chunk_size):
        end = start + chunk_size
        chunk = load_indexed_games(val_index[start:end])
        groups.extend(group for game in chunk for group in delta_groups(game, args))
        # Carry partial batches across chunks to keep validation batches identical.
        last_chunk = end >= len(val_index)
        group_limit = len(groups) if last_chunk else len(groups) // args.batch_groups * args.batch_groups
        for group_batch in batches(groups[:group_limit], args.batch_groups):
            loss, top, hits, count = delta_sibling_loss(model, group_batch, vocab, args, metrics=True)
            chunk_weight = sum(g.weight for g in group_batch)
            list_sum += chunk_weight * loss.item()
            list_weight_sum += chunk_weight
            top1 += top
            pair_hits += hits
            pairs += count
            del group_batch
        del groups[:group_limit]
        if aux_teacher:
            aux_groups.extend(group for game in chunk for group in delta_groups(game, args, teacher=aux_teacher))
            aux_limit = len(aux_groups) if last_chunk else len(aux_groups) // args.batch_groups * args.batch_groups
            for group_batch in batches(aux_groups[:aux_limit], args.batch_groups):
                loss, _, hits, count = delta_sibling_loss(model, group_batch, vocab, args, metrics=True,
                                                         teacher_tau=args.delta_aux_tau)
                chunk_weight = sum(g.weight for g in group_batch)
                aux_list_sum += chunk_weight * loss.item()
                aux_weight_sum += chunk_weight
                aux_hits += hits
                aux_pairs += count
            del aux_groups[:aux_limit]
        games.extend(game for game in chunk if has_trajectory(game))
        game_limit = len(games) if last_chunk else len(games) // args.batch_games * args.batch_games
        for game_batch in batches(games[:game_limit], args.batch_games):
            _, _, kl, _, anchor_mse, (losses, outcomes, logits) = delta_trajectory_losses(
                model, init_policy, game_batch, vocab, args, measure_anchor=True)
            eot_vf += losses.sum().item()
            labels.extend(outcomes.tolist())
            scores.extend(logits.tolist())
            kl_sum += kl.sum().item()
            kl_count += len(kl)
            anchor_sum += anchor_mse.sum().item()
            anchor_count += anchor_mse.numel()
            del game_batch
        del games[:game_limit]
        del chunk
    metrics = dict(val_list_loss=list_sum / list_weight_sum if list_weight_sum else None,
                   val_top1_acc=top1 / total_val_groups if total_val_groups else None,
                   val_pair_acc=pair_hits / pairs if pairs else None,
                   val_eot_vf=eot_vf / len(labels) if labels else None,
                   val_eot_auc=binary_auc(labels, scores) if labels else None,
                   val_policy_kl=kl_sum / kl_count if kl_count else None,
                   val_value_anchor_mse=anchor_sum / anchor_count if anchor_count else None)
    if aux_teacher:
        metrics.update(delta_aux_validation_metrics(args, metrics["val_list_loss"], aux_list_sum,
                                                    aux_weight_sum, aux_hits, aux_pairs))
    return metrics


def train_delta_ft(args):
    eot_mask_version = getattr(args, "eot_mask_version", None)
    mask_override = True if eot_mask_version in (2, 3) or getattr(args, "mask_eot_dead_features", False) else None
    model, vocab = load_checkpoint(args.init, args.device, attach_delta_head=True, delta_arch=args.delta_arch,
                                   mask_eot_dead_features=mask_override,
                                   eot_mask_version=eot_mask_version)
    check_feature_layout(model.config, args.data)
    aux_teacher = delta_aux_teacher(args)
    init_policy = None
    if (args.policy_kl_weight and not args.freeze_trunk) or args.value_anchor_weight > 0:
        init_policy = deepcopy(model).eval().requires_grad_(False)
    train_value = bool(args.delta_w_vf or args.value_anchor_weight)
    if args.freeze_trunk:
        model.requires_grad_(False)
        model.delta_adv_head.requires_grad_(True)
        if model.delta_xattn is not None:
            model.delta_xattn.requires_grad_(True)
        if train_value:
            model.value_head.requires_grad_(True)
    optimizer = online_optimizer(model, args.lr)
    train_index, val_index = index_delta_games(args.data, args)
    total_train_groups = sum(entry.n_groups for entry in train_index)
    total_val_groups = sum(entry.n_groups for entry in val_index)
    if not train_index or not val_index:
        raise ValueError("Delta fine-tuning requires usable groups in both train and validation seed splits")
    chunk_size = max(args.batch_games * 4, 32)
    rng = random.Random(args.seed)
    best = (-math.inf, -math.inf)
    with (args.out / "delta-ft-log.jsonl").open("w", encoding="utf-8") as log, \
            BatchLoader(vocab, args, model.config, args.loader_workers) as loader:
        for epoch in range(1, args.epochs + 1):
            rng.shuffle(train_index)
            lr = schedule(args.lr, args.lr * args.lr_min_frac, (epoch - 1) / max(1, args.epochs - 1))
            for group in optimizer.param_groups:
                group["lr"] = lr
            model.train(not args.freeze_trunk)
            model.delta_adv_head.train()
            if model.delta_xattn is not None:
                model.delta_xattn.train()
            model.value_head.train(train_value or not args.freeze_trunk)
            list_sum = list_weight_sum = aux_list_sum = aux_weight_sum = 0
            chunks = loader.delta_chunks(batches(train_index, chunk_size), aux_teacher,
                                         train_value or init_policy is not None)
            for traj_games, groups, aux_groups in chunks:
                rng.shuffle(groups)
                if aux_teacher:
                    rng.shuffle(aux_groups)
                for group_batch, aux_batch in zip_longest(batches(groups, args.batch_groups),
                                                          batches(aux_groups, args.batch_groups)):
                    loss = None
                    if group_batch:
                        list_loss, _, _, _ = delta_sibling_loss(model, group_batch, vocab, args)
                        batch_weight = sum(g.weight for g in group_batch)
                        list_sum += batch_weight * list_loss.item()
                        list_weight_sum += batch_weight
                        loss = args.delta_w_adv * list_loss
                    if aux_batch:
                        aux_loss, _, _, _ = delta_sibling_loss(model, aux_batch, vocab, args, teacher_tau=args.delta_aux_tau)
                        batch_weight = sum(g.weight for g in aux_batch)
                        aux_list_sum += batch_weight * aux_loss.item()
                        aux_weight_sum += batch_weight
                        weighted_aux = args.delta_aux_weight * aux_loss
                        loss = weighted_aux if loss is None else loss + weighted_aux
                    if traj_games:
                        mini_games = rng.sample(traj_games, min(args.batch_games, len(traj_games)))
                        vf, aux, kl, val_anchor_loss, _, _ = delta_trajectory_losses(
                            model, init_policy, mini_games, vocab, args)
                        del mini_games
                        if args.delta_w_vf:
                            loss = loss + args.delta_w_vf * vf + args.aux_weight * aux
                        if len(kl):
                            loss = loss + args.policy_kl_weight * kl.mean()
                        if args.value_anchor_weight > 0:
                            loss = loss + args.value_anchor_weight * val_anchor_loss
                    optimize(model, optimizer, loss)
                    del loss
                del groups, aux_groups, traj_games
            metrics = validate_delta_ft(model, init_policy, val_index, vocab, args, total_val_groups)
            metrics.update(epoch=epoch, lr=lr, train_list_loss=list_sum / list_weight_sum if list_weight_sum else None,
                           train_groups=total_train_groups, val_groups=total_val_groups)
            if aux_teacher:
                metrics["train_aux_list_loss"] = aux_list_sum / aux_weight_sum if aux_weight_sum else None
            if args.delta_turn_normalize:
                metrics["delta_turn_normalize"] = True
            line = json.dumps(metrics, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            save_checkpoint(args.out / f"epoch-{epoch:04d}.pt", model, vocab, epoch=epoch)
            accuracy, list_loss = metrics["val_pair_acc"], metrics["val_list_loss"]
            if list_loss is None:
                accuracy, list_loss = metrics["val_aux_pair_acc"], metrics["val_aux_list_loss"]
            rank = (-1 if accuracy is None else accuracy, -list_loss)
            if rank > best:
                best = rank
                save_checkpoint(args.out / "best.pt", model, vocab, epoch=epoch)
    save_checkpoint(args.out / "final.pt", model, vocab, epoch=args.epochs)


HAND_SOURCE_NAMES = {0: "none", 3: "draw", 4: "generated_other", 5: "returned", 6: "unknown", 7: "kept_opening",
                     8: "mulligan_in", 9: "turn_draw", 10: "discover", 11: "copy", 12: "random"}
DELTA6_NAMES = ("mana", "own_ehp", "opp_ehp", "own_minions", "opp_minions", "own_hand")
EFFECT_NAMES = ("mana_left", "own_ehp", "opp_ehp", "own_minions", "opp_minions", "own_hand", "own_attack", "opp_attack",
                "own_board_hp", "opp_board_hp", "opp_hand")


def delta_names(labels):
    return DELTA6_NAMES if labels == 6 else EFFECT_NAMES


def hand_label_rows(model, output, targets, batch, limit=None):
    """Per-label hand-head outputs: CE, top-1/top-5 hits and the public source kind of each slot."""
    labels = targets["hand_targets"]
    if limit is not None and len(labels) > limit:
        labels = labels[torch.randperm(len(labels), device=labels.device)[:limit]]
    rows, positions, ids = labels.unbind(1)
    logits = model.hand_logits(output["tok_rep"][rows, positions], output["hand_table"])
    if model.config.hand_groups:
        logits = model.hand_candidates(logits, output["hand_public"], rows, positions)
        ids = ids.masked_fill(~model.hand_candidates.masks[0, ids], 0)
    keep = ids.ne(0)
    logits, ids, rows, positions = logits[keep], ids[keep] - 1, rows[keep], positions[keep]
    ce = F.cross_entropy(logits.float(), ids, reduction="none")
    top = logits.topk(min(5, logits.shape[1]), dim=-1).indices
    attrs = batch["tok_attrs"][rows, positions, 3:13]
    source = torch.where(attrs.gt(0).any(-1), attrs.float().argmax(-1) + 3, torch.zeros_like(rows))
    return ce, top[:, 0].eq(ids), top.eq(ids[:, None]).any(-1), source


def rule_predictions(model, output, targets):
    """Entity predictions [N, 9] and count predictions [M, 8] for the chosen action of each labelled step."""
    if "rule_entity_pred" in output:
        return output["rule_entity_pred"], output["rule_count_pred"]
    entities, rows = targets["rule_entities"], targets["rule_rows"]
    entity = model.rule_head(output["state_tokens"][entities[:, 0], entities[:, 1]].float(),
                             output["action_context"][entities[:, 0], entities[:, 2]].float(), entities[:, 4:6])
    counts = model.rule_head.counts(output["action_context"][rows[:, 0], rows[:, 1]].float()).float()
    return entity, counts


def rule_losses(model, output, targets, *, ignore=(), pos_weight=None, quiet_weight=1.0):
    """Per-task rule losses. Binary tasks use BCE on defined labels; changes and counts use smooth L1 in signed log.

    pos_weight maps a binary task to the weight of its positives (rare events). Steps where nothing changes are
    weighted by quiet_weight. Tasks in ignore get no loss (e.g. silence, too rare to learn).
    """
    entity, counts = rule_predictions(model, output, targets)
    losses = {}
    binary = targets["rule_binary"]
    row_weight = torch.where(targets["rule_entities"][:, 6].bool(), quiet_weight, 1.0).to(entity.dtype)
    step_weight = torch.where(targets["rule_quiet"], quiet_weight, 1.0).to(counts.dtype)

    def weighted(values, weights):
        return (values * weights).sum() / weights.sum().clamp_min(1e-6)

    for j, name in enumerate(RULE_BINARY):
        mask = binary[:, j] >= 0
        if name in ignore or not mask.any():
            continue
        truth = binary[mask, j].float()
        weights = row_weight[mask] * torch.where(truth > 0, (pos_weight or {}).get(name, 1.0), 1.0)
        losses[name] = weighted(F.binary_cross_entropy_with_logits(entity[mask, j], truth, reduction="none"), weights)
    for j, name in enumerate(RULE_REGRESS):
        mask = targets["rule_regress_mask"][:, j]
        if name not in ignore and mask.any():
            losses[name] = weighted(F.smooth_l1_loss(entity[mask, len(RULE_BINARY) + j],
                                                     signed_log(targets["rule_regress"][mask, j]), reduction="none"),
                                    row_weight[mask])
    if len(counts) and "counts" not in ignore:
        per_step = F.smooth_l1_loss(counts, signed_log(targets["rule_counts"]), reduction="none").mean(1)
        losses["counts"] = weighted(per_step, step_weight)
    return losses, entity, counts


def rule_options(args):
    return dict(ignore=tuple(getattr(args, "rules_ignore", ())), pos_weight=getattr(args, "rule_pos_weight", None),
                quiet_weight=getattr(args, "rules_quiet_weight", 1.0))


def rule_positive_weights(records, cap, reduce=None):
    """sqrt(negatives / positives) per binary task over the training labels, clipped to [1, cap].
    reduce: sums the [negatives, positives] counts over DDP ranks (all ranks then use the same weights)."""
    counts = defaultdict(lambda: [0, 0])
    for record in records:
        for outcome in record["Outcomes"]:
            if outcome is None:  # learnable-mulligan steps carry no label
                continue
            for row in outcome["Entities"]:
                kind = row[1]
                values = (*row[3:8], row[11] if kind < 2 else -1)
                for name, value in zip(RULE_BINARY, values):
                    if value >= 0:
                        counts[name][value == 1] += 1
    if reduce is not None:
        counts = dict(zip(RULE_BINARY, reduce([counts[name] for name in RULE_BINARY])))
    return {name: float(min(cap, max(1.0, math.sqrt(neg / pos)))) if pos else 1.0
            for name, (neg, pos) in counts.items()}


def aux_losses(model, inputs, targets, args, *, hand_limit=512):
    with autocast(args):
        output = model.forward_game_trajectory(*inputs, return_aux=True, predict_hand=model.config.hand_prediction)
    zero = output["value_logit"].new_zeros(()).float()
    losses = {}
    losses["delta6"] = delta_aux_loss(output, targets).float() if len(targets["delta_rows"]) else zero
    losses["hand"] = zero
    if model.config.hand_prediction and len(targets["hand_targets"]):
        ce, *_ = hand_label_rows(model, output, targets, inputs[0], hand_limit)
        losses["hand"] = ce.mean() if len(ce) else zero
    vf = F.binary_cross_entropy_with_logits(output["value_logit"].float(), targets["outcome"], reduction="none")
    losses["value"] = weighted_mean(vf, targets["weights"])
    losses["aux_hp_turns"] = weighted_mean(auxiliary_loss(output, targets).float(), targets["weights"])
    losses["rules"] = zero
    if model.rule_head is not None and len(targets["rule_entities"]):
        parts, *_ = rule_losses(model, output, targets, **rule_options(args))
        losses["rules"] = torch.stack(list(parts.values())).mean()
    return output, losses


def aux_total(losses, args):
    return (args.delta6_weight * losses["delta6"] + args.hand_aux_weight * losses["hand"]
            + args.value_weight * losses["value"] + args.aux_weight * losses["aux_hp_turns"]
            + args.rules_weight * losses["rules"])


def trunk_parameters(model):
    return [p for name, p in model.named_parameters()
            if p.requires_grad and name.startswith(("state_blocks.", "tok_proj.", "effects.", "cls_proj."))]


def gradient_report(model, losses, args):
    """Gradient norm of each weighted loss on the shared trunk, and the cosine between them."""
    params = trunk_parameters(model)
    if not params:
        return {}
    weights = dict(delta6=args.delta6_weight, hand=args.hand_aux_weight, value=args.value_weight,
                   aux_hp_turns=args.aux_weight, rules=args.rules_weight)
    grads = {}
    for name, weight in weights.items():
        loss = losses[name]
        if weight and loss.requires_grad:
            parts = torch.autograd.grad(weight * loss, params, retain_graph=True, allow_unused=True)
            grads[name] = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten().float()
                                     for g, p in zip(parts, params)])
    report = {f"grad_{name}": g.norm().item() for name, g in grads.items()}
    names = sorted(grads)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            report[f"grad_cos_{a}_{b}"] = F.cosine_similarity(grads[a], grads[b], dim=0).item()
    return report


@torch.no_grad()
def validate_aux(model, entries, vocab, args, outcomes=None, loader=None):
    model.eval()
    sums, counts = defaultdict(float), defaultdict(int)
    delta_abs = torch.zeros(model.config.effect_labels, dtype=torch.float64)
    by_source = defaultdict(lambda: [0.0, 0, 0, 0])
    rules = RuleMetrics()
    if loader is None:
        loader = BatchLoader(vocab, args, model.config, 0, outcomes=outcomes)
    for inputs, targets in loader(batches(entries, args.batch_games), args.device):
        output, losses = aux_losses(model, inputs, targets, args, hand_limit=None)
        n_delta = len(targets["delta_rows"])
        if n_delta:
            predicted = output["pred_delta6"][targets["delta_rows"], targets["delta_chosen"]].float()
            delta_abs += (predicted - targets["delta6"]).abs().sum(0).double().cpu()
            sums["delta6"] += losses["delta6"].item() * n_delta
            counts["delta6"] += n_delta
        if model.config.hand_prediction and len(targets["hand_targets"]):
            ce, top1, top5, source = hand_label_rows(model, output, targets, inputs[0])
            sums["hand"] += ce.sum().item()
            sums["hand_top1"] += top1.sum().item()
            sums["hand_top5"] += top5.sum().item()
            for key in ("hand", "hand_top1", "hand_top5"):
                counts[key] += len(ce)
            for kind, loss, hit1, hit5 in zip(source.tolist(), ce.tolist(), top1.tolist(), top5.tolist()):
                stats = by_source[kind]
                stats[0] += loss
                stats[1] += hit1
                stats[2] += hit5
                stats[3] += 1
        if model.rule_head is not None and len(targets["rule_entities"]):
            parts, entity, predicted_counts = rule_losses(model, output, targets, **rule_options(args))
            rules.add(parts, entity, predicted_counts, targets)
        rules.stats.update(targets["rule_stats"])
        states = len(targets["outcome"])
        sums["value"] += losses["value"].item() * states
        counts["value"] += states
    metrics = {f"{key}": total / counts[key] for key, total in sums.items() if counts[key]}
    metrics["delta6_labels"] = counts["delta6"]
    metrics["hand_labels"] = counts["hand"]
    if counts["delta6"]:
        metrics["delta6_mae"] = dict(zip(delta_names(model.config.effect_labels), (delta_abs / counts["delta6"]).tolist()))
    metrics["hand_by_source"] = {HAND_SOURCE_NAMES.get(k, str(k)): dict(ce=v[0] / v[3], top1=v[1] / v[3],
                                                                          top5=v[2] / v[3], labels=v[3])
                                 for k, v in sorted(by_source.items())}
    if rules.steps or rules.stats:
        metrics["rules"] = rules.summary()
    metrics["objective"] = (args.delta6_weight * metrics.get("delta6", 0.0) + args.hand_aux_weight * metrics.get("hand", 0.0)
                            + args.value_weight * metrics.get("value", 0.0)
                            + args.rules_weight * metrics.get("rules", {}).get("loss", 0.0))
    return metrics


class RuleMetrics:
    """Accumulates rule-task errors: binary precision/recall by task and entity kind, change MAE, count accuracy."""

    def __init__(self):
        self.loss = defaultdict(lambda: [0.0, 0])
        self.binary = defaultdict(lambda: np.zeros(4, dtype=np.int64))  # tp, fp, fn, tn
        self.regress = defaultdict(lambda: np.zeros(5))  # abs error, exact, n, exact when changed, changed
        self.counts = np.zeros((len(RULE_COUNTS), 5))
        self.steps = 0
        self.stats = Counter()

    def add(self, parts, entity, counts, targets):
        n_entities, n_steps = len(entity), len(counts)
        self.steps += n_steps
        for name, loss in parts.items():
            weight = n_steps if name == "counts" else n_entities
            self.loss[name][0] += loss.item() * weight
            self.loss[name][1] += weight
        kinds = targets["rule_entities"][:, 3].cpu().numpy()
        binary = targets["rule_binary"].cpu().numpy()
        predicted = (entity[:, :len(RULE_BINARY)] > 0).cpu().numpy()
        for j, name in enumerate(RULE_BINARY):
            for kind in np.unique(kinds):
                mask = (kinds == kind) & (binary[:, j] >= 0)
                if not mask.any():
                    continue
                truth, guess = binary[mask, j] == 1, predicted[mask, j]
                self.binary[f"{name}/{RULE_KINDS[kind]}"] += [np.sum(truth & guess), np.sum(~truth & guess),
                                                               np.sum(truth & ~guess), np.sum(~truth & ~guess)]
        # Clamp in signed-log space before inverting so one wild prediction cannot dominate the MAE (|change| <= 147).
        logged = entity[:, len(RULE_BINARY):].clamp(-5, 5)
        raw = torch.sign(logged) * torch.expm1(logged.abs())
        raw, target = raw.cpu().numpy(), targets["rule_regress"].cpu().numpy()
        mask = targets["rule_regress_mask"].cpu().numpy()
        for j, name in enumerate(RULE_REGRESS):
            for kind in np.unique(kinds):
                rows = mask[:, j] & (kinds == kind)
                if rows.any():
                    error = raw[rows, j] - target[rows, j]
                    exact = np.round(raw[rows, j]) == target[rows, j]
                    changed = target[rows, j] != 0
                    self.regress[f"{name}/{RULE_KINDS[kind]}"] += [np.abs(error).sum(), exact.sum(), rows.sum(),
                                                                    (exact & changed).sum(), changed.sum()]
        logged = counts.clamp(-5, 5)
        guess = np.round((torch.sign(logged) * torch.expm1(logged.abs())).cpu().numpy())
        truth = targets["rule_counts"].cpu().numpy()
        self.counts += np.stack([np.abs(guess - truth).sum(0), (guess == truth).sum(0),
                                 np.full(len(RULE_COUNTS), len(truth)), ((guess == truth) & (truth != 0)).sum(0),
                                 (truth != 0).sum(0)], axis=1)

    def summary(self):
        tasks = {name: total / n for name, (total, n) in self.loss.items() if n}
        out = dict(loss=float(np.mean(list(tasks.values()))) if tasks else 0.0, task_loss=tasks, steps=self.steps,
                   labels=dict(self.stats))
        out["binary"] = {}
        for key, (tp, fp, fn, tn) in sorted(self.binary.items()):
            n = tp + fp + fn + tn
            out["binary"][key] = dict(n=int(n), positive_rate=float((tp + fn) / n), accuracy=float((tp + tn) / n),
                                      precision=float(tp / (tp + fp)) if tp + fp else None,
                                      recall=float(tp / (tp + fn)) if tp + fn else None)
        out["change"] = {key: dict(mae=float(e / n), exact=float(x / n), n=int(n), changed=int(c),
                                   exact_when_changed=float(xc / c) if c else None)
                         for key, (e, x, n, xc, c) in sorted(self.regress.items()) if n}
        out["counts"] = {name: dict(mae=float(e / n), exact=float(x / n),
                                    exact_when_nonzero=float(xc / c) if c else None)
                         for name, (e, x, n, xc, c) in zip(RULE_COUNTS, self.counts) if n}
        return out


def outcome_key(game):
    return (game["Seed"], game["Seat"], game.get("GroupId", 0), game["Primary"], game["Opponent"])


def outcome_key_entry(entry, info):
    return (entry.seed, info["seat"], info["group"], *info["decks"])


def load_outcomes(entries):
    """Rule labels written by `v2_data.py outcomes`, keyed by game. Shards without a label file are skipped."""
    from zst_games import LazyOutcomes, is_compressed
    outcomes, lazy = {}, None
    for path in sorted({entry.path for entry in entries}):
        if is_compressed(path):
            labels = path.with_suffix(".outcomes.zst")
            if labels.is_file():
                lazy = lazy or LazyOutcomes()
                lazy.add(labels)
            continue
        labels = path.with_suffix(".outcomes.jsonl")
        if not labels.is_file():
            continue
        with labels.open(encoding="utf-8-sig") as stream:
            for line in stream:
                if line.strip():
                    record = json.loads(line)
                    if record["Version"] != RULE_OUTCOME_VERSION:
                        raise ValueError(f"{labels}: unsupported outcome version {record['Version']}")
                    outcomes[outcome_key(record)] = record
    if lazy is not None:
        lazy.memory.update(outcomes)
        return lazy
    return outcomes


def attach_outcomes(games, outcomes):
    if outcomes:
        for game in games:
            record = outcomes.get(outcome_key(game))
            if record is not None:
                if record["Steps"] != len(game["Steps"]):
                    raise ValueError(f"Outcome labels do not match seed {game['Seed']} seat {game['Seat']}")
                game["_outcomes"] = record["Outcomes"]
    return games


def aux_resume_identity(args, train):
    """What must not change between a run and its --resume (epochs and the evaluation cadence may)."""
    return dict(init=str(Path(args.init).resolve()), data=sorted(str(Path(p).resolve()) for p in args.data),
                train_games=len(train), seed=args.seed, batch_games=args.batch_games, lr=args.lr,
                lr_min_frac=args.lr_min_frac, wd=args.wd, warmup_steps=args.warmup_steps,
                weights=[args.delta6_weight, args.hand_aux_weight, args.value_weight, args.aux_weight, args.rules_weight],
                rules_ignore=sorted(args.rules_ignore), rules_quiet_weight=args.rules_quiet_weight,
                rules_pos_cap=args.rules_pos_cap, rules_end_turn=args.rules_end_turn, head_lr_mult=args.head_lr_mult,
                freeze_trunk=args.freeze_trunk, val_mod=args.val_mod, holdout_families=sorted(args.holdout_families),
                max_val_games=args.max_val_games)


def train_aux(args):
    """P0.3 joint auxiliary pretraining: Delta6 and hand prediction only, never imitation of sampled moves."""
    started = time.time()
    from v2_data import index_games, load_families, split_games, split_summary

    model, vocab = load_checkpoint(args.init, args.device, attach_rule_head=args.rules_weight > 0,
                                   attach_hand_head=args.hand_aux_weight > 0, attach_value_menu=getattr(args, "value_menu", False))
    check_feature_layout(model.config, args.data)
    if model.delta_head is None:
        raise ValueError("Checkpoint has no Delta6 head")
    metadata = checkpoint_metadata(args.init)
    indexed = index_games(args.data)
    splits = split_games(indexed, val_mod=args.val_mod, holdout_families=args.holdout_families,
                         families=load_families(args.families))
    split_info = split_summary(splits, indexed)
    rng = random.Random(args.seed)
    train = list(splits["train"])
    if args.max_train_games:
        rng.shuffle(train)
        train = train[:args.max_train_games]
    evaluation = {name: sample_offline_games(splits[name], args.max_val_games, args.seed)
                  for name in ("val", "holdout") if splits[name]}
    if args.eval_train:
        # Overfitting diagnostic: score the training games themselves.
        evaluation = {"train": train[:args.max_val_games], **evaluation}
    if args.freeze_trunk:
        if model.rule_head is None:
            raise ValueError("--freeze-trunk trains only the rule head; set --rules-weight")
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith("rule_head."))
    outcomes = load_outcomes([entry for entries in splits.values() for entry in entries]) if model.rule_head else {}
    if model.rule_head is not None:
        covered = sum(outcome_key_entry(entry, info) in outcomes for entry, info in indexed)
        if covered != len(indexed):
            raise ValueError(f"Rule labels cover {covered} of {len(indexed)} games; run `v2_data.py outcomes` first")
        train_set = set(train)
        train_keys = {outcome_key_entry(entry, info) for entry, info in indexed if entry in train_set}
        records = (outcomes.values_for(train_keys) if hasattr(outcomes, "values_for")
                   else (outcomes[key] for key in train_keys))
        args.rule_pos_weight = (rule_positive_weights(records, args.rules_pos_cap)
                                if args.rules_pos_cap > 1 else None)
    if not train or "val" not in evaluation:
        raise ValueError(f"Need training and validation games: {split_info}")
    manifests = []
    for path in dict.fromkeys(entry.path.parent for entry in train):
        manifest = path / "manifest.json"
        if manifest.is_file():
            manifests.append(json.loads(manifest.read_text(encoding="utf-8")))
    if any(m.get("privileged_labels", {}).get("opp_deck") for m in manifests):
        raise ValueError("Auxiliary pretraining data must not carry the opponent's deck")
    resume_path = args.out / "aux-resume.pt"
    resumed = None
    if args.resume:
        if not resume_path.is_file():
            raise ValueError(f"--resume: {resume_path} does not exist")
        resumed = torch.load(resume_path, map_location="cpu", weights_only=False)
        fixed = aux_resume_identity(args, train)
        changed = sorted(key for key, value in fixed.items() if resumed["identity"].get(key) != value)
        if changed:
            raise ValueError(f"--resume: the run changed since the saved state ({', '.join(changed)})")
        if args.epochs <= resumed["epoch"]:
            raise ValueError(f"--resume: already trained {resumed['epoch']} epochs; raise --epochs")
    log = (args.out / "aux-log.jsonl").open("a" if resumed else "w", encoding="utf-8")

    def record(entry):
        entry = dict(entry, time=time.strftime("%Y-%m-%dT%H:%M:%S"), elapsed=round(time.time() - started, 1))
        line = json.dumps(entry, allow_nan=False)
        log.write(line + "\n")
        log.flush()
        print(line, flush=True)

    weights = dict(delta6=args.delta6_weight, hand=args.hand_aux_weight, value=args.value_weight,
                   aux_hp_turns=args.aux_weight, rules=args.rules_weight)
    if resumed:
        record(dict(event="resume", from_epoch=resumed["epoch"], from_step=resumed["step"], epochs=args.epochs))
    else:
        record(dict(event="start", rules_end_turn=args.rules_end_turn, rule_pos_weight=getattr(args, "rule_pos_weight", None),
                rules_ignore=list(args.rules_ignore), rules_quiet_weight=args.rules_quiet_weight, init=str(args.init.resolve()), weights=weights, splits=split_info,
                train_games=len(train), data=[str(Path(p).resolve()) for p in args.data]))
    if resumed:
        baseline = resumed["baseline"]
    else:
        baseline = {name: validate_aux(model, entries, vocab, args, outcomes) for name, entries in evaluation.items()}
        record(dict(event="eval", epoch=0, step=0, **baseline))
    best = resumed["best"] if resumed else baseline["val"]["objective"]
    best_path = args.out / "aux-best.pt"
    lineage = list(metadata.pop("lineage", [])) + [dict(
        mode="aux", init=str(args.init.resolve()), weights=weights, rules_end_turn=args.rules_end_turn,
        head_lr_mult=args.head_lr_mult,
        outcome_version=RULE_OUTCOME_VERSION if model.rule_head is not None else None,
        rule_pos_weight=getattr(args, "rule_pos_weight", None), rules_ignore=list(args.rules_ignore),
        rules_quiet_weight=args.rules_quiet_weight, holdout_families=list(args.holdout_families),
        val_mod=args.val_mod, data=[str(Path(p).resolve()) for p in args.data],
        data_checkpoints=sorted({m.get("model_tag") for m in manifests if m.get("model_tag")}),
        decks=sorted({m["decks"]["sha256"] for m in manifests if "decks" in m}))]

    def save(path, **extra):
        save_checkpoint(path, model, vocab, **metadata, lineage=lineage, aux_pretraining=extra)

    active = any(weights.values())
    if not resumed:
        save(best_path, epoch=0, objective=best)
    loader = BatchLoader(vocab, args, model.config, args.loader_workers, outcomes=outcomes,
                         outcome_keys={entry: outcome_key_entry(entry, info) for entry, info in indexed})
    if active:
        head = [p for name, p in model.named_parameters()
                if p.requires_grad and name.startswith(("rule_head.", "hand_query."))]
        head_ids = {id(p) for p in head}
        trunk = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
        # The rule and hand heads start from scratch, so they get a larger step than the pretrained network.
        groups = [group for group in (dict(params=trunk, scale=1.0), dict(params=head, scale=args.head_lr_mult))
                  if group["params"]]
        optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=args.wd)
        # The schedule spans --epochs; resuming with more epochs than the first run stretches it from here on.
        total = args.epochs * math.ceil(len(train) / args.batch_games)
        step, first_epoch = 0, 1
        if resumed:
            model.load_state_dict(resumed["model"])
            optimizer.load_state_dict(resumed["optimizer"])
            step, first_epoch = resumed["step"], resumed["epoch"] + 1
            train[:] = resumed["train_order"]
            rng.setstate(resumed["rng"])
            torch.set_rng_state(resumed["torch_rng"])
            if resumed.get("cuda_rng") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(resumed["cuda_rng"])
        for epoch in range(first_epoch, args.epochs + 1):
            rng.shuffle(train)
            running = defaultdict(float)
            for inputs, targets in loader(batches(train, args.batch_games), args.device):
                model.train()
                fraction = step / max(1, total - 1)
                warm = min(1.0, (step + 1) / max(1, args.warmup_steps))
                lr = warm * schedule(args.lr, args.lr * args.lr_min_frac, fraction)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = lr * param_group.get("scale", 1.0)
                _, losses = aux_losses(model, inputs, targets, args)
                loss = aux_total(losses, args)
                report = gradient_report(model, losses, args) if step % args.grad_every == 0 else None
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                finish_optimizer_step(model, optimizer, loss.device)
                for key, value in losses.items():
                    running[key] += value.item()
                running["batches"] += 1
                if report is not None:
                    record(dict(event="train", epoch=epoch, step=step, lr=lr, delta6_labels=len(targets["delta_rows"]),
                                rule_entities=len(targets["rule_entities"]),
                                hand_labels=len(targets["hand_targets"]),
                                **{k: v.item() for k, v in losses.items()}, **report))
                step += 1
            objective = None
            if epoch % args.eval_every and epoch != args.epochs:
                record(dict(event="epoch", epoch=epoch, step=step,
                            train_batches={k: v / running["batches"] for k, v in running.items() if k != "batches"}))
            else:
                metrics = {name: validate_aux(model, entries, vocab, args, outcomes, loader)
                           for name, entries in evaluation.items()}
                record(dict(event="eval", epoch=epoch, step=step,
                            train_batches={k: v / running["batches"] for k, v in running.items() if k != "batches"},
                            **metrics))
                objective = metrics["val"]["objective"]
                if objective < best:
                    best = objective
                    save(best_path, epoch=epoch, objective=best)
            if epoch in args.save_epochs:
                save(args.out / f"aux-epoch{epoch:02d}.pt", epoch=epoch, objective=objective)
            # Everything --resume needs to continue exactly where this epoch ended.
            state = dict(epoch=epoch, step=step, best=best, baseline=baseline, identity=aux_resume_identity(args, train),
                         model=model.state_dict(), optimizer=optimizer.state_dict(), train_order=list(train),
                         rng=rng.getstate(), torch_rng=torch.get_rng_state(),
                         cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
                         seconds=round(time.time() - started + (resumed or {}).get("seconds", 0), 1))
            torch.save(state, resume_path.with_suffix(".tmp"))
            resume_path.with_suffix(".tmp").replace(resume_path)
            if args.stop_after_epoch and epoch == args.stop_after_epoch and epoch < args.epochs:
                record(dict(event="paused", epoch=epoch, step=step, resume=str(resume_path)))
                loader.close()
                log.close()
                return None
    final = {name: validate_aux(model, entries, vocab, args, outcomes, loader) for name, entries in evaluation.items()}
    loader.close()
    save(args.out / "aux-final.pt", epoch=args.epochs if active else 0, objective=final["val"]["objective"])
    summary = dict(seconds=round(time.time() - started + (resumed or {}).get("seconds", 0), 1), weights=weights, splits=split_info, baseline=baseline,
                   final=final, best_val_objective=best,
                   best=str(best_path), final_checkpoint=str(args.out / "aux-final.pt"))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    log.close()
    return summary


def train_exit_offline(args):
    pairs = args.offline_pairs or [(directory, None) for directory in args.offline_dirs]
    train_index, val_index = index_offline_games(pairs)
    if not train_index and not val_index:
        raise ValueError("No usable games in offline rollout shards")
    history_override = getattr(args, "history_mode", None)
    eot_mask_version = getattr(args, "eot_mask_version", None)
    mask_override = True if eot_mask_version in (2, 3) or getattr(args, "mask_eot_dead_features", False) else None
    model, vocab = load_checkpoint(args.init, args.device, delta_arch=args.delta_arch,
                                   mask_eot_dead_features=mask_override, history_mode=history_override,
                                   eot_mask_version=eot_mask_version)
    base_vocab = vocab
    require_exit_delta_head(model, args)
    if history_override is None:
        init_policy = deepcopy(model).eval().requires_grad_(False)
    else:
        init_policy, init_vocab = load_checkpoint(args.init, args.device, delta_arch=args.delta_arch,
                                                   mask_eot_dead_features=mask_override,
                                                   eot_mask_version=eot_mask_version)
        if init_vocab != vocab:
            raise ValueError("Learner and initial policy checkpoints must share their vocabulary")
        init_policy.eval().requires_grad_(False)
    prior_models = {}
    for key in dict.fromkeys(path.resolve() if path is not None else None for _, path in pairs):
        if key is None:
            prior_models[key] = init_policy
        else:
            prior, prior_vocab = load_checkpoint(key, args.device)
            try:
                prior = align_reference_vocab(prior, prior_vocab, base_vocab)
            except ValueError as error:
                raise ValueError(f"Learner and collector checkpoints must share their vocabulary: {key}") from error
            prior_models[key] = prior.eval().requires_grad_(False)
    extra_embs = None
    if getattr(args, "expand_vocab_embeddings", None) is not None:
        extra_embs = json.loads(args.expand_vocab_embeddings.read_text(encoding="utf-8"))["embeddings"]
        model, vocab = expand_vocab_from_embeddings(model, base_vocab, extra_embs, init_policy, *prior_models.values())
    if args.dry_run_target_kl:
        sample = sample_offline_games(val_index or train_index, 500, args.seed)
        metrics = dry_run_target_kl(sample, prior_models, vocab, args, model.config)
        print(json.dumps(metrics, allow_nan=False), flush=True)
        return

    if not train_index:
        raise ValueError("No offline training games with Seed % 10 != 0")
    if args.omniscient_critic is True and model.priv_critic is None:
        raise ValueError("--omniscient-critic requires a checkpoint with the auxiliary head")
    anchor = init_policy
    if args.anchor_mode != "self" and args.anchor is not None:
        anchor, anchor_vocab = load_checkpoint(args.anchor, args.device)
        try:
            anchor = align_reference_vocab(anchor, anchor_vocab, base_vocab)
        except ValueError as error:
            raise ValueError("Learner and anchor checkpoints must share their vocabulary") from error
        anchor.eval().requires_grad_(False)
        if extra_embs is not None:
            expand_model_vocab(anchor, base_vocab, extra_embs, zero_new=True)
    expert = load_online_expert(args)
    optimizer = online_optimizer(model, args.lr)
    rng = random.Random(args.seed)
    ids = list(range(len(train_index)))
    epoch_args = SimpleNamespace(**vars(args))
    epoch_args.update_epochs = 1
    pre = validate_own_games(model, init_policy, val_index, vocab, args, prior_models=prior_models)
    best = math.inf
    with (args.out / "exit-log.jsonl").open("w", encoding="utf-8") as log:
        for epoch in range(1, args.update_epochs + 1):
            rng.shuffle(ids)
            fraction = (epoch - 1) / max(1, args.update_epochs - 1)
            lr = schedule(args.lr, args.lr * args.lr_min_frac, fraction)
            for group in optimizer.param_groups:
                group["lr"] = lr
            kl_weight = bc_anchor_weight(args, epoch, fraction)
            bc_weight = schedule(args.bc_aux_weight, 0, fraction)
            updates = []
            for indices in batches(ids, args.batch_games):
                entries = [train_index[i] for i in indices]
                updates.extend(online_update(model, anchor, init_policy, optimizer,
                                             load_indexed_games(entries), vocab, epoch_args, None,
                                             kl_weight, bc_weight, rng.choice(expert) if bc_weight else None,
                                             prior_keys=[entry.prior_key for entry in entries],
                                             prior_models=prior_models))
            if not sum(u["policy_steps"] for u in updates):
                raise RuntimeError("No eligible offline policy steps in this epoch")
            post = validate_own_games(model, init_policy, val_index, vocab, args, prior_models=prior_models)
            metrics = {key: float(np.mean([u[key] for u in updates]))
                       for key in ("pg_loss", "vf_loss", "kl_bc", "kl_self", "entropy",
                                   "eot_hist_consist")}
            if args.v_mono_weight > 0 and "v_mono_loss" in updates[0]:
                metrics.update({key: float(np.mean([u[key] for u in updates]))
                                for key in ("v_mono_loss", "v_mono_viol_hp", "v_mono_viol_attack")})
            if "delta_list_loss" in updates[0]:
                metrics.update({key: float(np.mean([u[key] for u in updates]))
                                for key in ("delta_list_loss", "value_anchor_mse")})
            if "delta_aux_list_loss" in updates[0]:
                metrics["delta_aux_list_loss"] = float(np.mean([u["delta_aux_list_loss"] for u in updates]))
            search_steps = sum(u["search_policy_steps"] for u in updates)
            target_kl = (sum(u["target_kl"] * u["search_policy_steps"] for u in updates) / search_steps
                         if search_steps else None)
            metrics.update(epoch=epoch, lr=lr, target_kl=target_kl, search_policy_steps=search_steps,
                           train_games=len(train_index), val_games=len(val_index))
            metrics.update({f"{phase}_{key}": value for phase, data in (("pre", pre), ("post", post))
                            for key, value in data.items()})
            if "val_aux_list_loss" in post:
                metrics.update(val_aux_list_loss=post["val_aux_list_loss"], val_aux_pair_acc=post["val_aux_pair_acc"])
            if args.delta_turn_normalize:
                metrics["delta_turn_normalize"] = True
            line = json.dumps(metrics, allow_nan=False)
            log.write(line + "\n")
            log.flush()
            print(line, flush=True)
            save_checkpoint(args.out / f"epoch-{epoch:04d}.pt", model, vocab, epoch=epoch)
            score = offline_exit_score(post, getattr(args, "best_metric", "policy_kl"))
            if epoch == 1 or (score is not None and score < best):
                best = score if score is not None else math.inf
                save_checkpoint(args.out / "best.pt", model, vocab, epoch=epoch)
    save_checkpoint(args.out / "final.pt", model, vocab, epoch=args.update_epochs)


def require_exit_delta_head(model, args):
    if model.delta_adv_head is None:
        if getattr(args, "delta_w_adv", 0.0) > 0:
            raise ValueError("--delta-w-adv requires a checkpoint with delta_adv_head")
        if delta_aux_teacher(args):
            raise ValueError("--delta-aux-teacher with positive --delta-aux-weight requires a checkpoint with delta_adv_head")


def offline_exit_score(metrics, best_metric):
    if best_metric != "combo":
        return metrics.get(f"val_{best_metric}")
    scores = [metrics.get(key) for key in ("val_policy_kl", "val_eot_vf")]
    scores = [score for score in scores if score is not None]
    return sum(scores) if scores else None


def training_state_path(checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    return checkpoint_path.with_name(checkpoint_path.stem + ".state.pt")


def model_tag(path):
    path = Path(path)
    return f"{path.name}:{file_sha256(path)[:12]}"


def online_provenance(args, metadata):
    return dict(decks=args.decks_info, infer_decks=getattr(args, "infer_decks_info", None),
                patch=patch_build(metadata), engine_patch=engine_patch_build(), worker=str(args.worker.resolve()),
                worker_sha256=file_sha256(args.worker) if args.worker.is_file() else None)


def save_training_state(path, args, iteration, optimizer, rng, pool, anchor_path, init_path):
    state = dict(version=1, iteration=iteration, total_iters=args.total_iters, mode=args.mode,
                 optimizer=optimizer.state_dict(), python_rng=rng.getstate(), torch_rng=torch.get_rng_state(),
                 pool=[[str(entry[0]), float(entry[1]), float(entry[2])] for entry in pool],
                 anchor=str(anchor_path), init=str(init_path), decks=args.decks_info,
                 infer_decks=getattr(args, "infer_decks_info", None),
                 args={key: str(value) for key, value in vars(args).items()
                       if key not in ("decks_info", "infer_decks_info", "resume_state", "_ddp_team")})
    if getattr(args, "ddp", False):
        state["rank_rng"] = args._ddp_team.rng_states
    elif torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def apply_resume(args):
    """Continue from iter-NNNN.pt: same original anchor, deck pool, optimizer, RNG and opponent pool."""
    state_path = training_state_path(args.resume)
    if not args.resume.is_file() or not state_path.is_file():
        raise FileNotFoundError(f"--resume needs {args.resume} and {state_path}")
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    if state.get("mode") != args.mode:
        raise ValueError(f"Cannot resume a {state.get('mode')} run in {args.mode} mode")
    if state["decks"]["sha256"] != args.decks_info["sha256"]:
        raise ValueError(f"Resumed run used deck pool {state['decks']['path']} ({state['decks']['sha256'][:12]}); "
                         f"pass the same --decks")
    args.init = args.resume
    if args.anchor is None:
        args.anchor = Path(state["anchor"])
    args.start_iter = state["iteration"] + 1
    if args.total_iters is None:
        args.total_iters = max(state["total_iters"], args.start_iter + args.iterations - 1)
    args.resume_state = state
    return state


def train_online(args):
    if getattr(args, "ddp", False):
        from ppo_ddp import launch
        with launch(args) as team:
            return _train_online(args, team)
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        raise ValueError("Use ppo --ddp under torchrun to avoid concurrent writes")
    return _train_online(args)


DEFAULT_PPO_FAST_OPS = frozenset({"actions", "sparse", "buckets"})


def parse_ppo_fast_ops(text):
    if text == "none":
        return frozenset()
    ops = frozenset(text.split(","))
    if not ops <= {"actions", "sparse", "buckets", "split", "components"} or {"components", "sparse"} <= ops:
        raise argparse.ArgumentTypeError("Choose actions,sparse,buckets,split or components (instead of sparse)")
    return ops


def _train_online(args, team=None):
    from autostone_gpu_server import control_all, release_gpu_memory

    eot_mask_version = getattr(args, "eot_mask_version", None)
    mask_override = True if eot_mask_version in (2, 3) or getattr(args, "mask_eot_dead_features", False) else None
    history_override = getattr(args, "history_mode", None)
    model, vocab = load_checkpoint(args.init, args.device, mask_eot_dead_features=mask_override,
                                   history_mode=history_override, eot_mask_version=eot_mask_version,
                                   # ppo's hand weight defaults to 0, so a head is attached only when asked for;
                                   # grpo and exit default to 0.05 and keep using only a head already stored.
                                   attach_hand_head=args.mode == "ppo" and args.hand_aux_weight > 0,
                                   attach_value_menu=getattr(args, "value_menu", False),
                                   attach_reply_head=getattr(args, "reply_aux_weight", 0) > 0,
                                   attach_mull_head=getattr(args, "mull_mode", "value") == "policy",
                                   attach_rule_head=getattr(args, "rules_aux_weight", 0) > 0,
                                   horizon_gammas=args.horizon_gammas if getattr(args, "horizon_aux_weight", 0) else (),
                                   attach_priv_critic=args.mode == "ppo" and args.omniscient_critic is True,
                                   priv_attn=getattr(args, "priv_critic", "pool") == "attn",
                                   effect_labels=getattr(args, "effect_labels", None),
                                   card_options=getattr(args, "card_options", False))
    if getattr(args, "ppo_compact_events", False) and model.config.history_mode != "none":
        raise ValueError("--ppo-compact-events requires a no-history PPO model")
    leader = not team or team.rank == 0
    if team:
        args._ddp_team = team
        if model.priv_critic is not None and args.omniscient_critic is not False and args.batch_mode != "decisions":
            raise ValueError("DDP supports the private critic only with --batch-mode decisions")
        learner = team.wrap(model)
    base_vocab = vocab
    metadata = checkpoint_metadata(args.init)
    # Replays depend on the simulator's card data, so rollouts are tagged with the engine patch.
    args.patch_build = engine_patch_build() or patch_build(metadata)
    resume_state = getattr(args, "resume_state", None)
    original_init = Path(resume_state["init"]) if resume_state else args.init.resolve()
    anchor_path = (args.anchor or args.init).resolve()
    base_lineage = list(metadata.pop("lineage", []))
    if resume_state is None:
        base_lineage.append(dict(mode=args.mode, init=str(original_init), anchor=str(anchor_path),
                                 **online_provenance(args, metadata)))
    is_exit = args.mode == "exit"
    delta_enabled = is_exit and getattr(args, "delta_w_adv", 0.0) > 0
    if is_exit:
        require_exit_delta_head(model, args)
    anchor, anchor_vocab = load_checkpoint(args.anchor or args.init, args.device,
                                           mask_eot_dead_features=mask_override if args.anchor is None else None,
                                           eot_mask_version=eot_mask_version if args.anchor is None else None)
    if vocab != anchor_vocab:
        raise ValueError("Learner and anchor checkpoints must share their vocabulary")
    if args.omniscient_critic is True and model.priv_critic is None:
        raise ValueError("--omniscient-critic requires a checkpoint with the auxiliary head")
    anchor.eval().requires_grad_(False)
    init_policy = None
    if history_override is not None:
        init_policy, init_vocab = load_checkpoint(args.init, args.device,
                                                   mask_eot_dead_features=mask_override,
                                                   eot_mask_version=eot_mask_version)
        if init_vocab != vocab:
            raise ValueError("Learner and initial policy checkpoints must share their vocabulary")
        init_policy.eval().requires_grad_(False)
    elif delta_enabled or (is_exit and getattr(args, "value_anchor_weight", 0.0) > 0):
        init_policy = anchor if args.anchor is None else deepcopy(model).eval().requires_grad_(False)
    if getattr(args, "expand_vocab_embeddings", None) is not None:
        extra_embs = json.loads(args.expand_vocab_embeddings.read_text(encoding="utf-8"))["embeddings"]
        model, vocab = expand_vocab_from_embeddings(model, base_vocab, extra_embs, init_policy, anchor)
    model.ppo_fast_ops = getattr(args, "ppo_fast_ops", ())
    expert = load_online_expert(args)
    optimizer = online_optimizer(model, args.lr)
    rng = random.Random(args.seed)
    # ppo starts with an empty pool (the start checkpoint, often only pretrained, is not a historical policy) unless
    # --pool-ckpts names some or --init comes from a run with a saved pool; other modes keep the start checkpoint in it.
    pool = initial_opponent_pool(args) if resume_state is None else []
    if resume_state is not None:
        restore_online_optimizer(optimizer, resume_state["optimizer"], model)
        rng.setstate(resume_state["python_rng"])
        torch.set_rng_state(resume_state["torch_rng"])
        if "rank_rng" in resume_state:
            rank = team.rank if team else 0
            if rank < len(resume_state["rank_rng"]):
                cpu_rng, cuda_rng = resume_state["rank_rng"][rank]
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None and torch.device(args.device).type == "cuda":
                    torch.cuda.set_rng_state(cuda_rng, args.device)
            else:
                # Resumed on more cards than the run had: the new ranks get dropout streams of their own.
                torch.manual_seed(args.seed + 1_000_003 * rank + args.start_iter)
        elif "cuda_rng" in resume_state and torch.cuda.is_available():
            if team:
                torch.cuda.set_rng_state(resume_state["cuda_rng"][0], args.device)
            else:
                torch.cuda.set_rng_state_all(resume_state["cuda_rng"])
        pool = [[Path(path), wins, games] for path, wins, games in resume_state["pool"]]
        print(json.dumps(dict(resumed=str(args.init), start_iter=args.start_iter, optimizer_steps=max(
            (int(v["step"]) for v in optimizer.state_dict()["state"].values() if "step" in v), default=0))),
            flush=True)
    if getattr(args, "weight_decay", None):
        set_weight_decay(optimizer, model, args.weight_decay)  # after loading: a saved optimizer brings its old values
    replay = deque(maxlen=args.replay_rounds)
    if is_exit and args.replay_rounds and args.replay_frac:
        for directory in args.replay_from[-args.replay_rounds:]:
            files = sorted(directory.glob("rollout-*.jsonl"))
            if not files:
                raise ValueError(f"No rollout shards available for replay in {directory}")
            previous_train, _ = split_own_games(list(read_games(files)))
            replay.append(previous_train)
    log_path = args.out / f"{args.mode}-log.jsonl"
    run_started = time.perf_counter()
    with ExitStack() as stack:
        learner_start = opponent_start = args.init
        if vocab is not base_vocab:
            directory = Path(stack.enter_context(TemporaryDirectory(dir=args.out)))
            learner_start = directory / "learner.pt"
            save_checkpoint(learner_start, model, vocab)
            # The rollout server keeps a fixed vocabulary for each slot across reloads.
            pool_checkpoints = {}
            for path in dict.fromkeys([args.init.resolve(), *(entry[0] for entry in pool)]):
                opponent, opponent_vocab = load_checkpoint(path, "cpu")
                if opponent_vocab == base_vocab:
                    opponent, _ = expand_model_vocab(opponent, base_vocab, extra_embs, zero_new=True)
                    expanded_path = directory / f"opponent-{len(pool_checkpoints)}.pt"
                    save_checkpoint(expanded_path, opponent, vocab)
                    pool_checkpoints[path] = expanded_path
                elif opponent_vocab == vocab:
                    pool_checkpoints[path] = path
                else:
                    raise ValueError(f"Rollout checkpoint must share the base or expanded vocabulary: {path}")
                del opponent
            opponent_start = pool_checkpoints[args.init.resolve()]
            for entry in pool:
                entry[0] = pool_checkpoints[entry[0]]
        if getattr(args, "ema_weight", 0) or getattr(args, "r12a_weight", 0):
            # Mixed mode assigns every slot on demand. Avoid loading a duplicate --init into slot 1.
            opponent_start = None
            args._pool_slots, args._loaded_r12a = {}, None
        port = stack.enter_context(gpu_server(args, learner_start, opponent_start))
        encoder = (ParallelEncoder(args.encode_procs) if args.mode == "ppo" and getattr(args, "encode_procs", 0) > 0
                   else None)
        if encoder is not None:
            stack.callback(encoder.close)
        args.model_tag = model_tag(learner_start)
        if leader:
            log = stack.enter_context(log_path.open("a" if resume_state else "w", encoding="utf-8"))
        ema = (OnlineEma(model, args, resume_state is not None, vocab=vocab)
               if leader and getattr(args, "ema_decay", 0) > 0 else None)
        if getattr(args, "ema_weight", 0):
            # A stale ema.pt must not sneak into a new run or a resume from an earlier round.
            source = [str(ema.source) if leader and ema.source else None, ema.policy if leader else None]
            if team:
                torch.distributed.broadcast_object_list(source, src=0)
            args._ema_path = Path(source[0]) if source[0] else learner_start
            args._ema_bootstrap = not source[0]
            args._ema_policy = source[1]
            print(json.dumps(dict(ema_opponent_start=str(args._ema_path), bootstrap=not source[0])), flush=True)
        archiver = stack.enter_context(RolloutArchiver()) if leader else None
        if getattr(args, "slot_halve_below", 0):
            from slot_only import resumed_rate
            args.slot_lr_mult = resumed_rate(args.slot_lr_mult, Path(args.out) / "ppo-log.jsonl", args.slot_halve_below)
        if getattr(args, "mull_deck_lr_mult", 1.0) != 1.0:
            split_mull_deck(optimizer, model)  # after loading
        for iteration in range(args.start_iter, args.start_iter + args.iterations):
            timer = RoundTimer()  # Stage times go to round-times.jsonl.
            args._iteration = iteration  # For schedules inside the update (--uniform-kl-boost).
            fraction = lr_fraction(args, iteration)
            lr, slot_lr, table_lr = round_lr(args, iteration)
            for group in optimizer.param_groups:
                group["lr"] = (lr * mull_head_lr_scale(args, iteration) if group.get("mull")
                               else table_lr * getattr(args, "mull_deck_lr_mult", 1.0) if group.get("mull_deck")
                               else lr * getattr(args, "priv_lr_mult", 1.0) if group.get("priv")
                               else slot_lr * getattr(args, "slot_lr_mult", 1.0) if group.get("slots") else lr)
            # PPO encodes each game while the rollout workers are still sampling.
            encoded_games = [] if args.mode == "ppo" else None
            game_packs = [] if args.mode == "ppo" else None
            privileged_inputs = model.priv_critic is not None and args.omniscient_critic is not False
            decay_pool_results(pool, args.pool_rate_decay)
            held = {}  # GB that the learner / the inference servers held at the end of their part of the round
            if getattr(args, "release_gpu_cache", False):
                held["learner_held_gb"] = round(release_gpu_memory(args.device) / 2**30, 2)
                if hasattr(torch._C, "_host_emptyCache"):  # page-locked main memory of the last update: kept for reuse and rounded up, it grew every round
                    torch._C._host_emptyCache()
            if team:
                before = [(w, n) for _, w, n in pool]
                team.sync()
            games, results, elapsed = collect_online(args, iteration, port, pool, rng,
                hand_labels=model.config.hand_prediction and args.hand_aux_weight > 0,
                encode=(None if encoded_games is None else
                        encoder.configure(vocab, args, privileged_inputs, model.config) if encoder is not None else
                        lambda game: encode_trajectory(game, vocab, args, None, privileged_inputs, model.config)),
                encoded=encoded_games, packs=game_packs)
            if getattr(args, "release_gpu_cache", False):
                held["servers_held_gb"] = round(sum(answer["reserved"] for answer in
                                                    control_all(port, "release_memory")) / 2**30, 2)
            timer.mark("rollout")
            processors = near_gpu(args.device)
            if team:
                results, elapsed, usable, sampled, decisions = team.collect(
                    results, pool, before, elapsed, len(games), sum(len(g["Steps"]) for g in games))
                if not usable:
                    raise RuntimeError("Empty DDP rollout shard")
                # Worker failures can leave unequal counts. Drop only the excess, uniformly.
                if len(games) > usable:
                    keep = random.Random(args.seed + iteration).sample(range(len(games)), usable)
                    games = [games[i] for i in keep]
                    encoded_games = [encoded_games[i] for i in keep]
                    game_packs = [game_packs[i] for i in keep]
            # Calibration of the sampling model's values on this round's (unseen) games, summed over ranks.
            calibration_sums = value_calibration_sums(games)
            if team:
                calibration_sums = team.sum_floats(calibration_sums)
            calibration = value_calibration_metrics(calibration_sums)
            kl_weight = bc_anchor_weight(args, iteration, fraction)
            bc_weight = schedule(args.bc_aux_weight, 0, fraction)
            update_started = time.time()
            timer.mark("before_update")
            UPROF.start()
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            rollout_policy = None
            # Decision-level minibatches take the privileged baseline from private_row_values instead.
            if is_exit or args.kl_self_weight or (model.priv_critic is not None and args.omniscient_critic is not False
                                                  and getattr(args, "batch_mode", "games") != "decisions"):
                rollout_policy = deepcopy(model).eval().requires_grad_(False)
            train_games, val_games = split_own_games(games) if is_exit else (games, [])
            replay_games = []
            if is_exit and args.replay_frac and replay:
                available = [game for previous in replay for game in previous]
                replay_count = round(len(train_games) * args.replay_frac / (1 - args.replay_frac))
                replay_games = rng.sample(available, min(replay_count, len(available)))
            update_games = train_games + replay_games if replay_games else train_games
            if is_exit:
                pre = validate_own_games(model, init_policy if init_policy is not None else rollout_policy,
                                         val_games, vocab, args,
                                         init_policy=init_policy)
            adv, deviations = grouped_advantages(update_games, args.group_k if not is_exit else 1)
            ids = list(range(len(update_games)))
            rng.shuffle(ids)
            updates = []
            ppo_extra = {}
            if args.mode == "ppo":
                value_only = iteration <= args.value_warmup_iters
                trainable = [(param, param.requires_grad) for param in model.parameters()]
                if value_only:
                    for name, param in model.named_parameters():
                        param.requires_grad_(param.requires_grad and name.startswith(
                            ("priv_critic.",) if getattr(args, "warmup_critic_only", False) else
                            ("value_head.", "value_menu.", "priv_critic.")))
                epochs_run = 0
                if getattr(args, "rules_aux_weight", 0) and getattr(args, "rule_pos_weight", None) is None:
                    # Positive weights of rare rule events, from the first round's labels (kept for the run).
                    args.rule_pos_weight = (rule_positive_weights(
                        [{"Outcomes": g["Outcomes"]} for g in update_games if g.get("Outcomes") is not None],
                        args.rules_pos_cap, reduce=team.sum_counts if team else None) if args.rules_pos_cap > 1 else {})
                args._aux_grad_report = not value_only and any(
                    (getattr(args, name, 0) or 0) > 0 for name in ("delta6_aux_weight", "reply_aux_weight", "hand_aux_weight",
                                                                   "rules_aux_weight", "hp_aux_weight",
                                                                   "turns_aux_weight", "aux_weight"))
                if update_games is not games or len(encoded_games) != len(games):
                    raise RuntimeError("PPO update games differ from the encoded rollout games")
                encoded, encoded_games = encoded_games, None
                by_decisions = getattr(args, "batch_mode", "games") == "decisions"
                if by_decisions:
                    private_critic = model.priv_critic is not None and args.omniscient_critic is not False
                    if model.config.history_mode != "none" or (private_critic and not model.config.priv_residual):
                        raise ValueError("--batch-mode decisions needs a model without history layers "
                                         "and a private critic only of the residual kind (priv_residual)")
                prepack = os.environ.get("AUTOSTONE_PREPACK", "off")
                packed_round = None
                if by_decisions and prepack in ("cpu", "gpu"):
                    packed_args = (args.device, prepack, private_critic, model.config)
                    if getattr(args, "ppo_lite", False):
                        complete_worker_packs(game_packs, encoded, private_critic, model.config)
                    from_workers = (game_packs is not None and len(game_packs) == len(encoded)
                                    and all(p is not None for p in game_packs))
                    packed_round = (PackedRound.from_game_packs(game_packs, *packed_args) if from_workers
                                    else PackedRound.from_encoded(encoded, *packed_args))
                    game_packs = None
                    UPROF.count("prepack_from_workers", int(from_workers))
                    UPROF.mark("prepack_build")
                    if UPROF.enabled:
                        UPROF.count("prepack_mb", packed_round.bytes // 2**20)
                        for field, mask in (("tok", "tok_mask"), ("act", "act_mask")):
                            UPROF.count(f"round_{field}_width", packed_round.batch[mask].shape[1])
                            UPROF.count(f"round_{field}_fill_ppm", int(1e6 * packed_round.batch[mask].float().mean().item()))
                if by_decisions:
                    # After the prepack, so the private pass slices the packed round instead of packing it again.
                    private = (private_row_values(model, encoded, args, packed_round=packed_round,
                                                  chunk_rows=2048)  # 16384 rows ran out of memory on a 32 GB card
                               if private_critic and iteration > getattr(args, "priv_warmup_iters", 0) else None)
                    UPROF.mark("private_row_values")
                    row_targets = ppo_row_targets(update_games, encoded, args, private=private)
                    flat_targets = (tuple(np.concatenate(column) for column in zip(*row_targets))
                                    if packed_round is not None and getattr(args, "decision_shuffle", "rows") == "split"
                                    else None)
                UPROF.mark("setup_row_targets")
                prepack_check = os.environ.get("AUTOSTONE_PREPACK_CHECK") == "1"
                # Standard PPO: every epoch is one shuffled pass over all minibatches.
                slot_only, slot_log, slot_finish = getattr(args, "slot_only", False), {}, None
                slot_own = getattr(args, "slot_own_update", False) and not value_only
                if slot_only or slot_own:
                    import slot_only as slot_training
                    data = slot_training.slot_features(model, packed_round, update_games, encoded, row_targets, args, autocast,
                                                       ppo_policy_row, SLOT_CODE)
                    if slot_only:
                        updates.extend(slot_training.slot_only_update(model, optimizer, data, args, team))
                        epochs_run = int(updates[-1]["slot_epochs_run"])
                    else:
                        slot_log, slot_finish = slot_training.slot_own_update(model, optimizer, data, args, team)
                    del data
                    least = getattr(args, "slot_halve_below", 0)
                    if least:
                        ran = epochs_run if slot_only else slot_log["own_slot_epochs_run"]
                        slot_log.update(slot_used_lr_mult=args.slot_lr_mult)
                        args.slot_lr_mult = slot_training.next_rate(args.slot_lr_mult, ran, least)
                        slot_log.update(slot_next_lr_mult=args.slot_lr_mult)
                    UPROF.mark("slot_head_alone")
                for epoch in range(0 if slot_only else args.update_epochs):
                    if epoch:
                        rng.shuffle(ids)
                    epoch_updates = []
                    local_batch = args.batch_games // team.size if team else args.batch_games
                    if by_decisions:
                        shuffle = getattr(args, "decision_shuffle", "rows")
                        step_rng = minibatch_rng(args, iteration, epoch, rng, team)
                        plan = (split_minibatches(update_games, encoded, args.batch_decisions, step_rng, team)
                                if shuffle == "split" else
                                decision_minibatches(update_games, encoded, args.batch_decisions, step_rng, team,
                                                     shuffle == "games"))
                        UPROF.mark("minibatch_plan")
                        def update_call(step, rows_of, learner_model, value_only=value_only, **part):
                            """The step's generator for these rows; called without arguments, or with piece / pieces."""
                            index = packed_round.row_indices(rows_of) if flat_targets is not None else None
                            fixed = (tuple(column[index] for column in flat_targets) if index is not None else
                                     tuple(np.concatenate([row_targets[g][k][rows] for g, rows in rows_of])
                                           for k in range(2)))
                            sliced = ([slice_encoded(encoded[g], rows, True) for g, rows in rows_of]
                                      if packed_round is None or prepack_check or not getattr(args, "ppo_lite", False)
                                      else None)
                            UPROF.mark("slice_encoded")
                            lean = part.get("only") == "policy" and not prepack_check
                            packed = (packed_round.subset(rows_of, policy_only=lean, index=index)
                                      if packed_round is not None else None)
                            if packed is not None and prepack_check:
                                same_packed(packed, pack_trajectories(sliced, args.device, packed_round.privileged,
                                                                      model.config))
                                UPROF.count("prepack_checked", 1)
                            UPROF.mark("prepack_subset")
                            return functools.partial(
                                step, model, anchor, rollout_policy, optimizer, [update_games[g] for g, _ in rows_of],
                                vocab, args, np.zeros(len(rows_of)), kl_weight, bc_weight, None,
                                init_policy=init_policy, epochs=1, value_only=value_only,
                                encoded=sliced, packed=packed,
                                team=team, learner=learner_model, fixed_targets=fixed, **part)

                        for parts in plan:
                            if shuffle == "split":
                                cut = max(1, getattr(args, "accumulate", 1))
                                calls = [update_call(_online_update_steps, piece, None, only=only)
                                         for only, own in zip(("value", "policy"), parts) for piece in split_rows(own, cut)]
                                epoch_updates.append(accumulated_update(
                                    [lambda k, n, call=call: call(piece=k, pieces=n) for call in calls],
                                    args.adv_norm, team))
                                epoch_updates[-1]["batch_distinct_games"] = len(parts[0])
                                epoch_updates[-1]["batch_policy_games"] = len(parts[1])
                                continue
                            pieces = split_rows(parts, args.accumulate) if getattr(args, "accumulate", 1) > 1 else []
                            if pieces:
                                calls = [update_call(_online_update_steps, piece, None) for piece in pieces]
                                epoch_updates.append(accumulated_update(
                                    [lambda k, n, call=call: call(piece=k, pieces=n) for call in calls],
                                    args.adv_norm, team))
                            else:
                                epoch_updates.extend(update_call(online_update, parts, learner if team else None)())
                            epoch_updates[-1]["batch_distinct_games"] = len(parts)
                    for indices in ([] if by_decisions else batches(ids, local_batch)):
                        epoch_updates.extend(online_update(
                            model, anchor, rollout_policy, optimizer, [update_games[i] for i in indices], vocab, args,
                            adv[indices], kl_weight, bc_weight, None, init_policy=init_policy, epochs=1,
                            value_only=value_only, encoded=[encoded[i] for i in indices],
                            team=team, learner=learner if team else None))
                    UPROF.mark("between_batches")
                    if team:
                        team.reduce_epoch(epoch_updates)
                    UPROF.mark("reduce_epoch")
                    updates.extend(epoch_updates)
                    epochs_run += 1
                    epoch_kl = float(np.mean([u["approx_kl"] for u in epoch_updates]))
                    if args.target_kl and not value_only and epoch_kl > args.target_kl:
                        break
                if getattr(args, "value_phase", 0) and not value_only:
                    slot_log.update(value_phase(
                        model, args, team, optimizer, iteration, rng, update_games, encoded,
                        lambda piece: update_call(_online_update_steps, piece, None, value_only=True)))
                    UPROF.mark("value_phase")
                if slot_finish:
                    slot_finish()
                del encoded
                packed_round = None
                for param, flag in trainable:
                    param.requires_grad_(flag)
                ppo_extra = dict(value_warmup=value_only, epochs_run=epochs_run, optimizer_steps=len(updates), **slot_log)
                if UPROF.enabled:
                    UPROF.mark("after_epochs")
                    ppo_extra["update_profile"] = UPROF.report()
            else:
                for indices in batches(ids, args.batch_games):
                    expert_game = rng.choice(expert) if bc_weight else None
                    updates.extend(online_update(model, anchor, rollout_policy, optimizer,
                                                 [update_games[i] for i in indices], vocab, args, adv[indices],
                                                 kl_weight, bc_weight, expert_game, init_policy=init_policy))
            if not sum(u["policy_steps"] for u in updates):
                raise RuntimeError("No eligible online policy steps in this iteration")
            grad_reports = [u.pop("_grad_report") for u in updates if "_grad_report" in u]
            metrics = {key: float(np.mean([u[key] for u in updates])) for key in updates[0]}
            if "_hz0" in metrics:
                finish_horizon_metrics(metrics, model.config.horizon_gammas)
            if "_n_mull" in metrics:
                finish_exploration_metrics(metrics)
                metrics["uniform_kl_boost"] = uniform_kl_boost(args, args._iteration)
            if grad_reports:
                metrics.update(grad_reports[0])
            metrics.update(iteration=iteration, games=len(games), games_per_sec=len(games) / elapsed, lr=lr,
                           **({"mull_head_lr": lr * mull_head_lr_scale(args, iteration)} if model.mull_head is not None
                              else {}),
                           **({"mull_deck_lr": table_lr * getattr(args, "mull_deck_lr_mult", 1.0), "slot_lr": slot_lr * getattr(args, "slot_lr_mult", 1.0),
                               "mull_deck_norm": float(model.mull_deck.weight.detach().norm(dim=1).max())}
                              if getattr(model, "mull_deck", None) is not None else {}),
                           kl_bc_weight=kl_weight, kl_self_weight=args.kl_self_weight,
                           group_reward_std=float(np.mean(deviations)) if deviations else 0.0,
                           paired_groups=len(deviations), **ppo_extra,
                           rollout_seconds=round(elapsed, 1), update_seconds=round(time.time() - update_started, 1),
                           decisions=sum(len(game["Steps"]) for game in games),
                           learner_gpu_peak_gb=(round(torch.cuda.max_memory_allocated() / 2**30, 2)
                                                if torch.cuda.is_available() else None))
            timer.mark("update")
            if processors:
                os.sched_setaffinity(0, processors)  # before the next round starts its processes
            metrics.update(calibration)
            metrics.update(held)
            if team:
                metrics.update(world_size=team.size, games=sampled, decisions=decisions,
                               train_games=usable * team.size, games_per_sec=sampled / elapsed,
                               global_batch_games=args.batch_games,
                               learner_gpu_peak_gb=team.peak(metrics["learner_gpu_peak_gb"])
                               if metrics["learner_gpu_peak_gb"] is not None else None)
            if is_exit:
                post = validate_own_games(model, rollout_policy, val_games, vocab, args, init_policy=init_policy)
                metrics.update(train_games=len(train_games), val_games=len(val_games), replay_games=len(replay_games))
                metrics.update({f"{phase}_{key}": value for phase, data in (("pre", pre), ("post", post))
                                for key, value in data.items()})
                for key in ("search_policy_steps", "search_policy_losing_steps"):
                    metrics[key] = sum(u[key] for u in updates) // args.update_epochs
                if args.delta_turn_normalize:
                    metrics["delta_turn_normalize"] = True
                replay.append(train_games)
            del rollout_policy
            for name in ("self", "pool", "ema", "r12a", "v6fast", "v5"):
                values = results[name]
                metrics[f"games_vs_{name}"] = len(values)
                metrics[f"winrate_vs_{name}"] = float(np.mean(values)) if values else None
            if results["pool_detail"]:
                detail = defaultdict(list)
                for name, reward in results["pool_detail"]:
                    detail[name].append(reward)
                metrics["pool_opponents"] = {name: dict(games=len(v), winrate=float(np.mean(v)))
                                             for name, v in sorted(detail.items())}
            metrics["pool"] = [Path(entry[0]).name for entry in pool]
            path = args.out / f"iter-{iteration:04d}.pt"
            if leader:
                line = json.dumps(metrics, allow_nan=False)
                log.write(line + "\n")
                log.flush()
                print(line, flush=True)
                lineage = base_lineage[:-1] + [dict(base_lineage[-1], iteration=iteration)] if base_lineage else []
                if getattr(args, "mull_mode", "value") == "policy" and iteration >= (args.mull_teacher_iters or 0):
                    model.config = replace(model.config, mull_policy=True)
                save_checkpoint(path, model, vocab, iteration=iteration, **metadata, lineage=lineage,
                                # Fitted on this round's games: the values of the model *before* this update.
                                sampling_value_calibration=dict(calibration, of_iteration=iteration - 1),
                                training=dict(mode=args.mode, iteration=iteration, total_iters=args.total_iters,
                                              state_file=training_state_path(path).name,
                                              **online_provenance(args, metadata)))
                if ema is not None:
                    ema.update(model, iteration, vocab, metadata, lineage)
            if team:
                team.sync()  # The shared checkpoint must be closed before either server reloads.
            timer.mark("log_and_checkpoint")
            if getattr(args, "ema_weight", 0):
                args._ema_path = args.out / "ema.pt"
                args._ema_bootstrap = False
                args._ema_policy = model.config.mull_policy or (
                    args.mull_mode == "policy" and iteration >= (args.mull_teacher_iters or 0))
            if iteration + 1 < args.start_iter + args.iterations:
                control_all(port, "reload", slot=0, path=str(path.resolve()))
                args.model_tag = model_tag(path)
            timer.mark("server_reload")
            # Value-warmup iterations leave the policy as it was: not a new historical opponent.
            if iteration > getattr(args, "value_warmup_iters", 0):
                update_opponent_pool(pool, path, iteration, args)
            if team:
                team.capture_rng()
            if leader:
                save_training_state(training_state_path(path), args, iteration, optimizer, rng, pool,
                                    anchor_path, original_init)
                prune_online_outputs(args.out, iteration, args.keep_raw_rollouts, args.keep_states,
                                     (lambda file: file.unlink(missing_ok=True)) if getattr(args, "drop_old_rollouts", False) else archiver)
            timer.mark("state_and_prune")
            if team:
                team.sync()
            timer.mark("final_sync")
            times = timer.report(team)
            if leader:
                with (args.out / "round-times.jsonl").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(dict(iteration=iteration, since_run_start=round(
                        time.perf_counter() - run_started, 1), **times)) + "\n")


class OnlineEma:
    """Per-round exponential moving average of the learner's weights, for evaluation and deployment only (sampling and
    training never use it). Bias-corrected over this run's rounds: after round t the weights are
    sum_i d^(t-i) theta_i / sum_i d^(t-i), the same as averaging the run's iter-NNNN.pt files with weights d^(t-i).
    Written to <out>/ema.pt every round (with the weight sum, so --resume continues it) and kept as ema-NNNN.pt every
    --ema-keep-every rounds. A resume whose ema.pt is not from the previous round restarts the average."""

    def __init__(self, model, args, resumed, *, vocab=None):
        self.decay, self.every, self.out = args.ema_decay, args.ema_keep_every, args.out
        self.model = copy.deepcopy(model).eval().requires_grad_(False)
        self.weight = 0.0
        self.source = None
        self.policy = model.config.mull_policy
        path = args.out / "ema.pt"
        initial = getattr(args, "ema_init", None) if not resumed else None
        if initial or (resumed and path.exists()):
            path = initial or path
            saved = torch.load(path, map_location="cpu", weights_only=False)
            info = saved.get("ema", {})
            if (initial or info.get("iteration") == args.start_iter - 1) and info.get("decay") == self.decay:
                if vocab is not None and saved["vocab"] != vocab:
                    raise ValueError("EMA vocabulary differs from learner")
                self.policy = saved["config"].get("mull_policy", False)
                state = saved["state_dict"]
                if saved["config"].get("effect_labels", 6) != model.config.effect_labels:
                    state = convert_effect_heads(state)
                if model.config.card_options and not saved["config"].get("card_options"):
                    state, _ = add_card_options(state, saved["vocab"], model_config({"arch_version": 1, **saved["config"]}))
                self.model.load_state_dict(state)
                self.weight = float(info["weight"])
                self.source = path
            elif initial:
                raise ValueError("--ema-init requires an online EMA checkpoint with matching decay")
            else:
                print(json.dumps(dict(ema_restart=str(path), saved=info, start_iter=args.start_iter)), flush=True)

    @torch.no_grad()
    def update(self, model, iteration, vocab, metadata, lineage):
        self.weight = self.decay * self.weight + 1.0
        step = 1.0 / self.weight
        live = model.state_dict()
        for name, value in self.model.state_dict().items():
            if value.is_floating_point():
                value.lerp_(live[name].to(value.dtype), step)
            else:
                value.copy_(live[name])
        self.model.config = model.config
        info = dict(decay=self.decay, weight=self.weight, iteration=iteration)
        path = self.out / "ema.pt"
        save_checkpoint(path, self.model, vocab, iteration=iteration, **metadata, lineage=lineage, ema=info)
        if self.every and iteration % self.every == 0:
            shutil.copyfile(path, self.out / f"ema-{iteration:04d}.pt")


def gzip_rollout(file):
    """rollout-X.jsonl -> rollout-X.jsonl.gz. The raw file goes only once the complete .gz has its final name."""
    target = file.with_name(file.name + ".gz")
    partial = file.with_name(file.name + ".gz.partial")
    with file.open("rb") as source, gzip.open(partial, "wb", compresslevel=6) as sink:
        shutil.copyfileobj(source, sink, 1 << 20)
    os.replace(partial, target)
    file.unlink()


class RolloutArchiver:
    """Runs gzip_rollout in background threads (zlib releases the GIL), so that no card waits for it. A failed file
    keeps its raw data and raises on the next call or on leaving the context. Leaving normally waits for every file;
    leaving on an error drops the files not started, which stay raw and are compressed by a resumed run."""

    def __init__(self, workers=4):
        from concurrent.futures import ThreadPoolExecutor
        self.executor = ThreadPoolExecutor(workers, thread_name_prefix="gzip-rollout")
        self.jobs = {}

    def __call__(self, file):
        self.check()
        if file not in self.jobs:
            self.jobs[file] = self.executor.submit(gzip_rollout, file)

    def check(self):
        for file, job in list(self.jobs.items()):
            if job.done():
                del self.jobs[file]
                job.result()

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        self.executor.shutdown(wait=True, cancel_futures=kind is not None)
        if kind is None:
            self.check()


def near_gpu(device):
    """Lets this thread run only on the processors next to its graphics card; returns the processors allowed before (None: nothing changed).

    On a machine with two sockets a trainer on the far one keeps the round's data there: its update is 25-45 s slower and the other cards wait for
    it (three RTX 5090s). For the update only: the game processes, started later from this thread, need the processors of both sockets."""
    if not hasattr(os, "sched_setaffinity") or not torch.cuda.is_available() or os.environ.get("AUTOSTONE_NEAR_GPU") == "0":
        return None
    try:
        card = torch.cuda.get_device_properties(torch.device(device))
        bus = f"/sys/bus/pci/devices/{card.pci_domain_id:04x}:{card.pci_bus_id:02x}:{card.pci_device_id:02x}.0/local_cpulist"
        near = set()
        for part in Path(bus).read_text().strip().split(","):
            low, _, high = part.partition("-")
            near.update(range(int(low), int(high or low) + 1))
        allowed = os.sched_getaffinity(0)
        if not near & allowed or allowed <= near:
            return None
        os.sched_setaffinity(0, near & allowed)
        return allowed
    except (OSError, ValueError, AttributeError):
        return None  # only speed is lost


class RoundTimer:
    """Wall seconds of the consecutive stages of one training round; together they make up the whole round."""

    def __init__(self):
        self.started = self.last = time.perf_counter()
        self.stages = {}

    def mark(self, name):
        now = time.perf_counter()
        self.stages[name] = now - self.last
        self.last = now

    def report(self, team=None):
        """Per stage the slowest rank's seconds, so the stages can add up to more than total."""
        names = [*self.stages, "total"]
        values = [*self.stages.values(), self.last - self.started]
        if team:
            values = team.max_floats(values)
        return {name: round(value, 2) for name, value in zip(names, values)}


def prune_online_outputs(out, iteration, keep_raw_rollouts, keep_states, archive=None):
    """Disk retention for online runs. Rollouts older than the newest keep_raw_rollouts iterations are gzipped
    (rollout-NNNN-*.jsonl -> .jsonl.gz, about 25x smaller); resume states (iter-NNNN.state.pt) older than the newest
    keep_states are deleted. Checkpoints (iter-NNNN.pt) are always kept. None disables either rule.
    archive: called with each file to compress, e.g. a RolloutArchiver; default is gzip_rollout, in this thread."""
    def number(file):
        match = re.match(r"(?:rollout|iter)-(\d{4,})", file.name)
        return int(match.group(1)) if match else None

    if keep_raw_rollouts is not None:
        for file in sorted(out.glob("rollout-*.jsonl")):
            n = number(file)
            if n is None or n > iteration - keep_raw_rollouts:
                continue
            (archive or gzip_rollout)(file)
    if keep_states is not None:
        for file in sorted(out.glob("iter-*.state.pt")):
            n = number(file)
            if n is not None and n <= iteration - keep_states:
                file.unlink()


def add_delta_teacher_options(parser, default_tau):
    parser.add_argument("--delta-turn-normalize", action="store_true",
                        help="Weight each valid sibling group by the inverse count for its seat and turn.")
    parser.add_argument("--delta-teacher", default="v63_static", choices=DELTA_TEACHERS)
    parser.add_argument("--delta-teacher-lambda", type=float, default=1.0)
    parser.add_argument("--delta-teacher-tau", type=float, default=default_tau)
    parser.add_argument("--delta-student-tau", type=float, default=1.0)
    parser.add_argument("--delta-aux-teacher", choices=DELTA_TEACHERS, default=None)
    parser.add_argument("--delta-aux-weight", type=float, default=0.0)
    parser.add_argument("--delta-aux-tau", type=float, default=0.12)


def mode_defaults(mode):
    """Defaults of the shared options (seed, batch size, auxiliary weights) for each mode."""
    defaults = dict(seed=17, batch_games=2, aux_weight=0.1, hand_aux_weight=0.05)
    if mode == "bc":
        defaults.update(batch_games=8)
    elif mode == "value-ft":
        # Outcome labels only, like ppo: the hp/turns losses would also move the value head's hidden layer.
        defaults.update(batch_games=8, aux_weight=0.0)
    elif mode == "delta-ft":
        defaults.update(seed=42, batch_games=8)
    elif mode == "aux":
        defaults.update(batch_games=4, aux_weight=0.0, hand_aux_weight=0.0)
    elif mode == "ppo":
        # Plain PPO: policy, value and entropy only; no privileged critic, hand or hp/turns auxiliaries.
        defaults.update(aux_weight=0.0, hand_aux_weight=0.0, omniscient_critic=False)
    return defaults


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--out", type=Path, required=True)
    common.add_argument("--device", default="cuda")
    common.add_argument("--bf16", action="store_true")
    common.add_argument("--token-bucket-rows", type=int, default=256,
                        help="State blocks run on rows sorted by token count, this many rows a bucket, each padded only "
                             "to its longest row (AutoStoneNet.state_stack); 0 pads the whole batch to one length.")
    common.add_argument("--batch-games", type=int)
    common.add_argument("--loader-workers", type=int, default=2,
                        help="Processes that build offline batches ahead of the GPU step (aux); 0 builds them inline.")
    # Shared-parent options whose default differs by mode default to None and are resolved in main():
    # subparser set_defaults would edit the shared action and leak into every mode.
    common.add_argument("--seed", type=int, default=None)
    common.add_argument("--in-turn-vf-weight", type=float, default=0.25)
    common.add_argument("--turn0-weight", type=float, default=1.5)
    common.add_argument("--aux-weight", type=float, default=None)
    common.add_argument("--hand-aux-weight", type=float, default=None)
    common.add_argument("--value-menu", action="store_true",
                        help="Give the value head the legal-action menu (zero-initialized branch, see ModelConfig.value_menu).")
    common.add_argument("--priv-vf-weight", type=float, default=0.5)
    common.add_argument("--omniscient-critic", action=argparse.BooleanOptionalAction, default=None)
    common.add_argument("--priv-critic", choices=("pool", "attn"), default="pool",
                        help="Kind of central critic --omniscient-critic attaches to a checkpoint without one: the "
                             "pooled MLP or PrivAttnCritic (attention over the opponent's hand and deck).")
    eot_options = argparse.ArgumentParser(add_help=False)
    eot_options.add_argument("--mask-eot-dead-features", action="store_true", default=False,
                             help="Mask causally dead own features on end-of-turn inputs.")
    eot_options.add_argument("--eot-mask-version", type=int, choices=(1, 2, 3), default=None,
                             help="End-of-turn feature mask version. Versions 2 and 3 enable masking.")
    modes = parser.add_subparsers(dest="mode", required=True)
    bc = modes.add_parser("bc", parents=[common, eot_options], help="trajectory behavior cloning")
    bc.add_argument("--expert-dirs", type=Path, nargs="+", required=True)
    bc.add_argument("--embeddings", type=Path, default=DEFAULT_EMBEDDINGS)
    bc.add_argument("--init", type=Path, help="Start BC from a prepared checkpoint")
    bc.add_argument("--config", type=Path)
    bc.add_argument("--epochs", type=int, default=10)
    bc.add_argument("--lr", type=float, default=3e-4)
    bc.add_argument("--wd", type=float, default=0.02)
    bc.add_argument("--use-matchup-offset", action="store_true", help="train win logits relative to a matchup prior")
    bc.add_argument("--soft-kl-weight", type=float, default=0.5)
    bc.add_argument("--label-smoothing", type=float, default=0.02)
    bc.add_argument("--delta-aux-weight", type=float, default=0.25)

    value_ft = modes.add_parser("value-ft", parents=[common, eot_options],
                                help="outcome value fine-tuning with optional policy BC")
    value_ft.add_argument("--init", type=Path, required=True)
    value_ft.add_argument("--data-dirs", type=Path, nargs="+", required=True,
                          help="Directories of JSONL shards or individual JSONL files.")
    value_ft.add_argument("--val-dirs", type=Path, nargs="+", default=None,
                          help="Validation JSONL shards or directories, filtered by Seed %% val_mod == 0.")
    value_ft.add_argument("--epochs", type=int, default=6)
    value_ft.add_argument("--lr", type=float, default=1e-4)
    value_ft.add_argument("--lr-min-frac", type=float, default=0.1)
    value_ft.add_argument("--wd", type=float, default=0.01)
    value_ft.add_argument("--eot-vf-weight", type=float, default=2.5)
    value_ft.add_argument("--val-mod", type=int, default=10)
    value_ft.add_argument("--td-weight", type=float, default=0.0,
                          help="Blend weight for TD-lambda returns in value targets.")
    value_ft.add_argument("--lam-turn", type=float, default=0.8)
    value_ft.add_argument("--value-anchor-weight", type=float, default=0.0,
                          help="Weight on MSE to the initial value logits.")
    value_ft.add_argument("--freeze-trunk", action="store_true")
    value_ft.add_argument("--cache-features", action=argparse.BooleanOptionalAction, default=None,
                          help="Run the frozen trunk once per game and train the value heads on the kept features "
                               "(default: whenever --freeze-trunk allows it; about 5 KB of memory per state).")
    value_ft.add_argument("--feature-cache", type=Path, default=None,
                          help="File the features are saved to and read from, so that further runs on the same --init "
                               "and data (other learning rates, epochs, loss weights) skip the trunk entirely.")
    value_ft.add_argument("--freeze-policy-delta", action="store_true",
                          help="Freeze policy and sibling-advantage head parameters.")
    value_ft.add_argument("--policy-kl-weight", type=float, default=0.5)
    value_ft.add_argument("--policy-bc-weight", type=float, default=0.0)
    value_ft.add_argument("--label-smoothing", type=float, default=0.02)
    value_ft.add_argument("--soft-kl-weight", type=float, default=0.5)
    delta_ft = modes.add_parser("delta-ft", parents=[common, eot_options], help="listwise sibling advantage fine-tuning")
    delta_ft.add_argument("--data", type=Path, nargs="+", required=True)
    delta_ft.add_argument("--init", type=Path, required=True)
    delta_ft.add_argument("--epochs", type=int, default=6)
    delta_ft.add_argument("--lr", type=float, default=1e-4)
    delta_ft.add_argument("--lr-min-frac", type=float, default=0.1)
    delta_ft.add_argument("--batch-groups", type=int, default=16)
    delta_ft.add_argument("--delta-arch", type=int, choices=(1, 2), default=None)
    add_delta_teacher_options(delta_ft, 0.5)
    delta_ft.add_argument("--delta-w-adv", type=float, default=1.0)
    delta_ft.add_argument("--delta-w-vf", type=float, default=1.0)
    delta_ft.add_argument("--policy-kl-weight", type=float, default=0.1)
    delta_ft.add_argument("--value-anchor-weight", type=float, default=0.0)
    delta_ft.add_argument("--freeze-trunk", action="store_true")
    aux = modes.add_parser("aux", parents=[common],
                           help="P0.3 auxiliary pretraining (Delta6 + hand prediction, no policy imitation)")
    aux.add_argument("--init", type=Path, required=True)
    aux.add_argument("--data", type=Path, nargs="+", required=True, help="Rollout directories from v2_data.py collect.")
    aux.add_argument("--delta6-weight", type=float, default=1.0)
    aux.add_argument("--rules-weight", type=float, default=0.0,
                     help="Rule outcome tasks (deaths, divine shield, deathrattle, stat/cost changes, card counts). "
                          "Needs labels from `v2_data.py outcomes`.")
    aux.add_argument("--eval-train", action="store_true",
                     help="Also report metrics on the training games (overfitting diagnostic).")
    aux.add_argument("--eval-every", type=int, default=1, help="Epochs between evaluations.")
    aux.add_argument("--save-epochs", type=int, nargs="*", default=[],
                     help="Also keep a checkpoint aux-epochNN.pt after these epochs (aux-final.pt is the last one).")
    aux.add_argument("--freeze-trunk", action="store_true",
                     help="Train only the rule head on frozen features (diagnostic).")
    aux.add_argument("--head-lr-mult", type=float, default=10.0,
                     help="Learning-rate multiplier for the rule and hand heads (attached untrained).")
    aux.add_argument("--rules-ignore", nargs="*", default=["silenced"],
                     help="Rule tasks without loss (silence is too rare to learn).")
    aux.add_argument("--rules-pos-cap", type=float, default=10.0,
                     help="Positive weight of rare binary rule events: sqrt(neg/pos) clipped to [1, cap]; 1 disables.")
    aux.add_argument("--rules-quiet-weight", type=float, default=0.5,
                     help="Loss weight of rule labels on steps where nothing changes.")
    aux.add_argument("--rules-end-turn", action=argparse.BooleanOptionalAction, default=True,
                     help="Also train rule outcomes of END_TURN, which include the turn handover.")
    aux.add_argument("--value-weight", type=float, default=0.0,
                     help="Outcome value loss. Off by default: outcomes of near-random play are a weak label.")
    aux.add_argument("--epochs", type=int, default=3)
    aux.add_argument("--resume", action="store_true",
                     help="Continue from <out>/aux-resume.pt (saved after every epoch); --epochs may be raised.")
    aux.add_argument("--stop-after-epoch", type=int, default=0,
                     help="Pause after this epoch (the schedule still spans --epochs); continue with --resume.")
    aux.add_argument("--lr", type=float, default=1e-4)
    aux.add_argument("--lr-min-frac", type=float, default=0.1)
    aux.add_argument("--wd", type=float, default=0.01)
    aux.add_argument("--warmup-steps", type=int, default=50)
    aux.add_argument("--grad-every", type=int, default=25, help="Steps between per-loss gradient reports.")
    aux.add_argument("--val-mod", type=int, default=10)
    aux.add_argument("--holdout-families", nargs="*", default=["Mug Shaman"])
    aux.add_argument("--families", type=Path, default=DEFAULT_FAMILIES)
    aux.add_argument("--max-train-games", type=int, default=0)
    aux.add_argument("--max-val-games", type=int, default=128)
    for mode in ("grpo", "ppo", "exit"):
        is_exit = mode == "exit"
        online = modes.add_parser(mode, parents=[common, eot_options])
        if mode == "ppo":
            # Standard clipped PPO + GAE: no paired-seed groups, no KL to the starting policy (defaults set below).
            online.add_argument("--ddp", action="store_true",
                                help="torchrun with 2 or more local ranks (cards); seeds and batch sizes are global")
            online.add_argument("--gamma", type=float, default=1.0)
            online.add_argument("--slot-lr-mult", type=float, default=1.0,
                                help="Learning rate of the slot head (feature layout 8) relative to --lr.")
            online.add_argument("--slot-only", action="store_true",
                                help="Train nothing but the slot head, on features computed once per round (exp/slot_only.py). "
                                     "Needs --batch-mode decisions and AUTOSTONE_PREPACK.")
            online.add_argument("--slot-own-update", action="store_true",
                                help="Normal PPO for the rest of the model, but the slot head gets its own epochs as with --slot-only "
                                     "(same options) and takes no part in the PPO steps.")
            online.add_argument("--slot-halve-below", type=int, default=0,
                                help="Halve the slot head's learning rate for the next rounds when the KL limit stopped it before this many "
                                     "epochs (not below --lr; kept on resume through ppo-log.jsonl). 0: never.")
            online.add_argument("--slot-epochs", type=int, default=20)
            online.add_argument("--slot-batch", type=int, default=8192, help="Slot decisions per step, over all cards.")
            online.add_argument("--slot-kl", type=float, default=0.02, help="No further epoch once the KL of one passes this.")
            online.add_argument("--slot-entropy-coef", type=float, default=0.01)
            online.add_argument("--slot-kl-coef", type=float, default=0.0, help="Zero-avoiding term inside a card's slots (always logged).")
            online.add_argument("--slot-clip-grad", type=float, default=1.0)
            online.add_argument("--teach-share", type=float, default=0.0,
                                help="Search this share of the recorded decisions and teach the policy the search's target "
                                     "(policy * exp(win probability / --teach-tau)). The games still follow the policy.")
            online.add_argument("--teach-weight", type=float, default=1.0,
                                help="Weight of the teaching loss, a KL summed over the labelled and divided by all decisions.")
            online.add_argument("--teach-tau", type=float, default=0.02)
            online.add_argument("--teach-max-prob", type=float, default=0.99,
                                help="Do not search decisions where the policy is at least this sure.")
            online.add_argument("--teach-min-gain", type=float, default=0.0,
                                help="Label only decisions where the search claims at least this win probability more than the policy's favourite.")
            online.add_argument("--teach-opt", action="append", default=[], metavar="KEY=VALUE",
                                help="Search option of the teacher (default: the tuned search), e.g. turn_search=32.")
            online.add_argument("--pg-coef", type=float, default=1.0, help="Weight of the PPO policy loss (0: only teach).")
            online.add_argument("--mull-head-lr-mult", type=float, default=1.0,
                                help="Learning-rate multiplier for the mulligan head (zero-initialized, so it starts "
                                     "far from where it should be).")
            online.add_argument("--priv-lr-mult", type=float, default=1.0,
                                help="Learning-rate multiplier for the private critic (its own optimizer group).")
            online.add_argument("--warmup-critic-only", action="store_true",
                                help="In the --value-warmup-iters rounds train only the private critic; the value head "
                                     "stays as it is too.")
            online.add_argument("--priv-warmup-iters", type=int, default=0,
                                help="Train the private critic but keep the value head as the GAE baseline for this "
                                     "many iterations (--batch-mode decisions).")
            online.add_argument("--mull-head-lr-decay-iters", type=int, default=0,
                                help="Decay --mull-head-lr-mult linearly to 1 over this many iterations (0: constant).")
            online.add_argument("--vf-coef", type=float, default=1.0,
                                help="PPO value loss weight (also scales the hp/turns auxiliaries); the value warmup "
                                     "rounds train the value loss alone and ignore it.")
            online.add_argument("--rules-aux-weight", type=float, default=0.0,
                                help="Rule outcome loss in PPO; labels are written while sampling (rollout outcomes=1).")
            online.add_argument("--rules-ignore", nargs="*", default=["silenced"])
            online.add_argument("--rules-pos-cap", type=float, default=10.0)
            online.add_argument("--rules-quiet-weight", type=float, default=0.5)
            online.add_argument("--rules-end-turn", action=argparse.BooleanOptionalAction, default=True)
            online.add_argument("--batch-mode", choices=("games", "decisions"), default="games",
                                help="Minibatches of whole games (--batch-games) or decision-level shuffle "
                                     "(--batch-decisions policy rows per step, all ranks together).")
            online.add_argument("--ppo-fast-ops", type=parse_ppo_fast_ops, default=DEFAULT_PPO_FAST_OPS,
                                help="Learner-only kernels: actions,sparse,buckets,split,components, or none "
                                     "(default actions,sparse,buckets; A40 benchmark: update -17%%, round -10%%).")
            online.add_argument("--ppo-lite", action=argparse.BooleanOptionalAction, default=True,
                                help="Merge raw shards as bytes and avoid returning duplicate features from prepack workers "
                                     "(default on; --no-ppo-lite restores the old path).")
            online.add_argument("--ppo-compact-events", action="store_true",
                                help="Keep only event fields used by no-history PPO. Not for offline history training.")
            online.add_argument("--ppo-keep-shards", action=argparse.BooleanOptionalAction, default=True,
                                help="Save multi-process rollouts as ordered -partNNNN.jsonl files without merging "
                                     "(default on; --no-ppo-keep-shards writes one merged file per rollout).")
            online.add_argument("--batch-decisions", type=int, default=4096,
                                help="With --batch-mode decisions: target policy decisions per optimizer step.")
            online.add_argument("--decision-shuffle", choices=("rows", "games", "split"), default="rows",
                                help="With --batch-mode decisions: rows spreads each game's decisions over the epoch's "
                                     "steps; games keeps every game in one step (the value head cannot memorize results); split: "
                                     "games for the value and auxiliary losses, rows for the policy losses.")
            online.add_argument("--value-phase", type=int, default=0,
                                help="With --batch-mode decisions: after the round's update this many extra passes over "
                                     "whole games for the value head alone, everything else frozen.")
            online.add_argument("--turn-gae", type=float, default=0.0,
                                help="Advantages of plays: lambda 1 between decisions of one turn, this value into the "
                                     "seat's next turn (0: off, --gae-lambda for every decision). Values unchanged.")
            online.add_argument("--accumulate", type=int, default=1,
                                help="With --batch-mode decisions: compute each card's minibatch in N parts and add the "
                                     "gradients (1/N of the activations' memory; the step N times as many cards take).")
            online.add_argument("--horizon-aux-weight", type=float, default=0.0,
                                help="Weight of the signed multi-horizon outcome MSE (0 disables it).")
            online.add_argument("--horizon-gammas", type=parse_horizon_gammas, default="0.6,0.8,0.95",
                                help="Comma-separated per-turn discounts for the auxiliary head, independent of PPO gamma.")
            online.add_argument("--delta6-aux-weight", type=float, default=0.0,
                                help="Delta6 (chosen action's event delta) auxiliary loss; needs a Delta6 head.")
            online.add_argument("--overlap-rollouts", type=float, default=0.0,
                                help="Start the next opponent kind of a round when the running one has fewer games left "
                                     "than this times --workers, instead of after its last game (0: off; try 1).")
            online.add_argument("--release-gpu-cache", action="store_true",
                                help="The learner frees its cached GPU memory before sampling and the inference servers "
                                     "theirs before the update. For cards where both together do not fit.")
            online.add_argument("--delta6-item-weights", type=parse_item_weights, default=None,
                                help="Comma-separated factors, one per value of the Delta6 head in the order of "
                                     "EFFECT_NAMES (default: all 1). The logged delta6_loss contains them.")
            online.add_argument("--effect-labels", type=int, choices=EFFECT_LABELS, default=None,
                                help="What the action-effect and reply heads predict: 6 = Delta6, 11 = mana left and the "
                                     "changes of health, board count, attack and health of both sides and both hands. "
                                     "Default: the checkpoint's own; a resumed run may switch from 6.")
            online.add_argument("--card-options", action="store_true",
                                help="Tell apart the two options of choose-one and either-side cards and the upper and "
                                     "lower half of assembled cards. Added to the loaded checkpoint without changing "
                                     "its outputs; checkpoints that have it keep it.")
            online.add_argument("--reply-aux-weight", type=float, default=0.0,
                                help="Opponent-reply head (end-of-turn states: next opponent turn's summed Delta6, "
                                     "expected value); > 0 attaches the head.")
            online.add_argument("--reply-quantile", type=float, default=None,
                                help="Also train the head's second half as this quantile (e.g. 0.9, the harder replies).")
            online.add_argument("--hp-aux-weight", type=float, default=None,
                                help="Hit-point difference auxiliary weight (default --aux-weight).")
            online.add_argument("--turns-aux-weight", type=float, default=None,
                                help="Remaining-turns auxiliary weight (default --aux-weight).")
            online.add_argument("--hp-target", choices=("current", "final"), default="current",
                                help="Hit-point target: the state's current difference or the game's final one.")
            online.add_argument("--gae-lambda", type=float, default=0.98)
            online.add_argument("--adv-norm", type=int, choices=(0, 1), default=1,
                                help="Normalize advantages within each minibatch.")
            online.add_argument("--target-kl", type=float, default=0.0,
                                help="Stop the iteration's remaining epochs once an epoch's mean approx KL exceeds this.")
            online.add_argument("--value-warmup-iters", type=int, default=0,
                                help="Iterations (counted from 1) that train only the value head before policy updates.")
        online.add_argument("--init", type=Path)
        online.add_argument("--resume", type=Path, default=None,
                            help="Continue from iter-NNNN.pt and its .state.pt (optimizer, RNG, opponent pool).")
        online.add_argument("--decks", type=resolve_deck_pool, default=DEFAULT_DECKS,
                            help=f"Deck pool played by rollout workers: a pool name ({DEFAULT_DECK_POOL} by default; "
                                 "see exp/decks/ladder-3722/*/decks.json) or a path. Passed as an absolute path.")
        online.add_argument("--deck-weights", type=deck_weight_mode, default="uniform",
                            help="How often rollouts deal each deck: uniform, by the square root (sqrt) of its ladder "
                                 "popularity (stats.json next to the pool's decks.json), by the popularity itself (usage), "
                                 "or by a JSON file {deck label: multiple}; decks it does not name count once.")
        online.add_argument("--mirror-share", type=float, default=0.1,
                            help="Share of the rollout seeds, whoever the opponent is, that deal both players the same "
                                 "deck. All other games pair two different decks. About 5%% of ladder games are mirrors.")
        online.add_argument("--primary-decks", type=primary_deck_list, default=None,
                            help="JSON list of deck labels: the learner's seat holds only these, in turn; the opponent's "
                                 "decks follow --deck-weights. For specialist runs without self-play (--self-weight 0).")
        online.add_argument("--mull-deck-lr-mult", type=float, default=1.0,
                            help="Learning rate of the mulligan head's table of enemy archetypes, multiple of --lr.")
        online.add_argument("--mull-hide", type=float, default=0.,
                            help="Models with mull_decks: share of the seats whose mulligan head is not told the enemy's "
                                 "archetype (row 0), so that it also learns to answer for unknown decks.")
        online.add_argument("--infer-decks", type=resolve_deck_pool, default=None,
                            help="Public deck population for hidden-card inference, name or path (default: --decks).")
        online.add_argument("--history-mode", choices=HISTORY_MODES, default=None)
        online.add_argument("--anchor", type=Path)
        online.add_argument("--expand-vocab-embeddings", type=Path, default=None)
        online.add_argument("--lr", type=float, default=3e-5)
        online.add_argument("--lr-min-frac", type=float, default=0.1)
        online.add_argument("--iterations", type=int, default=20)
        online.add_argument("--start-iter", type=int, default=1)
        online.add_argument("--total-iters", type=int)
        online.add_argument("--lr-first-iter", type=int, default=1,
                            help="Round in which the cosine of the learning rate starts (a branch that goes on from a later round).")
        online.add_argument("--lr-plan", default="", help="Learning rate from point to point instead of one cosine: \"802:2.5e-5 806:1e-4:linear 831:2.5e-5\" (round_lr).")
        online.add_argument("--update-epochs", type=int, default=2)
        online.add_argument("--first", type=int, default=6900000)
        online.add_argument("--rollout-seeds", type=int, default=4)
        online.add_argument("--workers", type=int, default=4)
        online.add_argument("--rollout-procs", type=int, default=8)
        online.add_argument("--group-opponents", action=argparse.BooleanOptionalAction, default=True,
                            help="Give each rank, worker process and inference server only a few of the round's "
                                 "opponent models (larger batches). The draw of opponents is unchanged.")
        online.add_argument("--encode-procs", type=int, default=8,
                            help="PPO: processes that parse and encode games while sampling (0: one thread).")
        online.add_argument("--group-k", type=int, default=4)
        if mode == "ppo":
            online.add_argument("--measure-missed-damage", action="store_true",
                                help="Run diagnostic end-turn clones during PPO rollouts (off by default).")
        online.add_argument("--rollout-k", type=int, default=16 if is_exit else 1)
        online.add_argument("--search-mode", choices=("gumbel", "legacy"), default="gumbel" if is_exit else "legacy")
        online.add_argument("--gumbel-m", type=int, default=8)
        online.add_argument("--gumbel-scale", type=float, default=1.0 if is_exit else 0.0)
        online.add_argument("--gumbel-cvisit", type=float, default=10.0)
        online.add_argument("--gumbel-cscale", type=float, default=0.5)
        online.add_argument("--lethal-k", type=int, default=64 if is_exit else 0)
        online.add_argument("--plan-reuse", type=int, choices=(0, 1), default=0)
        add_reply_search_options(online)
        online.add_argument("--mull-draws", type=int, default=4)
        online.add_argument("--mull-mode", choices=("value", "policy"), default="policy",
                            help="Mulligan by the policy, one keep/replace step per card (default), or by value "
                                 "enumeration (set value for checkpoints that never learned to mulligan).")
        online.add_argument("--mull-teacher-iters", type=int, default=0,
                            help="First iterations that record the value mulligan's choices for distillation "
                                 "(default 0: the policy learns to mulligan from the start).")
        online.add_argument("--mull-distill-weight", type=float, default=1.0,
                            help="Cross-entropy weight on recorded value-mulligan choices.")
        online.add_argument("--keep-raw-rollouts", type=int, default=None,
                            help="Gzip rollout files older than the newest N iterations (ppo default 2; off otherwise).")
        online.add_argument("--drop-old-rollouts", action="store_true",
                            help="Delete the rollouts --keep-raw-rollouts would gzip (rented machines: the memory disk counts as memory).")
        online.add_argument("--keep-states", type=int, default=None,
                            help="Delete iter-NNNN.state.pt older than the newest N iterations (ppo default 2).")
        online.add_argument("--quest-keep", choices=("all", "v2"), default="all",
                            help="Mulligan always keeps every Quest (all) or only TLC_460/TLC_817 (v2, ppo default).")
        online.add_argument("--placement-rule", type=int, choices=(0, 1, 2, 3, 4, 5, 6), default=0,
                            help="Minion placement in rollouts: 0 legacy pruning, 1 V2 fixed slots (ppo default), "
                                 "2 as 1 with Shaman Heralds left of their partner, 3 as 2 with a choice of what Cho'gall's Soldiers eat, "
                                 "4 as 3 with a slot of its own for the enemy side.")
        online.add_argument("--temperature", type=float, default=1.0)
        online.add_argument("--lam-turn", type=float, default=0.8)
        online.add_argument("--gae-weight", type=float, default=1.0)
        online.add_argument("--td-weight", type=float, default=0.5)
        online.add_argument("--eot-vf-weight", type=float, default=2.5 if is_exit else 1.0)
        online.add_argument("--pbrs-coef", type=float, default=0.0)
        online.add_argument("--pbrs-unistone")
        online.add_argument("--anchor-mode", choices=("decay", "self", "bc"), default="decay" if is_exit else "bc")
        online.add_argument("--kl-self-weight", type=float, default=0.02 if is_exit else 0.0)
        online.add_argument("--kl-bc-start", type=float, default=0.01 if is_exit else 0.02)
        online.add_argument("--kl-bc-end", type=float, default=0.003)
        online.add_argument("--kl-bc-zero-iter", type=int, default=3)
        online.add_argument("--bc-aux-weight", type=float, default=0.0)
        online.add_argument("--bc-aux-dirs", type=Path, nargs="+")
        online.add_argument("--clip", type=float, default=0.2)
        online.add_argument("--entropy-coef", type=float, default=0.01)
        online.add_argument("--entropy-coef-choice", type=float, default=None, help="PPO: entropy bonus for open choices "
                            "(Discover, Assemble, ...) (default: --entropy-coef).")
        online.add_argument("--entropy-coef-mode", type=float, default=None, help="PPO: entropy bonus for the mode of a "
                            "Choose One or either-side card, given the card (default: that of open choices).")
        online.add_argument("--entropy-coef-mull", type=float, default=None,
                            help="PPO: entropy bonus for mulligan decisions (default: --entropy-coef).")
        online.add_argument("--uniform-kl-coef", type=float, default=0.0,
                            help="PPO: weight of the zero-avoiding term KL(uniform || policy), see choice_uniform.")
        online.add_argument("--uniform-kl-coef-choice", type=float, default=None,
                            help="The same for open choices (default: --uniform-kl-coef).")
        online.add_argument("--uniform-kl-coef-mode", type=float, default=None,
                            help="The same for the mode of a Choose One card (default: that of open choices).")
        online.add_argument("--uniform-kl-coef-mull", type=float, default=None,
                            help="The same for mulligan decisions (default: --uniform-kl-coef).")
        online.add_argument("--weight-decay", type=float, nargs=4, metavar=("MAIN", "VALUE_HEAD", "VALUE_MENU", "CARD_DELTA"),
                            default=None, help="PPO: AdamW weight decay per part (default: .01 .05 .05 .05, or that of the "
                            "resumed run).")
        online.add_argument("--uniform-kl-boost", type=float, nargs=3, metavar=("FACTOR", "FIRST", "LAST"), default=None,
                            help="PPO: multiply the --uniform-kl coefficients by FACTOR in round FIRST, falling "
                                 "geometrically to 1 in round LAST.")
        online.add_argument("--awr-temperature", type=float, default=0.5)
        online.add_argument("--self-weight", type=float, default=0.5)
        online.add_argument("--pool-weight", type=float, default=0.5)
        online.add_argument("--ema-weight", type=float, default=0, help="PPO opponent weight for the previous online EMA.")
        online.add_argument("--ema-init", type=Path, help="Seed a fresh PPO run from a matching online EMA file.")
        online.add_argument("--r12a-weight", type=float, default=0, help="PPO opponent weight for frozen r12a.")
        online.add_argument("--r12a-ckpt", type=Path)
        online.add_argument("--v6fast-weight", type=float, default=0.0)
        online.add_argument("--v6fast-unistone")
        online.add_argument("--v5-weight", type=float, default=0.0)
        online.add_argument("--pool-every", type=int, default=1,
                            help="Keep a long-term snapshot every N iterations (ppo default 5).")
        online.add_argument("--pool-size", type=int, default=8,
                            help="Most historical opponents: the start checkpoint, --pool-recent, then snapshots.")
        online.add_argument("--pool-recent", type=int, default=8,
                            help="Newest iterations always in the pool (ppo default 0: the newest one equals the learner).")
        online.add_argument("--pool-ckpts", nargs="+", type=Path)
        online.add_argument("--pool-newest", action="store_true",
                            help="A full pool keeps the newest snapshots instead of snapshots spread over the whole run.")
        online.add_argument("--pool-pin", nargs="+", type=Path,
                            help="Checkpoints that stay in the pool for the whole run (they count towards --pool-size).")
        online.add_argument("--pool-rate-decay", type=float, default=0.9,
                            help="Per-round factor on the historical opponents' win / game counts before the new round is "
                                 "added (0.9: roughly the last 10 rounds decide who is drawn; 1: the whole run).")
        online.add_argument("--ema-decay", type=float, default=0.98,
                            help="Per-round EMA of the weights, saved as ema.pt and ema-NNNN.pt (0 disables it). "
                                 "Not used for sampling or training. Default from the round 226 sweep: "
                                 "0.98 beat 0.7-0.95 (61.0%% vs r12a, r226 57.4%%).")
        online.add_argument("--ema-keep-every", type=int, default=25,
                            help="Keep a copy of the EMA as ema-NNNN.pt every N rounds (0: only ema.pt).")
        online.add_argument("--pool-from-init", action=argparse.BooleanOptionalAction, default=True,
                            help="Without --pool-ckpts, ppo starts with the opponent pool saved next to --init "
                                 "(iter-NNNN.state.pt of the run it comes from).")
        online.add_argument("--replay-rounds", type=int, default=1 if is_exit else 0)
        online.add_argument("--replay-frac", type=float, default=0.25)
        online.add_argument("--replay-from", type=Path, nargs="+", default=[],
                            help="Previous round output directories containing training rollout shards.")
        online.add_argument("--port", type=int, default=0)
        online.add_argument("--inference-servers", type=int, default=1,
                            help="Inference server processes on the device, each with its own GIL; C# game threads are spread over them (default 1).")
        online.add_argument("--single-copy-pack", action="store_true",
                            help="Inference servers build each batch in one buffer and copy it to the GPU once. Same tensors.")
        online.add_argument("--compile", action="store_true")
        online.add_argument("--dotnet", type=Path, default=DEFAULT_DOTNET)
        online.add_argument("--worker", type=Path, default=DEFAULT_WORKER)
        online.add_argument("--worker-timeout", type=int, default=3600)
        if is_exit:
            online.add_argument("--delta-arch", type=int, choices=(1, 2), default=None)
            online.add_argument("--delta-w-adv", type=float, default=0.0)
            add_delta_teacher_options(online, 0.12)
            online.add_argument("--delta-max-groups-per-step", type=int, default=24)
            online.add_argument("--exit-vf-weight", type=float, default=1.0)
            online.add_argument("--eot-hist-consist-coef", type=float, default=0.0)
            online.add_argument("--value-anchor-weight", type=float, default=0.0)
            online.add_argument("--v-mono-weight", type=float, default=0.0)
            online.add_argument("--v-mono-margin", type=float, default=0.010)
            online.add_argument("--v-mono-max-rows", type=int, default=32)
            offline = online.add_mutually_exclusive_group()
            offline.add_argument("--offline-dirs", type=Path, nargs="+", default=[],
                                 help="Train from saved rollout shards using --init as the collector prior.")
            offline.add_argument("--offline-pairs", type=parse_offline_pair, nargs="+", default=[],
                                 metavar="DIR=PRIOR_CKPT",
                                 help="Train jointly from saved rollout shards and their collector checkpoints.")
            online.add_argument("--dry-run-target-kl", action="store_true",
                                help="Measure offline target KL without training.")
            online.add_argument("--best-metric", choices=("policy_kl", "eot_vf", "combo"), default="policy_kl",
                                help="Validation metric to minimize when saving the best offline checkpoint.")
        if mode == "ppo":
            # After every argument exists: set_defaults only overrides defaults of arguments already added.
            # A constant learning rate (lr_min_frac 1) until the first iteration shows how training behaves.
            online.set_defaults(group_k=1, anchor_mode="self", kl_bc_start=0.0, kl_bc_end=0.0, td_weight=1.0,
                                lr_min_frac=1.0, placement_rule=1, mull_draws=4, quest_keep="v2",
                                keep_raw_rollouts=2, keep_states=2, target_kl=0.05,
                                self_weight=0.8, pool_weight=0.2, pool_size=20, pool_every=5, pool_recent=0)
    argv = sys.argv[1:]
    if argv[:1] == ["--mode"] and len(argv) > 1 and argv[1] in ("delta-ft", "exit"):
        argv = argv[1:]
    args = parser.parse_args(argv)
    for name, value in mode_defaults(args.mode).items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    if not math.isfinite(args.hand_aux_weight) or args.hand_aux_weight < 0:
        parser.error("--hand-aux-weight must be finite and nonnegative")
    if args.batch_games < 1:
        parser.error("--batch-games must be positive")
    if args.token_bucket_rows < 0:
        parser.error("--token-bucket-rows must be non-negative")
    AutoStoneNet.token_bucket_rows = args.token_bucket_rows
    if getattr(args, "loader_workers", 0) < 0:
        parser.error("--loader-workers must be non-negative")
    if args.mode in ("delta-ft", "exit"):
        if not math.isfinite(args.delta_aux_weight) or args.delta_aux_weight < 0:
            parser.error("--delta-aux-weight must be finite and nonnegative")
        if not math.isfinite(args.delta_aux_tau) or args.delta_aux_tau <= 0:
            parser.error("--delta-aux-tau must be finite and positive")
        uses_scale_blend = args.delta_teacher in DELTA_SCALE_BLENDS or args.delta_aux_teacher in DELTA_SCALE_BLENDS
        if uses_scale_blend and not 0 <= args.delta_teacher_lambda <= 1:
            parser.error("--delta-teacher-lambda must be in [0, 1] for scale-matched blends")
    if args.mode == "aux":
        for name in ("delta6-weight", "rules-weight", "hand-aux-weight", "value-weight", "aux-weight", "lr", "wd",
                     "head-lr-mult", "rules-pos-cap", "rules-quiet-weight"):
            value = getattr(args, name.replace("-", "_"))
            if not math.isfinite(value) or value < 0:
                parser.error(f"--{name} must be finite and nonnegative")
        if min(args.epochs, args.grad_every, args.max_val_games, args.warmup_steps, args.eval_every) < 1 or not 0 < args.lr_min_frac <= 1:
            parser.error("Invalid aux epochs, schedule or validation size")
    elif args.mode == "bc":
        if args.epochs < 1 or not (0 <= args.soft_kl_weight <= 1 and 0 <= args.label_smoothing < 1):
            parser.error("Invalid BC epochs, KL weight, or label smoothing")
        if not math.isfinite(args.delta_aux_weight) or args.delta_aux_weight < 0:
            parser.error("--delta-aux-weight must be finite and nonnegative")
    elif args.mode == "delta-ft":
        if min(args.epochs, args.batch_groups) < 1:
            parser.error("--epochs and --batch-groups must be positive")
        for name in ("lr", "delta-teacher-tau", "delta-student-tau"):
            value = getattr(args, name.replace("-", "_"))
            if not math.isfinite(value) or value <= 0:
                parser.error(f"--{name} must be finite and positive")
        if not 0 < args.lr_min_frac <= 1 or not math.isfinite(args.delta_teacher_lambda):
            parser.error("Expected --lr-min-frac in (0, 1] and a finite --delta-teacher-lambda")
        for name in ("delta-w-adv", "delta-w-vf", "policy-kl-weight", "value-anchor-weight", "aux-weight"):
            value = getattr(args, name.replace("-", "_"))
            if not math.isfinite(value) or value < 0:
                parser.error(f"--{name} must be finite and nonnegative")
    elif args.mode == "value-ft":
        if args.epochs < 1:
            parser.error("--epochs must be at least 1")
        if args.val_mod < 2:
            parser.error("--val-mod must be at least 2")
        if not 0 < args.lr_min_frac <= 1.0:
            parser.error("--lr-min-frac must be in (0, 1]")
        for name in ("lr", "wd", "eot-vf-weight", "policy-kl-weight", "policy-bc-weight", "value-anchor-weight"):
            value = getattr(args, name.replace("-", "_"))
            if not math.isfinite(value) or value < 0:
                parser.error(f"--{name} must be finite and nonnegative")
        for name in ("td-weight", "lam-turn"):
            if not 0 <= getattr(args, name.replace("-", "_")) <= 1:
                parser.error(f"--{name} must be in [0, 1]")
        if not 0 <= args.soft_kl_weight <= 1:
            parser.error("--soft-kl-weight must be in [0, 1]")
        if not 0 <= args.label_smoothing < 1:
            parser.error("--label-smoothing must be in [0, 1)")
        if args.policy_bc_weight > 0 and args.freeze_trunk:
            parser.error("--policy-bc-weight must be zero with --freeze-trunk")
        if args.freeze_policy_delta and args.freeze_trunk:
            parser.error("--freeze-policy-delta cannot be combined with --freeze-trunk")
        if args.freeze_policy_delta and args.policy_bc_weight > 0:
            parser.error("--policy-bc-weight must be zero with --freeze-policy-delta")
    else:
        try:
            args.decks_info = deck_pool_info(args.decks)
            args.infer_decks_info = deck_pool_info(args.infer_decks) if args.infer_decks else None
            if args.resume is not None:
                apply_resume(args)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        if args.init is None:
            parser.error("--init or --resume is required")
        try:
            effective_search = nondefault_search_options(args)
        except ValueError as error:
            parser.error(str(error))
        args.q_norm = effective_search.get("q_norm", "none")
        if args.rollout_procs < 1:
            parser.error("--rollout-procs must be positive")
        if args.mode == "exit":
            if args.dry_run_target_kl and not (args.offline_dirs or args.offline_pairs):
                parser.error("--dry-run-target-kl requires --offline-dirs or --offline-pairs")
            for name in ("delta-w-adv", "exit-vf-weight", "eot-hist-consist-coef", "value-anchor-weight"):
                value = getattr(args, name.replace("-", "_"))
                if not math.isfinite(value) or value < 0:
                    parser.error(f"--{name} must be finite and nonnegative")
            if not math.isfinite(args.v_mono_weight) or args.v_mono_weight < 0:
                parser.error("--v-mono-weight must be finite and nonnegative")
            if not math.isfinite(args.v_mono_margin):
                parser.error("--v-mono-margin must be finite")
            if args.v_mono_max_rows < 1:
                parser.error("--v-mono-max-rows must be positive")
            for name in ("delta-teacher-tau", "delta-student-tau"):
                value = getattr(args, name.replace("-", "_"))
                if not math.isfinite(value) or value <= 0:
                    parser.error(f"--{name} must be finite and positive")
            if not math.isfinite(args.delta_teacher_lambda):
                parser.error("--delta-teacher-lambda must be finite")
            if args.delta_max_groups_per_step < 1:
                parser.error("--delta-max-groups-per-step must be positive")
        if not 0 < args.lr_min_frac <= 1.0:
            parser.error("--lr-min-frac must be in (0, 1]")
        last_iter = args.start_iter + args.iterations - 1
        if args.total_iters is None:
            args.total_iters = last_iter
        if not 1 <= args.group_k <= 8 or min(args.rollout_seeds, args.workers, args.iterations,
                                              args.update_epochs, args.pool_size, args.pool_every, args.start_iter) < 1 \
                or args.pool_recent < 0 \
                or args.pool_pin and len(set(args.pool_pin)) + args.pool_recent >= args.pool_size:
            parser.error("Invalid online batch or iteration sizes")
        if args.total_iters < last_iter:
            parser.error("--total-iters must include the last requested iteration")
        if not 1 <= args.lr_first_iter <= args.total_iters:
            parser.error("--lr-first-iter must be between 1 and --total-iters")
        if args.lr_plan:
            try:
                read_lr_plan(args.lr_plan)
            except (ValueError, IndexError) as error:
                parser.error(f"--lr-plan: {error}")
        if not (1 <= args.rollout_k <= 65535 and 0 <= args.lethal_k <= 65535 and
                min(args.gumbel_m, args.mull_draws) >= 1 and min(args.reply_w, args.reply_top) >= 0):
            parser.error("Invalid online search budget")
        regularization = (args.kl_self_weight, args.kl_bc_start, args.kl_bc_end, args.eot_vf_weight)
        search_coefficients = (args.gumbel_scale, args.gumbel_cvisit, args.gumbel_cscale)
        if any(not math.isfinite(x) or x < 0 for x in regularization + search_coefficients):
            parser.error("Search, EOT and KL weights must be finite and nonnegative")
        if args.kl_bc_zero_iter < 1 or args.replay_rounds < 0 or not 0 <= args.replay_frac < 1:
            parser.error("Invalid BC KL decay or replay options")
        if getattr(args, "accumulate", 1) < 1 or getattr(args, "accumulate", 1) > 1 and args.batch_mode != "decisions":
            parser.error("--accumulate needs --batch-mode decisions")
        if args.inference_servers < 1:
            parser.error("--inference-servers must be positive")
        if args.mode in ("grpo", "ppo") and args.rollout_k != 1:
            parser.error(f"{args.mode.upper()} requires direct sampling (--rollout-k 1)")
        if args.mode == "ppo":
            if not math.isfinite(args.horizon_aux_weight) or args.horizon_aux_weight < 0:
                parser.error("--horizon-aux-weight must be finite and nonnegative")
            if not 0 <= args.teach_share <= 1 or args.teach_weight < 0 or args.teach_tau <= 0 or args.pg_coef < 0 or not 0 <= args.teach_min_gain < 1:
                parser.error("Invalid --teach-share, --teach-weight, --teach-tau or --pg-coef")
            if args.group_k != 1:
                parser.error("PPO samples independent games (--group-k 1)")
            if args.warmup_critic_only and not args.omniscient_critic:
                parser.error("--warmup-critic-only needs --omniscient-critic")
            if not (0 <= args.gamma <= 1 and 0 <= args.gae_lambda <= 1) or args.target_kl < 0 or args.value_warmup_iters < 0:
                parser.error("Invalid --gamma, --gae-lambda, --target-kl or --value-warmup-iters")
            if args.value_phase < 0 or args.value_phase and args.batch_mode != "decisions":
                parser.error("--value-phase needs --batch-mode decisions")
            if min([args.uniform_kl_coef] + [value for value in (
                    args.entropy_coef_choice, args.entropy_coef_mull, args.entropy_coef_mode, args.uniform_kl_coef_choice,
                    args.uniform_kl_coef_mull, args.uniform_kl_coef_mode) if value is not None]) < 0:
                parser.error("The entropy and --uniform-kl coefficients cannot be negative")
            if args.weight_decay and min(args.weight_decay) < 0:
                parser.error("--weight-decay cannot be negative")
            if args.uniform_kl_boost and (args.uniform_kl_boost[0] <= 0 or args.uniform_kl_boost[2] <= args.uniform_kl_boost[1]):
                parser.error("--uniform-kl-boost needs a positive factor and LAST after FIRST")
            if args.bc_aux_weight:
                parser.error("PPO does not use --bc-aux-weight")
        if any(v is not None and v < 1 for v in (args.keep_raw_rollouts, args.keep_states)):
            parser.error("--keep-raw-rollouts and --keep-states must be at least 1")
        if args.primary_decks and args.self_weight:
            parser.error("--primary-decks is for runs against other models: use --self-weight 0")
        weights = (args.self_weight, args.pool_weight, args.v6fast_weight, args.v5_weight,
                   args.ema_weight, args.r12a_weight)
        if any(not math.isfinite(w) for w in weights):
            parser.error("Opponent weights must be finite")
        if args.ema_weight or args.r12a_weight or args.ema_init:
            if args.mode != "ppo" or args.pool_size + bool(args.ema_weight) + bool(args.r12a_weight) > 255:
                parser.error("Mixed opponents need PPO and at most 255 opponent slots")
            if (args.ema_weight or args.ema_init) and not 0 < args.ema_decay < 1:
                parser.error("EMA opponent needs 0 < --ema-decay < 1")
            if args.r12a_weight and not (args.r12a_ckpt and args.r12a_ckpt.is_file()):
                parser.error("--r12a-weight needs an existing --r12a-ckpt")
        if min(weights) < 0 or sum(weights) <= 0 or (args.v6fast_weight and not args.v6fast_unistone):
            parser.error("Invalid opponent mix or missing --v6fast-unistone")
        if args.temperature <= 0 or args.awr_temperature <= 0 or not 0 <= args.lam_turn <= 1 or not 0 <= args.td_weight <= 1:
            parser.error("Invalid temperature, lambda, or TD weight")
        if args.pbrs_coef and not args.pbrs_unistone:
            parser.error("--pbrs-coef requires --pbrs-unistone")
        if args.bc_aux_weight < 0 or (args.bc_aux_weight and not args.bc_aux_dirs):
            parser.error("A positive --bc-aux-weight requires --bc-aux-dirs")
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.mode == "exit" and args.dry_run_target_kl:
        return train_exit_offline(args)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "aux":
        if any(args.out.glob("aux-*.pt")) and not args.resume:
            parser.error(f"{args.out} already holds aux checkpoints; choose a fresh --out")
        train_aux(args)
    elif args.mode == "bc":
        train_bc(args)
    elif args.mode == "value-ft":
        train_value_ft(args)
    elif args.mode == "delta-ft":
        train_delta_ft(args)
    elif args.mode == "exit" and (args.offline_dirs or args.offline_pairs):
        train_exit_offline(args)
    else:
        train_online(args)


if __name__ == "__main__":
    main()
