"""V2 static card features. The checkpoint owns the encoded tables, not the JSON files."""
import math
import torch
from torch import nn

HAND = "__PUBLIC_OPP_HAND__"
NUMBERS = ("value", "n", "atk", "hp", "cost", "min_cost", "max_cost", "ref", "branch",
           "duration", "turns", "upgraded_value", "upgraded_atk", "upgraded_hp", "budget", "max")


def compile_features(vocab, catalog, entries):
    missing = set(entries) - vocab.keys()
    if missing:
        raise ValueError(f"Missing annotated cards: {sorted(missing)}")
    words = {}

    def code(key):
        return words.setdefault(key, len(words) + 1)

    static = [[] for _ in range(len(vocab) + 1)]
    for card in catalog:
        cid = card["Id"]
        if cid not in vocab:
            continue
        values = [code(f"{k}={card.get(k)}") for k in
                  ("Type", "Class", "Race", "Cost", "Atk", "Health", "Durability", "Rarity")]
        values.extend(code("keyword=" + k) for k in entries.get(cid, {}).get("keywords", card.get("Keywords", ())))
        static[vocab[cid]] = values

    ids, nodes, nums = [], [], []
    for cid, entry in sorted(entries.items()):
        ids.append(vocab[cid])
        card_nodes, card_nums = [], []
        for node in entry["effects"]:
            fields = []
            for key, val in sorted(node.items()):
                if key == "id":
                    continue
                # Preserve list positions, e.g. rune selection -> granted keyword.
                if isinstance(val, list):
                    fields.extend(code(f"{key}.{i}={v}") for i, v in enumerate(val))
                else:
                    fields.append(code(f"{key}={val}"))
            card_nodes.append(fields)
            card_nums.append([math.copysign(math.log1p(abs(node[k])), node[k])
                              if type(node.get(k)) in (int, float) else 0. for k in NUMBERS])
        nodes.append(card_nodes)
        nums.append(card_nums)
    count, length = len(nodes), max(map(len, nodes))
    width = max(len(f) for row in nodes for f in row)
    size = max(map(len, static))
    shape = (len(words) + 1, count, length, width, size)
    fields = torch.zeros(count, length, width, dtype=torch.long)
    numeric = torch.zeros(count, length, len(NUMBERS))
    for i, row in enumerate(nodes):
        for j, values in enumerate(row):
            fields[i, j, :len(values)] = torch.tensor(values)
            numeric[i, j] = torch.tensor(nums[i][j])
    printed = torch.tensor([row + [0]*(size-len(row)) for row in static])
    return shape, dict(fields=fields, numeric=numeric, printed=printed, ids=torch.tensor(ids)), words


def printed_numbers(printed, words):
    """Decode the four printed stat fields from the checkpoint's own feature dictionary."""
    values = torch.zeros(len(words)+1,4)
    for j, field in enumerate(("Cost", "Atk", "Health", "Durability")):
        for word, index in words.items():
            if word.startswith(field+"="):
                values[index,j] = float(word.split("=")[1])/10.
    return values.to(printed.device)[printed].sum(1)


class EffectEncoder(nn.Module):
    def __init__(self, vocab_size, shape, out_dim, continuous=False):
        super().__init__()
        words, count, length, width, size = shape
        self.register_buffer("fields", torch.zeros(count, length, width, dtype=torch.long))
        self.register_buffer("numeric", torch.zeros(count, length, len(NUMBERS)))
        self.register_buffer("printed", torch.zeros(vocab_size, size, dtype=torch.long))
        self.register_buffer("ids", torch.zeros(count, dtype=torch.long))
        self.word = nn.Embedding(words, 128, padding_idx=0)
        self.number = nn.Linear(len(NUMBERS), 128)
        self.position = nn.Parameter(torch.randn(length, 128)*0.02)
        self.blocks = nn.ModuleList(nn.TransformerEncoderLayer(
            128, 4, 512, dropout=0., activation="gelu", batch_first=True, norm_first=True)
            for _ in range(2))
        self.norm = nn.LayerNorm(128)
        self.proj = nn.Linear(128, out_dim, bias=False)
        self.static_proj = nn.Linear(128, out_dim, bias=False)

        if continuous:
            self.enable_stats()

    def enable_stats(self):
        self.register_buffer("stats", self.printed.new_zeros((len(self.printed),4),dtype=torch.float32))
        self.stat_proj = nn.Linear(4,self.static_proj.out_features,bias=False).to(self.printed.device)
        nn.init.zeros_(self.stat_proj.weight)

    def encode_printed(self, ids=None):
        base = self.static_proj(self.pool(self.printed if ids is None else self.printed[ids]))
        if hasattr(self,"stat_proj"):
            base = base + self.stat_proj(self.stats if ids is None else self.stats[ids])
        return base

    def pool(self, indices):
        return self.word(indices).sum(-2) / indices.ne(0).sum(-1, keepdim=True).clamp_min(1).sqrt()

    def encode_nodes(self, fields, numeric, valid):
        x = self.pool(fields) + self.number(numeric) + self.position
        for block in self.blocks:
            x = block(x, src_key_padding_mask=~valid)
        pooled = (self.norm(x)*valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return self.proj(pooled)

    def forward(self):
        # Run only the annotated cards through attention. Unannotated cards keep printed stats and ID.
        effects = self.encode_nodes(self.fields, self.numeric, self.fields[..., 0].ne(0))
        base = self.encode_printed()
        return base.index_add(0, self.ids, effects.to(base.dtype))
