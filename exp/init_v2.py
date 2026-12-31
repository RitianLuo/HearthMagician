"""Initialize a fresh structured HearthMagician model, without loading a teacher."""
import argparse
import json
from pathlib import Path

import torch
from build_v82_embeddings import global_prompts
from effect_encoder import HAND, compile_features
from train_autostone import AutoConfig, AutoStoneNet, save_checkpoint

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--effects", type=Path, default=ROOT / "exp/decks/ladder-3722/effects.json")
    parser.add_argument("--catalog", type=Path, default=ROOT / "data/ladder-3722/catalog.json")
    parser.add_argument("--text", type=Path, help="Optional offline 256-dimensional card embeddings")
    parser.add_argument("--out", type=Path, default=ROOT / "checkpoints/pilot-v2-init.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--feature-layout", type=int, choices=(2, 3, 4), default=2,
                        help="C# input layout (AutoStoneWorker.AutoFeatureLayout); 3 drops the duplicate location token, "
                             "4 adds keywords, fatigue, rituals and Sigils.")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Checkpoint exists. Choose a new --out path.")
    torch.manual_seed(args.seed)
    catalog = json.loads(args.catalog.read_text(encoding="utf-8-sig"))
    entries = json.loads(args.effects.read_text(encoding="utf-8-sig"))["cards"]
    tags = global_prompts(ROOT / "fasterstone/engine/SabberStoneCore/src/Enums/Native.cs",
                          ROOT / "fasterstone/plugin/FairBotState.cs")
    ids = {card["Id"] for card in catalog} | set(entries) | set(tags) | {HAND, "UNKNOWN_SECRET", "GAME_005"}
    vocab = {cid: i for i, cid in enumerate(sorted(ids), 1)}
    shape, tables, words = compile_features(vocab, catalog, entries)
    cfg = AutoConfig(v2_shape=shape, v2_text=bool(args.text), d_model=384, n_heads=8, ffn_dim=1536,
                     state_layers=8, history_mode="none", history_layers=0, policy_hidden=384,
                     value_hidden=256, use_omniscient_critic=False, mask_eot_dead_features=True,
                     eot_mask_version=3, feature_layout=args.feature_layout,
                     tok_attr_dim=56 if args.feature_layout >= 4 else 48)
    text = None
    if args.text:
        vectors = json.loads(args.text.read_text(encoding="utf-8-sig"))["embeddings"]
        text = torch.zeros(len(vocab)+1, cfg.sem_dim)
        for cid in vocab.keys() & vectors.keys():
            text[vocab[cid]] = torch.tensor(vectors[cid])
    model = AutoStoneNet(len(vocab)+1, cfg, text)
    for key, tensor in tables.items():
        getattr(model.effects, key).copy_(tensor)
    save_checkpoint(args.out, model, vocab, feature_vocab=words, seed=args.seed)
    print(f"{args.out}: {sum(p.numel() for p in model.parameters()):,} parameters, "
          f"{len(vocab)} IDs, {len(entries)} annotated cards, text={cfg.v2_text}")


if __name__ == "__main__":
    main()
