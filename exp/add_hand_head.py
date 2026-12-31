"""Attach an untrained auxiliary head without changing existing weights.

Two kinds of V2 input checkpoint:
- no hand prediction (e.g. the pool48-l2 lineage): the MLP head and candidate rules are attached through
  load_checkpoint(attach_hand_head=True), with hand_face off so the trunk's input and outputs stay the same;
- a linear hand head (pilot-v2-hand-init): the linear query is replaced by the MLP head.
"""
import argparse
from dataclasses import replace
from pathlib import Path
import torch
from hand_candidates import compile_candidates
from train_autostone import (CARRIED_METADATA, DEFAULT_HAND_CATALOG, DEFAULT_HAND_FOLDER, AutoStoneNet,
                             load_checkpoint, save_checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--init", type=Path, default=Path("checkpoints/pilot-v2-hand-init.pt"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/pilot-v2-hand-mlp.pt"))
    parser.add_argument("--catalog", type=Path, default=DEFAULT_HAND_CATALOG)
    parser.add_argument("--folder", type=Path, default=DEFAULT_HAND_FOLDER)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a new output path")
    model, vocab = load_checkpoint(args.init, "cpu")
    if not model.config.v2_shape or model.config.hand_groups:
        parser.error("Expected a V2 checkpoint without an MLP hand head")
    source = torch.load(args.init, map_location="cpu", weights_only=True)
    extra = {k: source[k] for k in CARRIED_METADATA if k in source}
    if not model.config.hand_prediction:
        model, vocab = load_checkpoint(args.init, "cpu", attach_hand_head=True, hand_catalog=args.catalog,
                                       hand_folder=args.folder, hand_seed=args.seed)
    else:
        buffers = compile_candidates(vocab, args.catalog, args.folder)
        cfg = replace(model.config, hand_prediction=True, hand_groups=len(buffers["masks"]))
        torch.manual_seed(args.seed)
        upgraded = AutoStoneNet(len(vocab)+1, cfg)
        state = upgraded.state_dict()
        for key, value in model.state_dict().items():
            if not key.startswith("hand_query."):
                state[key] = value
        for key, value in buffers.items():
            state["hand_candidates."+key] = value
        upgraded.load_state_dict(state)
        model = upgraded
    extra["hand_seed"] = args.seed
    save_checkpoint(args.out, model, vocab, **extra)
    print(args.out)


if __name__ == "__main__":
    main()
