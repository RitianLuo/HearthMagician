"""Give a checkpoint's mulligan head the enemy's archetype as input (config mull_decks, exp/make_archetypes.py). The table starts at zero, so the
model plays as before until it learns. A resume state needs no conversion: the new weight starts without Adam moments.

    python exp/to_mull_decks.py IN.pt OUT.pt [IN2.pt OUT2.pt ...]"""
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_archetypes import ROWS
from train_autostone import AutoStoneNet, model_config


def convert(stored, rows=ROWS):
    if stored["config"].get("mull_decks") or not stored["config"].get("mull_head"):
        raise ValueError("Expected a checkpoint with the mulligan head and without mull_decks")
    config = {**stored["config"], "mull_decks": rows}
    model = AutoStoneNet(len(stored["vocab"]) + 1, model_config(config))
    new = {name: value for name, value in model.state_dict().items() if name not in stored["state_dict"]}
    if set(new) != {"mull_deck.weight"} or new["mull_deck.weight"].any():
        raise ValueError(f"Unexpected new weights: {sorted(new)}")
    return {**stored, "config": config, "state_dict": {**stored["state_dict"], **new}}


if __name__ == "__main__":
    files = [Path(a) for a in sys.argv[1:]]
    if not files or len(files) % 2:
        sys.exit(__doc__)
    for source, target in zip(files[::2], files[1::2]):
        if target.exists():
            raise FileExistsError(target)
        torch.save(convert(torch.load(source, map_location="cpu", weights_only=False)), target)
        print(target)
