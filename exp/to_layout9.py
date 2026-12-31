"""Convert layout 8 checkpoints to feature layout 9 (AutoStoneWorker.AutoFeatureLayout): the input also says which card's effect hangs on
a card or points at it (AutoStoneBindings.cs). The layer that reads it (bound_proj) starts at zero, so the model plays as before until it
learns. A resume state (iter-NNNN.state.pt) needs no conversion: the new weight starts without Adam moments.

    python exp/to_layout9.py IN.pt OUT.pt [IN2.pt OUT2.pt ...]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_autostone import AutoStoneNet, model_config


def convert(stored):
    layout = stored["config"].get("feature_layout", 1)
    if layout != 8:
        raise ValueError(f"The checkpoint has feature layout {layout}, expected 8")
    config = {**stored["config"], "feature_layout": 9}
    model = AutoStoneNet(len(stored["vocab"]) + 1, model_config(config))
    new = {name: value for name, value in model.state_dict().items() if name not in stored["state_dict"]}
    if set(new) != {"bound_proj.weight"} or new["bound_proj.weight"].any():
        raise ValueError(f"Unexpected new weights: {sorted(new)}")
    return {**stored, "config": config, "state_dict": {**stored["state_dict"], **new}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+", metavar="IN OUT")
    files = parser.parse_args().files
    if len(files) % 2:
        parser.error("Give an output path for each input")
    for source, target in zip(files[::2], files[1::2]):
        if target.exists():
            raise FileExistsError(target)
        torch.save(convert(torch.load(source, map_location="cpu", weights_only=False)), target)
        print(target)


if __name__ == "__main__":
    main()
