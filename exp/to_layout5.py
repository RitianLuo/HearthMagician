"""Convert layout 4 checkpoints to feature layout 5 (AutoStoneWorker.AutoFeatureLayout). The input has the same width, so the
weights stay as they are; only what the C# side encodes changes: a card that will Herald carries its Soldier, and an action
names what a Soldier of Cho'gall will destroy because of the slot. Such a checkpoint plays by placement rule 3
(train_autostone.checkpoint_rules). Resume states (iter-NNNN.state.pt) hold no layout and need no conversion.

    python exp/to_layout5.py IN.pt OUT.pt [IN2.pt OUT2.pt ...]
"""
import argparse
from pathlib import Path

import torch


def convert(stored):
    layout = stored["config"].get("feature_layout", 1)
    if layout != 4:
        raise ValueError(f"The checkpoint has feature layout {layout}, expected 4")
    return {**stored, "config": {**stored["config"], "feature_layout": 5}}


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
