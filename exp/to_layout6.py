"""Convert layout 5 checkpoints to feature layout 6 (AutoStoneWorker.AutoFeatureLayout). The input has the same width, so the
weights stay as they are; only what the C# side encodes changes: the token of each hero power carries the number in its text
(plays toward the doubled Battlecry of JAIL_800hp2, damage of JAIL_EVENT_101hp). Placement rule 3 as
with layout 5. Resume states (iter-NNNN.state.pt) hold no layout and need no conversion.

    python exp/to_layout6.py IN.pt OUT.pt [IN2.pt OUT2.pt ...]
"""
import argparse
from pathlib import Path

import torch


def convert(stored):
    layout = stored["config"].get("feature_layout", 1)
    if layout != 5:
        raise ValueError(f"The checkpoint has feature layout {layout}, expected 5")
    return {**stored, "config": {**stored["config"], "feature_layout": 6}}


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
