"""Convert layout 6 checkpoints to feature layout 7 (AutoStoneWorker.AutoFeatureLayout). The input has the same width, so the
weights stay as they are; only what the C# side encodes changes: while the hero power JAIL_800hp2 doubles the Battlecry of the
next minion, the own Battlecry minions in hand carry its id as an enchantment component; a hand card that is locked (prepared this
turn, Low Security Wing, Arrival of the Titans or Old Gods, ...) does not count as affordable, and cards
paid with Corpses, Health or Armor are measured by those. Placement rule 4 as with layout 6.
Resume states (iter-NNNN.state.pt) hold no layout and need no conversion.

    python exp/to_layout7.py IN.pt OUT.pt [IN2.pt OUT2.pt ...]
"""
import argparse
from pathlib import Path

import torch


def convert(stored):
    layout = stored["config"].get("feature_layout", 1)
    if layout != 6:
        raise ValueError(f"The checkpoint has feature layout {layout}, expected 6")
    return {**stored, "config": {**stored["config"], "feature_layout": 7}}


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
