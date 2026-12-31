"""Convert layout 7 checkpoints to feature layout 8 (AutoStoneWorker.AutoFeatureLayout): adds the slot head and the table of real
board places. Both start at zero, so the model plays a card as often as before wherever its input is the same, and puts it
where the hand rule does more often than elsewhere (--rule-bonus, 0 = every slot equally often). Different input: a Warlock's Heralds and minions beside a
Soldier of Cho'gall no longer name the meal. Play and train with placement rule 5 or 6. A resume state (iter-NNNN.state.pt) needs
no conversion: the new weights start without Adam moments.

    python exp/to_layout8.py IN.pt OUT.pt [IN2.pt OUT2.pt ...]
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_autostone import AutoStoneNet, model_config


def convert(stored, seed=8, rule_bonus=2.0):
    layout = stored["config"].get("feature_layout", 1)
    if layout != 7:
        raise ValueError(f"The checkpoint has feature layout {layout}, expected 7")
    config = {**stored["config"], "feature_layout": 8, "slot_rule_bonus": rule_bonus}
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)  # the same head in every converted file
        model = AutoStoneNet(len(stored["vocab"]) + 1, model_config(config))
    new = {name: value for name, value in model.state_dict().items() if name not in stored["state_dict"]}
    if {name.split(".")[0] for name in new} != {"slot_head", "place_emb"}:
        raise ValueError(f"Unexpected new weights: {sorted(new)}")
    return {**stored, "config": config, "state_dict": {**stored["state_dict"], **new}}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+", metavar="IN OUT")
    parser.add_argument("--rule-bonus", type=float, default=2.0)
    args = parser.parse_args()
    files = args.files
    if len(files) % 2:
        parser.error("Give an output path for each input")
    for source, target in zip(files[::2], files[1::2]):
        if target.exists():
            raise FileExistsError(target)
        torch.save(convert(torch.load(source, map_location="cpu", weights_only=False), rule_bonus=args.rule_bonus), target)
        print(target)


if __name__ == "__main__":
    main()
