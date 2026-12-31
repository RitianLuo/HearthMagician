"""Convert layout 3 checkpoints to feature layout 4 (AutoStoneWorker.AutoFeatureLayout): eight more token attributes.

The new input columns start at zero, so on the same tokens the converted model answers exactly as before and learns
them from there. Works on checkpoints and EMAs (state_dict) and on resume states (iter-NNNN.state.pt: model weights
and Adam moments), told apart by their keys.

    python exp/to_layout4.py IN.pt OUT.pt [IN2.pt OUT2.pt ...]
"""
import argparse
from pathlib import Path

import torch

OLD, NEW, KEY = 48, 56, "zone_attr_proj.weight"


def widen(tensor):
    return torch.cat([tensor, tensor.new_zeros(len(tensor), NEW - OLD)], dim=1)


def convert_weights(state):
    if state[KEY].shape[1] != OLD:
        raise ValueError(f"{KEY} reads {state[KEY].shape[1]} attributes, expected {OLD}")
    return {**state, KEY: widen(state[KEY])}


def convert_optimizer(saved, shape):
    """Adam moments have no names: the projection is the only parameter of its shape."""
    found = [i for i, entry in saved["state"].items() if entry["exp_avg"].shape == shape]
    if len(found) != 1:
        raise ValueError(f"{len(found)} parameters of shape {tuple(shape)} in the optimizer state")
    entry = saved["state"][found[0]]
    wide = {key: widen(value) if torch.is_tensor(value) and value.ndim == 2 else value for key, value in entry.items()}
    return {**saved, "state": {**saved["state"], found[0]: wide}}


def convert(stored):
    """A checkpoint {config, state_dict, ...} or a resume state {model, optimizer, ...}."""
    if "state_dict" in stored:
        layout = stored["config"].get("feature_layout", 1)
        if layout != 3:
            raise ValueError(f"The checkpoint has feature layout {layout}, expected 3")
        return {**stored, "config": {**stored["config"], "feature_layout": 4, "tok_attr_dim": NEW},
                "state_dict": convert_weights(stored["state_dict"])}
    if "optimizer" in stored:
        out = {**stored}
        if "model" in stored:
            out["model"] = convert_weights(stored["model"])
        weight = next(e["exp_avg"] for e in stored["optimizer"]["state"].values()
                      if e["exp_avg"].ndim == 2 and e["exp_avg"].shape[1] == OLD)
        return {**out, "optimizer": convert_optimizer(stored["optimizer"], weight.shape)}
    raise ValueError(f"Neither a checkpoint nor a resume state: {sorted(stored)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", type=Path, nargs="+", metavar="IN OUT")
    files = parser.parse_args().files
    if len(files) % 2:
        parser.error("Give an output path for each input")
    for source, target in zip(files[::2], files[1::2]):
        if target.exists():
            parser.error(f"{target} exists")
        stored = torch.load(source, map_location="cpu", weights_only=False)
        partial = target.with_name(target.name + ".tmp")
        torch.save(convert(stored), partial)
        partial.replace(target)
        print(f"{source} -> {target}")


if __name__ == "__main__":
    main()
