"""Migrate static tables only. Keep the checkpoint's learned feature IDs intact.

--new-words appends feature words the checkpoint has not seen (after review of the printed list). Each new row starts
as the mean of the learned rows with the same field (the text before '='), or zero when the field is new.
"""
import argparse
import json
from pathlib import Path
import torch
from effect_encoder import compile_features, printed_numbers
from hand_candidates import compile_candidates
from train_autostone import add_card_options, load_checkpoint, model_config


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--new-words",action="store_true",help="Append unseen feature words instead of refusing")
    p.add_argument("--patch-report",type=Path,help="Optional patch report JSON to attach")
    args = p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output path")
    ck = torch.load(args.init,map_location="cpu",weights_only=True)
    state, vocab, words = ck["state_dict"],ck["vocab"],ck["feature_vocab"]
    folder = Path("exp/decks/ladder-3722")
    path = Path("data/ladder-3722/catalog.json")
    cards = json.loads(path.read_text(encoding="utf-8-sig"))
    entries = json.loads((folder/"effects.json").read_text(encoding="utf8"))["cards"]
    shape, buffers, codes = compile_features(vocab,cards,entries)
    if new := sorted(codes.keys() - words.keys()):
        if not args.new_words:
            raise ValueError(f"New feature IDs require review (pass --new-words): {new}")
        table = state["effects.word.weight"]
        words = dict(words)
        rows = []
        for name in new:
            field = name.split("=",1)[0]
            same = [i for w,i in words.items() if w.split("=",1)[0]==field and i<len(table)]
            rows.append(table[same].mean(0) if same else table.new_zeros(table.shape[1]))
            words[name] = len(words)+1
        state["effects.word.weight"] = torch.cat([table,torch.stack(rows)])
        ck["feature_vocab"] = words
        print(f"added {len(new)} feature words: {new}")
    position = state["effects.position"]
    if shape[2] > len(position):
        # Longer cards (more effect nodes) than before: new node positions start at the mean of the learned ones.
        extra = position.mean(0,keepdim=True).expand(shape[2]-len(position),-1)
        state["effects.position"] = torch.cat([position,extra])
        print(f"effect positions {len(position)} -> {shape[2]}")
    remap = torch.zeros(len(codes)+1,dtype=torch.long)
    for name,index in codes.items():
        remap[index] = words[name]
    for key,value in buffers.items():
        if key in ("fields","printed"):
            value = remap[value]
        state["effects."+key] = value
    ck["config"]["v2_shape"] = (len(words)+1,*shape[1:])
    if ck["config"].get("card_options"):
        # Options without rows of their own (add_card_options) are not in effects.json: derive them again.
        added,config = add_card_options(state,vocab,model_config({"arch_version":1,**ck["config"]}))
        state.update({"effects."+key: added["effects."+key] for key in ("fields","numeric","ids")})
        ck["config"]["v2_shape"] = config.v2_shape
    if ck["config"].get("continuous_stats"):
        state["effects.stats"] = printed_numbers(state["effects.printed"],words)
    if ck["config"].get("hand_groups"):
        groups = compile_candidates(vocab,path,folder)
        ck["config"]["hand_groups"] = len(groups["masks"])
        for key,value in groups.items():
            state["hand_candidates."+key] = value
    if args.patch_report:
        ck["patch_report"] = json.loads(args.patch_report.read_text(encoding="utf8"))
    tmp = args.out.with_suffix(".pt.tmp")
    torch.save(ck,tmp)
    model,_ = load_checkpoint(tmp,"cpu")
    model.eval()
    with torch.no_grad():
        if not torch.isfinite(model.card_table()).all():
            raise ValueError("Non-finite embeddings")
    tmp.replace(args.out)
    print(args.out)


if __name__=="__main__":
    main()
