"""Denoising pretraining of the structured card encoder. No policy or game data."""
import argparse
from dataclasses import replace
from effect_encoder import printed_numbers
import hashlib
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from effect_encoder import NUMBERS
from train_autostone import load_checkpoint, save_checkpoint


def make_targets(enc, words, holdout=True):
    # Hold out entire identical effect sequences, including reprints.
    validation = []
    groups = {}
    for row in enc.fields.cpu().tolist():
        signature = json.dumps(row).encode()
        digest = hashlib.sha256(signature).hexdigest()
        groups.setdefault(digest, holdout and int(digest[:8], 16) % 10 == 0)
        validation.append(groups[digest])
    val = torch.tensor(validation, device=enc.ids.device)
    train = ~val
    present = torch.zeros(len(val), len(words)+1, device=val.device)
    present.scatter_(1, enc.fields.flatten(1), 1.)
    # Exclude card-specific literals. Only frequent training labels contribute.
    by_id = {v:k for k,v in words.items()}
    counts = present[train].sum(0).tolist()
    cols = [i for i,n in enumerate(counts) if i and n >= 5 and
            by_id[i].split("=")[0].split(".")[0] in
            {"trigger","op","target","tag","filter","random","spellpower","lifesteal","duration","if"}]
    labels = present[:,cols]
    keys = ("value","n","atk","hp","cost")
    # Reconstruct the first explicitly specified amount of each kind. Unknown is not zero.
    amounts, masks = [], []
    for key in keys:
        defined = torch.tensor([by_id.get(i,"").startswith(key+"=") and
                                by_id[i].split("=")[1].lstrip("-").isdigit()
                                for i in range(len(words)+1)], device=val.device)
        found = defined[enc.fields].any(-1)
        masks.append(found.any(1))
        index = found.long().argmax(1, keepdim=True)
        amounts.append(enc.numeric[:,:,NUMBERS.index(key)].gather(1,index).squeeze(1))
    return train, val, labels, torch.stack(amounts,1), torch.stack(masks,1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", type=Path, default=Path("checkpoints/pilot-v2-ladder-init.pt"))
    parser.add_argument("--out", type=Path, default=Path("checkpoints/pilot-v2-ladder-effects.pt"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--extra-epochs", type=int, default=0,
                        help="Continue after cosine decay at the minimum learning rate")
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--continuous-stats",action="store_true")
    parser.add_argument("--no-holdout",action="store_true",
                        help="Train on every annotated card and keep the last epoch (metrics are on the training set)")
    args = parser.parse_args()
    if args.out.exists() or args.epochs < 1 or args.extra_epochs < 0 or args.patience < 1:
        parser.error("Choose a fresh --out path and a positive --epochs")
    torch.manual_seed(args.seed)
    model,vocab = load_checkpoint(args.init, args.device)
    source = torch.load(args.init, map_location="cpu", weights_only=True)
    enc = model.effects
    if args.continuous_stats and not model.config.continuous_stats:
        model.config = replace(model.config, continuous_stats=True)
        enc.enable_stats()
        enc.stats.copy_(printed_numbers(enc.printed, source["feature_vocab"]))
    train,val,labels,amounts,defined = make_targets(enc,source["feature_vocab"],not args.no_holdout)
    check = val if val.any() else train
    n = labels.size(1)
    head = nn.Sequential(nn.LayerNorm(model.config.emb_dim),
                         nn.Linear(model.config.emb_dim, n+amounts.size(1))).to(args.device)
    # Do not use ID embeddings or the game network as shortcuts.
    model.requires_grad_(False)
    enc.requires_grad_(True)
    params = [*enc.parameters(), *head.parameters()]
    opt = torch.optim.AdamW(params, lr=0.001, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=0.00005)
    weights = ((train.sum()-labels[train].sum(0))/labels[train].sum(0)).sqrt().clamp(1,12)

    def batch(idx, noise):
        fields, numeric = enc.fields[idx], enc.numeric[idx]
        valid = fields[...,0].ne(0)
        if noise:
            fields = fields.masked_fill(torch.rand_like(fields,dtype=torch.float)<0.12, 0)
            numeric = F.dropout(numeric,0.12,training=True)
        features = enc.encode_nodes(fields,numeric,valid)
        features = features + enc.encode_printed(enc.ids[idx])
        pred = head(features)
        logits, values = pred[:,:n], pred[:,n:]
        loss = F.binary_cross_entropy_with_logits(logits,labels[idx],pos_weight=weights)
        errors = (values - amounts[idx]).abs()
        mask = defined[idx]
        mae = (errors*mask).sum()/mask.sum().clamp_min(1)
        loss = loss + 0.2*mae
        positive = logits.gt(0)
        f1 = 2*(positive*labels[idx]).sum()/(positive.sum()+labels[idx].sum()).clamp_min(1)
        return loss, f1, mae

    rows = train.nonzero().flatten()
    print(f"train={len(rows)} valid={int(val.sum())} labels={n}",flush=True)
    best = float("inf")
    total = args.epochs + args.extra_epochs
    history = []
    for epoch in range(total+1):
        if epoch:
            enc.train()
            for idx in rows[torch.randperm(len(rows),device=rows.device)].split(128):
                opt.zero_grad(set_to_none=True)
                loss = batch(idx,True)[0]
                loss.backward()
                nn.utils.clip_grad_norm_(params,1.)
                opt.step()
            if epoch <= args.epochs:
                schedule.step()
        enc.eval()
        with torch.no_grad():
            loss,f1,mae = map(float,batch(check,False))
            train_loss = float(batch(train,False)[0])
        history.append(dict(epoch=epoch,train_loss=train_loss,loss=loss,micro_f1=f1,log_mae=mae))
        if epoch%10==0 or epoch in (args.epochs,total):
            print(f"epoch={epoch} train={train_loss:.4f} valid_loss={loss:.4f} micro_f1={f1:.4f} log_mae={mae:.4f}",flush=True)
        if loss < best or args.no_holdout:
            best = loss
            metrics = dict(epoch=epoch,loss=loss,micro_f1=f1,log_mae=mae,train=len(rows),
                           valid=int(val.sum()),seed=args.seed,labels=n)
            state = {k:v.detach().cpu().clone() for k,v in enc.state_dict().items()}
            readout = {k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
        if epoch == args.epochs and args.extra_epochs:
            print("Before extension:", metrics, flush=True)
        if epoch > args.epochs and best < float("inf") and epoch - metrics["epoch"] >= args.patience:
            print("Early stop:", epoch, flush=True)
            break
    if not best < float("inf"):
        raise RuntimeError("No finite validation loss")
    enc.load_state_dict(state)
    save_checkpoint(args.out,model,vocab,feature_vocab=source["feature_vocab"],
                    seed=source.get("seed"),effect_pretraining=metrics,
                    effect_readout=readout,effect_history=history)
    print(args.out,metrics)


if __name__ == "__main__":
    main()
