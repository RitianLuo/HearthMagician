"""exp/decks/archetypes.json: what the mulligan head may be told about the enemy's deck (config mull_decks; AutoStoneMullDeck.cs).

    python exp/make_archetypes.py [--decks decks.json ...] [--meta data/meta/top5k.csv]

archetypes: name -> id (row of the head's table; never changes, new names go to the end), class, share of the newest ladder snapshot.
other: per class the share of ladder decks we have no row for; they count as "unknown" (id 0). In self-play the head gets the true archetype;
in evaluation and real games the average over the archetypes of the enemy's class, weighted by share. Run it again after a new snapshot: only the
shares change."""
import argparse, collections, csv, json, re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROWS = 128
CLASSES = {"DK": "DEATHKNIGHT", "DH": "DEMONHUNTER", "Druid": "DRUID", "Hunter": "HUNTER", "Mage": "MAGE", "Paladin": "PALADIN", "Priest": "PRIEST",
           "Rogue": "ROGUE", "Shaman": "SHAMAN", "Warlock": "WARLOCK", "lock": "WARLOCK", "Warrior": "WARRIOR"}


def archetype(label):
    return re.sub(r" #\d+$", "", label)


def card_class(name):
    return next((c for word, c in CLASSES.items() if name.endswith(word)), None)


def build(old, labels, shares):
    table = dict(old.get("archetypes", {}))
    for name in dict.fromkeys(map(archetype, labels)):
        if name not in table:
            if card_class(name) is None:
                raise ValueError(f"No class in the name {name!r}")
            table[name] = dict(id=1 + max((a["id"] for a in table.values()), default=0), card_class=card_class(name))
    if max(a["id"] for a in table.values()) >= ROWS:
        raise ValueError(f"The head's table has {ROWS} rows")
    other = collections.Counter()
    for name, share in shares.items():
        if name not in table and card_class(name):
            other[card_class(name)] += share
    return dict(archetypes={name: dict(id=a["id"], card_class=a["card_class"], share=shares.get(name, 0.)) for name, a in table.items()},
                other={name: round(share, 3) for name, share in sorted(other.items())})


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--decks", type=Path, nargs="+", default=[HERE / "decks/ladder-3722/mix-20261228b/decks.json"])
    p.add_argument("--meta", type=Path, default=HERE.parent / "data/meta/top5k.csv")
    p.add_argument("--out", type=Path, default=HERE / "decks/archetypes.json")
    a = p.parse_args()
    rows = [r for r in csv.DictReader(open(a.meta, encoding="utf-8-sig")) if r["period"] == "past_3_days"]
    last = max(r["snapshot_utc"] for r in rows)
    shares = {r["archetype"]: float(r["popularity"]) for r in rows if r["snapshot_utc"] == last}
    labels = [label for path in a.decks for label in json.loads(path.read_text(encoding="utf-8-sig"))]
    new = dict(snapshot=last, **build(json.loads(a.out.read_text(encoding="utf-8")) if a.out.exists() else {}, labels, shares))
    a.out.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(last, len(new["archetypes"]), "archetypes; no class in the name:", [n for n in shares if not card_class(n)])
    by = collections.defaultdict(list)
    for name, x in new["archetypes"].items():
        if x["share"]: by[x["card_class"]].append(f"{name} {x['share']}")
    for c in sorted({*by, *new["other"]}): print(f"{c}: {', '.join(by[c])} | unknown {new['other'].get(c, 0)}")


if __name__ == "__main__":
    main()
