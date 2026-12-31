"""Compare two HearthstoneJSON builds or apply a reviewed local delta."""
import argparse
import json
import re
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
FACTS = ROOT / "fasterstone/facts/violet-hold-2026-09.json"
XML = ROOT / "fasterstone/engine/SabberStoneCore/resources/Data/OfflinePoolCatalog.xml"
TAGS = {"cost":48, "attack":47, "health":45, "durability":187}


def snapshot(spec):
    if spec.isdecimal() or spec == "latest":
        with urlopen(f"https://api.hearthstonejson.com/v1/{spec}/enUS/cards.json", timeout=60) as response:
            cards = json.load(response)
    else:
        cards = json.loads(Path(spec).read_text(encoding="utf-8-sig"))
    if not cards:
        raise ValueError("Empty card snapshot")
    return {c["id"]:c for c in cards}


def compare(old, new):
    result = {}
    for cid in sorted(old.keys() | new.keys()):
        a,b = old.get(cid),new.get(cid)
        if not a or not b:
            result[cid] = {"presence":[bool(a),bool(b)]}
            continue
        changes = {}
        for key in sorted(a.keys() | b.keys()):
            x,y = a.get(key),b.get(key)
            if key == "mechanics":
                x,y = sorted(x or []),sorted(y or [])
            if x != y:
                changes[key] = [x,y]
        if changes:
            result[cid] = changes
    return result


def update_xml(block, field, tag, old, new):
    attr = re.search(fr' {field}="(\d+)"', block)
    value = re.search(fr'<Tag id="{tag}" value="(-?\d+)"', block)
    if not attr and not value:
        raise ValueError("missing pool stat")
    for match in (attr,value):
        if match and int(match[1]) not in (old,new):
            raise ValueError("pool stat conflict")
    if not value and old != new:
        raise ValueError("missing pool tag")
    for match in sorted((m for m in (attr,value) if m),key=lambda m:-m.start()):
        block = block[:match.start(1)]+str(new)+block[match.end(1):]
    return block


def plan(changes, facts, xml):
    lines = facts.splitlines(keepends=True)
    indices = {m[1]:i for i,line in enumerate(lines) if (m:=re.match(r'\{"id":"([^"]+)"',line))}
    report = {}
    for cid,diff in changes.items():
        row = report[cid] = dict(changes=diff,status="review")
        if cid not in indices or not diff or diff.keys()-TAGS.keys():
            continue
        i = indices[cid]
        line = lines[i]
        match = re.search(fr'<Card [^>]*cardId="{re.escape(cid)}"[^>]*>.*?</Card>',xml,re.S)
        block = match[0] if match else ""
        try:
            for field,(old,new) in diff.items():
                if not all(type(v) is int and 0 <= v <= 10000 for v in (old,new)):
                    raise ValueError("unsupported numeric delta")
                tag = TAGS[field]
                value = re.search(fr'\[{tag},(-?\d+)\]',line)
                if not value or int(value[1]) not in (old,new):
                    raise ValueError("local stat missing or different")
                line = line[:value.start(1)]+str(new)+line[value.end(1):]
                if match:
                    block = update_xml(block,field,tag,old,new)
        except ValueError as exc:
            row["reason"] = str(exc)
            continue
        changed = line != lines[i] or (match and block != match[0])
        row["status"] = "numeric" if changed else "current"
        lines[i] = line
        if match:
            xml = xml[:match.start()]+block+xml[match.end():]
    return report,"".join(lines),xml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--patch", type=Path)
    source.add_argument("--base", help="previous build number or local enUS/cards.json")
    p.add_argument("--target",default="latest")
    p.add_argument("--apply",action="store_true")
    p.add_argument("--report",type=Path,default=ROOT/"data/patch-report.json")
    args = p.parse_args()
    if args.patch:
        patch = json.loads(args.patch.read_text(encoding="utf-8-sig"))
    else:
        patch = dict(base=args.base,build=args.target,changes=compare(snapshot(args.base),snapshot(args.target)))
    facts,xml = [path.read_bytes().decode() for path in (FACTS,XML)]
    report,f2,x2 = plan(patch.pop("changes"),facts,xml)
    json.loads(f2)
    from xml.etree import ElementTree
    ElementTree.fromstring(x2)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(dict(**patch,apply=args.apply,cards=report),indent=2),encoding="utf8")
    from collections import Counter
    print(args.report,Counter(row["status"] for row in report.values()))
    if args.apply:
        for path,before,after in ((FACTS,facts,f2),(XML,xml,x2)):
            if before != after:
                temp = path.with_suffix(path.suffix+".sync-tmp")
                temp.write_bytes(after.encode())
                temp.replace(path)


if __name__=="__main__":
    main()
