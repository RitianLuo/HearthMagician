"""Compile the reviewed action descriptions. No GPU, network, or simulation needed."""
import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path
from derived import reachable, extract

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[2] / 'data' / 'ladder-3722'


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def scalar(s):
    if ',' in s:
        return [scalar(v) for v in s.split(',')]
    if re.fullmatch('-?[0-9]+', s):
        return int(s)
    return {'true': True, 'false': False}.get(s, s)


def parse(file):
    cards = {}
    for line in (HERE / file).read_text(encoding='utf8').splitlines():
        if not line.strip():
            continue
        cid, rest = line.split(maxsplit=1)
        nodes = []
        for key in cid.split(','):
            if key in cards:
                raise ValueError('Duplicate ' + key)
            cards[key] = nodes
        for index, part in enumerate(rest.split('|'), 1):
            trigger, op, target, *params = part.split()
            node = dict(id=index, trigger=trigger, op=op, target=target)
            for field in params:
                key, raw = field.split('=', 1)
                if key in node or not raw:
                    raise ValueError(line)
                node[key] = [scalar(x) for x in raw.split(',')] if key == 'effects' else scalar(raw)
            if 'ref' in node and not 0 < node['ref'] < index:
                raise ValueError(line)
            if op == 'repeat' and any(not 0 < i < index for i in node.get('effects', [])):
                raise ValueError(line)
            nodes.append(node)
    return cards


# Same order as the engine's OldGodRules.Catalog (BE_013t3 is a legacy duplicate of BE_013t6).
OLD_GOD_ABILITIES = {
    'BE_009': ['BE_009t1', 'BE_009t2', 'BE_009t3', 'BE_009t4'],
    'BE_013': ['BE_013t1', 'BE_013t2', 'BE_013t6', 'BE_013t4'],
    'BE_017': ['BE_017t3', 'BE_017t5', 'BE_017t6', 'BE_017t4'],
    'BE_784': ['BE_784t1', 'BE_784t3', 'BE_784t2', 'BE_784t4'],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', default='top', help='Deck pool folder holding decks.json (must match extract.ps1 -Pool)')
    pool = HERE / parser.parse_args().pool / 'decks.json'
    decks = read(CACHE / 'lists.json')
    if [d['name'] for d in decks] != list(read(pool)):
        raise ValueError('Re-run extract.ps1 for the current decks')
    meta = read(CACHE / 'engine.json')
    catalog = {c['Id']: c for c in read(CACHE / 'catalog.json')}
    main_ids = {cid for d in decks for cid in d['cards']}
    # Sideboard cards (e.g. Commander Beatrix picks) need annotations too, but are not main-deck cards.
    side_ids = {cid for d in decks for side in d.get('sideboards', {}).values() for cid in side}
    rules, related = parse('effects.txt'), parse('related.txt')
    # effects.txt may annotate cards of other pools; those compile as non-main manual entries.
    if (main_ids | side_ids) - rules.keys() or (main_ids | side_ids).intersection(related):
        raise ValueError(((main_ids | side_ids) - rules.keys(), main_ids.intersection(related)))
    for deck in decks:
        if sum(deck['cards'].values()) != deck['size']:
            raise ValueError(deck['name'])
    pools = defaultdict(list)
    pool_rows = read(CACHE / 'pools.json')
    for row in pool_rows:
        pools[row['source']].append(row)
    links = {
        'BE_009': ['BE_009t1','BE_009t2','BE_009t3','BE_009t4'],
        'BE_013': ['BE_013t1','BE_013t2','BE_013t3','BE_013t4','BE_013t6'],
        'BE_017': ['BE_017t3','BE_017t4','BE_017t5','BE_017t6'],
        'BE_784': ['BE_784t1','BE_784t2','BE_784t3','BE_784t4'],
        'TLC_817': ['TLC_817t','TLC_817t2','TLC_817t3','TLC_817t4','TLC_817t5'],
    }
    # Old God main cards also carry their four abilities (from related.txt, in OldGodRules.Catalog order), each node
    # tagged ability=1..4, plus the rule that the Old God cannot attack until all four are used. The ability cards keep
    # their own rows; on the board the encoder adds the unused ones as components.
    for god, abilities in OLD_GOD_ABILITIES.items():
        if god not in rules:
            continue
        nodes = list(rules[god])
        for slot, ability in enumerate(abilities, 1):
            offset = len(nodes)
            for node in related[ability]:
                node = dict(node, id=node['id'] + offset, ability=slot)
                if isinstance(node.get('ref'), int):
                    node['ref'] += offset
                nodes.append(node)
        nodes.append(dict(id=len(nodes) + 1, trigger='passive', op='cant_attack', target='self',
                          until='all_four_abilities_used'))
        rules[god] = nodes
    entries = {}
    for cid, effects in {**rules, **related}.items():
        c = catalog[cid]
        # Zombeast is assembled at runtime from two beasts (GeneratedDefinitionRules); its base card is unimplemented.
        if not meta[cid]['implemented'] and cid != 'ICC_828t':
            raise ValueError(cid + ' not implemented')
        for node in effects:
            if node['trigger'] == 'cast' and c['Type'] != 'SPELL':
                raise ValueError(cid)
            if node['trigger'] == 'activate' and c['Type'] != 'LOCATION':
                raise ValueError(cid)
        tags = set(c['Keywords'])
        for tag in ('Old God','Colossal','Rewind','Shatter','Kindred','Herald',
                    'Fabled','Fabled+','Combo','Tradeable','Quest','Sidequest'):
            if re.search(r'<b>'+re.escape(tag)+r'\.?[+:]?</b>', c['Text'], re.I):
                tags.add(tag)
        # "Give it Prepare" and "Discover an Outcast card" refer to other entities.
        if cid in {'CATA_EVENT_401','JAIL_321','JAIL_457','JAIL_912'}:
            tags.add('Prepare')
        if cid == 'JAIL_892':
            tags.add('Outcast')
        if any(n.get('lifesteal') for n in effects):
            tags.add('Lifesteal')
        if 'Fabled+' in tags:
            tags.discard('Fabled')
        refs = set(links.get(cid, []))
        for n in effects:
            if n['target'] == 'cthun_ability':
                refs.add('BE_013')
            for key in ('token','into','reward'):
                if n.get(key) in related:
                    refs.add(n[key])
        members = {d['name']:d['cards'][cid] for d in decks if cid in d['cards']}
        sideboards = {d['name']:side[cid] for d in decks for side in d.get('sideboards', {}).values() if cid in side}
        entries[cid] = dict(name=c['Name'], main=cid in main_ids, decks=members,
                            printed={k:c[k] for k in ('Type','Class','Cost','Atk','Health','Durability','Race','Rarity','Text')},
                            keywords=sorted(tags), engine=meta[cid], effects=effects,
                            related=sorted(refs), pool_contexts=len(pools.get(cid, [])))
        if sideboards:
            entries[cid]['sideboards'] = sideboards
        entries[cid]['annotation'] = 'manual'
    ids, edges = reachable(entries, catalog, meta, pool_rows)
    overrides = parse('overrides.txt')
    if overrides.keys() - set(ids) or overrides.keys() & entries.keys():
        raise ValueError(('Check manual overrides against reachable cards', sorted(overrides.keys() - set(ids)),
                          sorted(overrides.keys() & entries.keys())))
    rows = []
    for cid in ids:
        c = catalog[cid]
        if cid not in entries:
            effects, quality = (overrides[cid], 'manual') if cid in overrides else extract(c, meta[cid])
            entries[cid] = dict(name=c['Name'], main=False, decks={}, annotation=quality,
                printed={k:c[k] for k in ('Type','Class','Cost','Atk','Health','Durability','Race','Rarity','Text')},
                keywords=c['Keywords'], engine=meta[cid], effects=effects, related=[],
                pool_contexts=len(pools.get(cid, [])))
        entry = entries[cid]
        entry['related'] = sorted(set(entry['related']) | edges[cid])
        members, effects, tags = entry['decks'], entry['effects'], entry['keywords']
        rows.append([cid,c['Name'],c['Type'],c['Cost'],sum(members.values()),', '.join(members),
                     ' '.join(sorted(tags)), ' '.join(c['Text'].split()), ' | '.join(
                         ' '.join([n['trigger'],n['op'],n['target']] +
                                  [f'{k}={v}' for k,v in n.items() if k not in ('id','trigger','op','target')])
                         for n in effects),entry['annotation']])
    pools = {k:v for k,v in pools.items() if k in entries}
    for key, value in [('effects',dict(schema=2,meta='black-empire',decks=decks,cards=entries)),
                       ('candidate_pools',pools)]:
        indent = 2 if key == 'effects' else None
        (HERE / (key+'.json')).write_text(json.dumps(value,ensure_ascii=False,indent=indent)+'\n', encoding='utf8')
    with (HERE / 'cards.csv').open('w', encoding='utf-8-sig',newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['卡牌ID','英文名','类型','费用','总张数','所在牌组','关键词','原始描述','有序效果','标注来源'])
        writer.writerows(rows)
    print(len(decks),len(main_ids),len(related),sum(map(len,rules.values())),len(pools),
          len({t for group in pools.values() for pool in group for t in pool['targets']}))


if __name__ == '__main__':
    main()
