"""Conservative offline reachability and structured extraction from FasterStone."""
import re
from collections import defaultdict
from pathlib import Path

SETS = Path(__file__).resolve().parents[3] / "fasterstone/engine/SabberStoneCore/src/CardSets/Client/Sets"


def reachable(roots, catalog, meta, pools):
    edges = defaultdict(set)
    by_dbf = {v["dbf"]: k for k, v in meta.items()}
    standalone = {k for k,c in catalog.items() if c["Type"]!="ENCHANTMENT"
                  and k!="EDR_102t" and not k.startswith("EDR_100t")}
    for cid in standalone:
        # Include token families, buffs, powers and choose-one branches. Core reprints
        # often generate tokens with the original set's ID.
        base = re.sub(r"^core_|_2026$", "", cid, flags=re.I)
        for key in {cid, base}:
            for stem in re.findall(r"^(.+?_\d+)(?=[a-z])", key):
                for parent in (stem, "CORE_"+stem, "Core_"+stem, "CORE_"+stem+"_2026"):
                    if parent in catalog:
                        edges[parent].add(cid)
        edges[cid].update(meta.get(cid, {}).get("entourage", []))
    if not SETS.exists():
        raise FileNotFoundError(SETS)
    for file in sorted(SETS.rglob("*.cs")):
        source = file.read_text(encoding="utf-8-sig")
        dbf = re.findall(r"const int DbfId\s*=\s*(\d+)", source)
        if len(dbf) == 1 and int(dbf[0]) in by_dbf:
            cid = by_dbf[int(dbf[0])]
            edges[cid].update(re.findall(r'"([\w]+_\w+)"', source))
    for cid, entry in roots.items():
        edges[cid].update(entry["related"])
        for node in entry["effects"]:
            for field in ("token", "into", "reward"):
                if isinstance(node.get(field), str):
                    edges[cid].add(node[field])
    edges = {k: (v & standalone) - {k} for k, v in edges.items()}
    targets = defaultdict(set)
    for row in pools:
        targets[row["source"]].update(standalone.intersection(row["targets"]))
    seen, todo = set(), set(roots) | {"GAME_005"}
    while todo:
        cid = todo.pop()
        if cid not in catalog:
            raise KeyError(cid)
        seen.add(cid)
        todo.update((edges[cid] | targets[cid]) - seen)
    return sorted(seen), edges


TRIGGERS = {
    "when drawn":"when_drawn", "when summoned":"on_summon","battlecry":"battlecry", "deathrattle":"deathrattle", "outcast":"outcast",
    "combo":"combo", "kindred":"kindred", "spellburst":"spellburst", "finale":"finale",
    "secret":"secret", "prepare":"prepare", "inspire":"inspire", "overkill":"overkill",
    "start of game":"start_game", "honorable kill":"honorable_kill", "quest":"quest",
    "corrupt":"corrupt", "cast when drawn":"when_drawn", "casts when drawn":"when_drawn",
    "after you":"after_you", "whenever you":"whenever_you", "when you":"when_you",
    "at the end of your turn":"end_turn", "at the start of your turn":"start_turn",
    "at the end of each turn":"end_each_turn", "at the start of each turn":"start_each_turn",
    "after this":"after_self", "whenever this":"whenever_self", "when this":"when_self",
}
# A comma ends a header only after a moment ("At the end of your turn, ..."); elsewhere it separates keywords.
HEADER = re.compile(r"\b("+"|".join(TRIGGERS)+r")\b(?::\s*|\s+|$|(?:(?<=turn)|(?<=when drawn)|(?<=when summoned)),\s*)")
VERBS = {
    r"deal(?:s)?(?= [^.;]{0,52}?\bdamage\b)":"damage", r"draw(?:s)?":"draw",
    r"restore(?:s)?":"heal", r"gain(?:s)? (?=\d+ armor)":"armor",
    r"summon(?:s)? (?:a |two |three |[0-9]+ )?cop(?:y|ies)":"summon_copy",
    r"summon(?:s)?":"summon", r"discover":"discover", r"destroy(?:s)?":"destroy",
    r"discard(?:s)?":"discard", r"shuffle(?:s)?":"shuffle", r"transform(?:s)?":"transform",
    r"freeze":"freeze", r"silence":"silence", r"equip":"equip", r"resurrect":"resurrect",
    r"return(?:s)?":"return", r"add(?:s)?":"generate", r"copy":"copy",
    r"(?:reduce|increase) (?:the |its |their )?cost":"cost_delta",
    r"costs?(?= \(?\d+\)? (?:less|more))":"cost_delta", r"costs?(?= \(\d+\))":"set_cost",
    r"refresh(?= [^.;]*\bmana\b)":"refresh_mana", r"refresh":"refresh", r"gain (?=(?:an? |\d+ )?(?:empty |temporary )?mana)":"gain_crystal",
    r"get(?= (?:a |an |two |three |four |five |random |your |the |[0-9]+ (?:random |[a-z])))":"generate",
    r"give|gives|gain|gains|get|gets|have|has":"buff", r"repeat|do it again":"repeat",
    r"cast(?:s)?":"cast_spell", r"attack(?:s)?":"force_attack", r"swap":"swap",
    r"steal|take control":"steal", r"double":"double", r"set":"set", r"split":"split",
    r"choose one":"choose", r"assemble":"assemble", r"herald":"herald", r"rewind":"rewind",
    r"adapt":"adapt", r"dredge":"dredge", r"excavate":"excavate", r"recruit":"recruit",
    r"overload":"overload", r"spend":"spend", r"upgrade":"upgrade", r"replace":"replace",
    r"resummon":"resurrect", r"recast":"cast_spell", r"fill":"fill", r"put":"put",
    r"devour":"devour", r"release":"release", r"change the cost":"set_cost",
    r"look at":"look", r"lose(?:s)?":"lose", r"choose":"choose", r"become":"transform",
    r"triggers?":"trigger", r"reduce":"reduce", r"trade":"trade", r"remove":"remove",
}
OPS = re.compile(r"\b(?:"+"|".join(f"(?P<v{i}>{v})" for i,v in enumerate(VERBS))+r")\b")
LABELS = list(VERBS.values())
TAGS = ("taunt","rush","charge","divine shield","poisonous","windfury","lifesteal","reborn",
        "stealth","elusive","immune","spell damage","dormant","tradeable","deathrattle","battlecry")
FILTERS = ("beast","dragon","mech","demon","murloc","naga","pirate","undead","elemental","quilboar",
           "totem","draenei","holy","shadow","nature","frost","fire","fel","arcane","weapon","minion",
           "spell","location","secret","corpse","hero power","starship","dark gift","time warp")
TARGETS = [
    ("all other minions","all_other_minions"),("all enemy minions","all_enemy_minions"),
    ("all friendly minions","all_friendly_minions"),("all minions","all_minions"),
    ("all enemies","all_enemies"),("all characters","all_characters"),("all other characters","all_other_characters"),
    ("your other minions","other_friendly_minions"),("your minions","friendly_minions"),
    ("enemy hero","enemy_hero"),("your hero","own_hero"),("enemy character","enemy_character"),
    ("friendly character","friendly_character"),("enemy minion","enemy_minion"),
    ("friendly minion","friendly_minion"),("opponent's hand","enemy_hand"),("your hand","hand"),
    ("opponent's deck","enemy_deck"),("your deck","own_deck"),("your opponent","opponent"),
    ("a minion","minion"),("a character","character"),("this minion","self"),("it ","previous")]
NUM = {"a":1,"an":1,"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,"ten":10}


def clean(text):
    # @ also stands for a dynamic amount. Split only duplicated display states.
    text = re.split(r"@(?=\[x\]|<b>|[A-Z])",text)[0]
    text = re.sub(r"<i>.*?</i>", "", text, flags=re.S)
    text = re.sub(r"<[^>]+>|\[x\]|~GAMEPLAY.*|[#$&]", "", text.lower().split("~")[0])
    return " ".join(text.replace("_"," ").replace("’","'").split())


def node_for(match, phrase, trigger, requirements):
    op = LABELS[int(match.lastgroup[1:])]
    tail = phrase[len(match.group()):].strip()
    node = dict(trigger=trigger, op=op, target="script")
    if op in {"draw","generate","discover","armor","gain_crystal","refresh_mana","equip","overload","spend"}:
        node["target"] = "opponent" if tail.startswith("your opponent") else "controller"
    elif op in {"summon","summon_copy","resurrect"}:
        node["target"] = "enemy_board" if "opponent" in tail else "friendly_board"
    elif op in {"cost_delta","set_cost"} and match.group().startswith("cost") and trigger=="passive":
        node["target"] = "self"
    else:
        node["target"] = next((v for k,v in TARGETS if k in tail), "script")
        if node["target"] == "script" and "REQ_MINION_TARGET" in requirements:
            node["target"] = ("enemy_" if "REQ_ENEMY_TARGET" in requirements else
                              "friendly_" if "REQ_FRIENDLY_TARGET" in requirements else "")+"minion"
        if node["target"] == "script" and op in {"damage","heal"} and "REQ_TARGET_TO_PLAY" in requirements:
            node["target"] = "character"
    prefix = match.string[:match.start()].strip().split(",")[-1].strip()
    if op in {"buff","cost_delta","set_cost"}:
        if match.group().startswith(("gain","get")) and op=="buff":
            node["target"]="own_hero" if prefix.endswith("your hero") else "self"
        elif match.group().startswith(("has","have","cost")) and prefix:
            subject = next((v for k,v in [
                ("adjacent minions","adjacent_minions"), ("your hero","own_hero"),
                ("your opponent's","opponent_cards"), ("your next","next_card"),
                ("the next","next_card"), ("enemy minions","enemy_minions"),
                ("all spells","all_spells"), ("your minions","friendly_minions"),
                ("your cards","friendly_cards"), ("it","previous"), ("they","previous")]
                if prefix.startswith(k)),None)
            if subject:
                node["target"]=subject
        if "adjacent cards" in tail:
            node["target"]="adjacent_cards"
        if "your characters" in tail:
            node["target"]="friendly_characters"
        if "for each " in tail:
            node["per"]=tail.split("for each ")[1].strip().replace(" ","_")
    if op in {"choose","rewind","herald","discard","assemble","upgrade","repeat"}:
        node["target"]="self" if op in ("upgrade","repeat") else "controller"
    if op=="damage" and "random enemy" in tail and "minion" not in tail:
        node["target"]="enemy_character"
    if "random" in phrase:
        node["random"] = True
    if "split" in phrase and op=="damage":
        node["random_split"] = True
    if "this turn" in phrase:
        node["duration"] = "this_turn"
    if op in {"draw","generate","discover","summon","summon_copy","discard","shuffle","resurrect"}:
        first = tail.split(" ")[0]
        if first in NUM or first.isdigit():
            node["n"] = NUM.get(first) or int(first)
        if op=="summon_copy" and match.group().split()[1] in NUM:
            node["n"] = NUM[match.group().split()[1]]
    if op in {"damage","armor","heal","gain_crystal","refresh_mana","cost_delta","set_cost","overload","spend"}:
        val = re.search(r"\d+", tail)
        if val:
            node["value"] = int(val[0]) * (-1 if op=="cost_delta" and ("less" in tail or "reduce" in phrase) else 1)
    stats = re.search(r"([+-]?\d+)/([+-]?\d+)", tail)
    if stats and op in {"buff","summon","generate","transform","set","summon_copy","equip"}:
        node.update(atk=int(stats[1]), hp=int(stats[2]))
    elif op=="buff":
        for kind, key in (("attack","atk"),("health","hp")):
            val = re.search(r"([+-]?\d+) "+kind, tail)
            if val:
                node[key] = int(val[1])
    if op=="buff" and "{0}" in tail:
        if "attack" in tail:
            node["atk"]="script"
        if "health" in tail:
            node["hp"]="script"
    cost = re.search(r"\(?(\d+)\)?-cost", tail)
    if cost:
        node["cost"] = int(cost[1])
    for key, names in (("filter",FILTERS),("tag",TAGS)):
        values = [k.replace(" ","_") for k in names if re.search(r"\b"+k+r"s?\b", tail)]
        if values:
            node[key] = values[0] if len(values)==1 else values
    return node


def extract(card, engine):
    text = clean(card["Text"]).replace("+a5 attack","+5 attack")
    text = text.replace("summoned when drawn","when drawn: summon this minion")
    default = {"SPELL":"cast","LOCATION":"activate","HERO_POWER":"ability"}.get(card["Type"], "passive")
    nodes = []
    # Split trigger scopes before extracting the ordered actions of each branch.
    headers = list(HEADER.finditer(text))
    start, trigger, branch = 0, default, 0
    for h in headers+[None]:
        block = text[start:h.start() if h else None]
        if "choose one" in block:
            branch = 1
        for sentence in re.split(r"[.;!]+ *",block):
            if branch and sentence.startswith("or "):
                branch += 1
            condition = re.match(r"(if |while |unless |for each |for every )([^,]+),", sentence)
            if condition:
                sentence = sentence[condition.end():].strip()
            matches = []
            for m in OPS.finditer(sentence):
                prefix = sentence[:m.start()]
                if m[0] in ("attack","attacks") and not (
                    sentence[m.end():].startswith((" a ", " an ", " it", " the ", " this ", " all ", " each ", " twice"))
                    or prefix.endswith(("to ", "must "))):
                    continue
                if m[0]=="trigger" and prefix.endswith("ability to "):
                    continue
                if m.start() and re.search(r"(?:your|its|their|with|has|have|a|an|to your|extra|[+-]?\d+) $", prefix):
                    if m[0] in ("attack","copy","shuffle","cast","trigger","draw","trade","overload","assemble"):
                        continue
                if m[0] in ("attack","attacks","cast","casts","draw","draws","summon","play") and (
                    (not prefix and trigger in ("after_you","whenever_you","when_you","after_self","whenever_self","when_self"))
                    or prefix.endswith(("you ","opponent ","this ","you've ","you've already "))):
                    continue
                if m[0]=="split" and matches and "damage" in prefix:
                    continue
                matches.append(m)
            for i,m in enumerate(matches):
                phrase = sentence[m.start():matches[i+1].start() if i+1<len(matches) else None]
                node = node_for(m,phrase,trigger,engine["requirements"])
                if node["op"]=="choose" and "cthun ability" in phrase.replace("'",""):
                    node.update(op="choose_trigger",target="cthun_ability")
                if branch:
                    node["branch"] = branch
                if condition:
                    node["if"] = condition[1].strip().replace(" ","_")
                    node["condition_terms"] = re.findall(r"[a-z]+|\d+", condition[2])
                if node["op"]=="damage" and "$" in card["Text"]:
                    node["spellpower"] = True
                if node["op"]=="damage" and "lifesteal" in text:
                    node["lifesteal"] = True
                if node["target"]=="previous" and nodes:
                    node["ref"] = len(nodes)
                nodes.append(node)
        if h:
            start, trigger = h.end(), TRIGGERS[h[1]]
    if not nodes:
        for tag in TAGS:
            if re.search(r"\b"+tag+r"\b", text) and tag not in ("battlecry","deathrattle"):
                nodes.append(dict(trigger="passive",op="keyword",target="self",tag=tag.replace(" ","_")))
        if not text and not engine["tasks"]:
            nodes.append(dict(trigger="passive",op="vanilla",target="self"))
    partial = False
    if nodes and nodes[0]["op"]=="keyword":
        val = re.search(r"spell damage \+(\d+)", text)
        if val:
            nodes[0]["value"]=int(val[1])
    if not nodes or (all(n["op"]=="keyword" for n in nodes) and
                     any(t in text for t in ("battlecry:", "deathrattle:", "whenever ", "after ", "when "))):
        # Preserve the simulator's action and restrictions if the wording is nonstandard.
        partial = True
        for key,value in (engine["tasks"] or {"static":"unknown"}).items():
            nodes.append(dict(trigger={"DeathrattleTask":"deathrattle","Aura":"aura",
                                       "Trigger":"event","ComboTask":"combo"}.get(key,trigger),
                              op="script",target="script",task=value,
                              requirements=sorted(engine["requirements"])))
    for i,node in enumerate(nodes,1):
        node["id"] = i
    return nodes, "partial" if partial else "auto"
