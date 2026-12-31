"""Serve a policy of KeineAhnungLi/HearthstoneAI-Research to autostone-duel opp_external=PORT.

Requires a separate checkout of HearthstoneAI-Research and its own compatible weights.

python exp/external_policy_server.py --repo ../HearthstoneAI-Research --weights weights/external-model.pt --port 9300

One JSON state per line in, one action index per line out. The state is projected by that project's own ai_contract and
deck_policy code. The model is small, so each connection thread runs it on one CPU thread. --stats shows how much of the
input its vocabulary knows, which is the check that the translation is faithful.
"""
import argparse
import json
import socketserver
import sys
import threading
from collections import Counter
from pathlib import Path

POWER = {"CS1h_001": "HERO_09bp", "CS2_017": "HERO_06bp", "CS2_034": "HERO_08bp", "CS2_049": "HERO_02bp",
         "CS2_056": "HERO_07bp", "CS2_083b": "HERO_03bp", "CS2_101": "HERO_04bp", "CS2_102": "HERO_01bp",
         "DS1h_292": "HERO_05bp"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--stats", type=Path)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(args.repo / "03_models/ppo-1216/common"))
    import torch
    import ai_contract
    import deck_policy

    torch.set_num_threads(1)
    runner = deck_policy.PolicyRunner(args.weights)
    seen, unknown, kinds, lock = Counter(), Counter(), Counter(), threading.Lock()

    def choose(raw):
        # As arena.project / league.play: known deck list, neutral hero power ids, no opponent effects or dark gifts.
        obs = ai_contract.EngineSession(None).observe(snapshot={**raw, "revision": 0, "ruleset": None})
        if obs["turn_layer"]["context_limitations"]:
            raise ValueError(obs["turn_layer"]["context_limitations"])
        inp = obs["input"]
        inp["context"]["knownDeck"] = [dict(id=k, count=n) for k, n in sorted(Counter(raw["deck"]).items())]
        for item in inp["context"]["entities"]:
            if item["zone"] in ("power", "secondaryPower") and item.get("id") in POWER:
                item["id"] = POWER[item["id"]]
            if item.get("assembleRecipe") and not item.get("assembled"):
                item["assembleRecipe"] = [0, 0, 0]
            if item["owner"] != "self":
                item.pop("effects", None)
        if len(inp["legal_actions"]) == 1:
            return 0
        if args.stats:
            with lock:
                kinds[inp["context"]["phase"]] += 1
                for cats, _ in deck_policy.tokens(inp)[0]:
                    for cat in cats:
                        seen[cat.split(":")[0]] += 1
                        if cat not in runner.vocab:
                            unknown[cat] += 1
        return runner.choose(inp)["action_index"]

    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            for line in self.rfile:
                try:
                    answer = str(choose(json.loads(line)))
                except Exception as error:  # the duel counts the game as an error and reports this text
                    answer = f"error {type(error).__name__}: {error}".replace("\n", " ")
                self.wfile.write((answer + "\n").encode())
            if args.stats:
                with lock:
                    args.stats.write_text(json.dumps(dict(decisions=kinds, tokens=seen, unknown=unknown.most_common(60)),
                                                     ensure_ascii=False, indent=1), encoding="utf-8")

    class Server(socketserver.ThreadingTCPServer):
        daemon_threads = True
        allow_reuse_address = False

    with Server(("127.0.0.1", args.port), Handler) as server:
        print(f"external policy {args.weights.name} on {args.port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
