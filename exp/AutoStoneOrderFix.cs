using System.Diagnostics;
using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

// Known order mistakes corrected by rule, to measure what they cost in evaluation:
// an attack at the enemy hero although a card that would strengthen the attacker is playable.
//   order_fix=bot,dh,buff (or all): a policy without search plays the card first. opp_order_fix for the other side.
// dh asks for no weapon and no effect of the attack itself; dhx is the rest (hitting face before the hero power is always counted).
// order_fix=dh corrects both.
//   autostone-order-check: every such moment of the policy's own games is played on from both moves with the same shuffles.
internal static partial class TurnValueExperiment
{
    private static readonly string[] OrderRules = ["bot", "dh", "dhx", "buff"];
    private static readonly HashSet<string> OrderAreaBuffs = ["RLK_707", "RLK_048", "TIME_026", "CATA_479t2", "EX1_160b"];
    private static readonly HashSet<string> OrderAttackTriggers = ["BE_771", "TIME_020t1", "JAIL_730"];

    private static string ReadOrderFix(Dictionary<string, string> options, string key)
    {
        string value = options.GetValueOrDefault(key, "");
        if (value == "all") return string.Join(',', OrderRules);
        if (value != "" && value.Split(',').Except(OrderRules).Any()) throw new ArgumentException($"Expected {key}=all or some of bot,dh,dhx,buff.");
        return value == "dh" ? "dh,dhx" : value;
    }

    /// <summary>The move to make instead of the chosen one, or -1. cardLogits: the slots of a card taken together.</summary>
    private static int OrderFixMove(string rules, AutoRootEncoding root, float[] cardLogits, int chosen, out string rule)
    {
        rule = null;
        var actions = root.Actions;
        var tokens = root.State.Tokens;
        var attack = actions[chosen];
        if (rules == "" || attack.ActionType is not (1 or 2) || !attack.TargetIsEnemyHero) return -1;
        var enemy = tokens.First(t => t.Zone == 2).Attrs;
        if (enemy[17] != 0 || enemy[5] != 0) return -1;  // Secret, Immune
        float[] Attacker(AutoAction a) => tokens[a.SourceTokenIdx - 1].Attrs;
        if (actions.Any(a => a.ActionType == attack.ActionType && a.TargetIsEnemyHero && Attacker(a)[47] != 0)) return -1;  // lethal
        string dh = null;
        if (attack.ActionType == 2)
        {
            var own = tokens.First(t => t.Zone == 1).Attrs;
            bool plain = own[7] == 0 && own[8] == 0 && !tokens.Any(t => t.Zone is 1 or 6
                && (OrderAttackTriggers.Contains(t.CardId) || t.CompIds?.Any(OrderAttackTriggers.Contains) == true));
            dh = plain ? "dh" : "dhx";
        }
        else if (Attacker(attack)[10] != 0) return -1;  // Windfury
        int best = -1;
        for (int i = 0; i < actions.Length; i++)
        {
            string id = actions[i].SourceCardId;
            string found = dh != null ? actions[i].ActionType == 3 && id == "HERO_10bp" ? dh : null
                : actions[i].ActionType is not (0 or 3 or 8) ? null
                : id == "JAIL_457" ? "bot" : OrderAreaBuffs.Contains(id) ? "buff" : null;
            if (found == null || !rules.Split(',').Contains(found) || best >= 0 && cardLogits[i] <= cardLogits[best]) continue;
            (best, rule) = (i, found);
        }
        return best;
    }

    private sealed partial class AutoStoneSeatPolicy
    {
        /// <summary>For the newest decision of a policy without search: the corrected move, or -1.</summary>
        public int OrderFixFor(string rules, int chosen, out string rule) =>
            OrderFixMove(rules, LastRoot, CollapseSlots(LastRoot.Actions, LastLogits), chosen, out rule);
    }

    /// <summary>
    /// Both seats play the highest-probability move without search. Evaluate only the first opportunity per turn and rule.
    /// With replicates=0, skip playouts and record whether an attack on the enemy hero preceded the card play.
    /// Options include model, out, first, seeds, workers, decks, infer_decks, placement_rule, replicates and order_fix.
    /// </summary>
    public static int AutoStoneOrderCheck(string[] args)
    {
        var options = V7Options(args);
        int replicates = V7Int(options, "replicates", 64);
        if (replicates < 0) throw new ArgumentException("Expected replicates >= 0.");
        if (!options.ContainsKey("order_fix")) options["order_fix"] = "all";
        string rules = ReadOrderFix(options, "order_fix");
        var play = AutoSearch(new Dictionary<string, string> { ["rollout_k"] = "1", ["mull_mode"] = "policy",
            ["placement_rule"] = options.GetValueOrDefault("placement_rule", "5"), ["quest_keep"] = options.GetValueOrDefault("quest_keep", "v2") });
        var run = new AutoRun(options, seeds: 1);
        using var model = new AutoStoneGpuClient(V7Required(options, "model"));
        var policies = new CfPolicies(model, model, play, play, 0, 0, 1, Self: true);
        using var output = V7Output(V7Required(options, "out"));
        object gate = new();
        var seen0 = new System.Collections.Concurrent.ConcurrentDictionary<(int, int, string), byte>();
        int games = 0, errors = 0, moments = 0, playouts = 0, lost = 0;
        run.Play(1, (_, seed, seat, _, primary, opponent) =>
        {
            if (seat == 2) return;  // both players are checked in one game
            try
            {
                var trace = new AutoMatchTrace(seed, primary, opponent, run.Brain, captureOpening: false, privileged: false)
                    { UsesHandTokens = model.UsesHandTokens };
                ImportedDeck[] decks = [null, primary, opponent];
                var seats = new AutoStoneSeatPolicy[3];
                for (int s = 1; s <= 2; s++) seats[s] = new(model, seed, s, decks[s], 0, 0, play, trace, 0, 1);
                var game = CreateGame(primary, opponent, 1, seed, run.Meta);
                var seen = new HashSet<(int, string)>();
                var turns = new Dictionary<(int, string), (bool AttackFirst, bool Free, double Value)>();
                for (int step = 0; game.State != State.COMPLETE; step++)
                {
                    var legal = Legal(game, step);
                    trace.BeforeDecision(game);
                    int actor = legal[0].Controller.PlayerId;
                    bool mulligan = game.Step == Step.BEGIN_MULLIGAN;
                    var task = seats[actor].Choose(game, legal, false);
                    if (!mulligan && replicates == 0) Count(game, task, legal, seats[actor].LastValue, turns, seed, actor, decks);
                    else if (!mulligan && seats[actor].LastDecision is { Kind: "policy", Tasks: { Length: > 1 } tasks })
                    {
                        int chosen = Array.IndexOf(tasks, task);
                        int fix = seats[actor].OrderFixFor(rules, chosen, out string rule);
                        if (fix >= 0 && seen.Add((game.Turn, rule)))
                            Compare(game, trace, step, tasks, chosen, fix, rule, seats[actor], seed, actor, decks);
                    }
                    trace.BeforeEndTurn(game, legal, task);
                    trace.BeforeTask(game, legal, task, false);
                    Apply(game, task);
                    trace.AfterTask(game);
                }
                Interlocked.Increment(ref games);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Interlocked.Increment(ref errors);
                Console.Error.WriteLine($"seed {seed}: {error}");
            }
        });
        Console.WriteLine(JsonSerializer.Serialize(new { games, errors, moments, playouts, lost }));
        return games > 0 ? 0 : 1;

        // turns: the first half of the pair seen this turn. Free: the hero (dh) or a minion could already hit the enemy hero before the card.
        void Count(Game game, PlayerTask task, List<PlayerTask> legal, double value, Dictionary<(int, string), (bool AttackFirst, bool Free, double Value)> turns,
            int seed, int actor, ImportedDeck[] decks)
        {
            bool Face(PlayerTask t, PlayerTaskType type) => t.PlayerTaskType == type && t.Target is Hero;
            string card = task.PlayerTaskType is PlayerTaskType.MINION_ATTACK or PlayerTaskType.HERO_ATTACK or PlayerTaskType.END_TURN or PlayerTaskType.CHOOSE
                ? "" : DescribeAutoRerankAction(task).Src;
            foreach (var rule in new[] { "dh", "bot", "buff" })
            {
                var type = rule == "dh" ? PlayerTaskType.HERO_ATTACK : PlayerTaskType.MINION_ATTACK;
                bool attack = Face(task, type);
                bool play = rule == "dh" ? task.PlayerTaskType == PlayerTaskType.HERO_POWER && card == "HERO_10bp"
                    : rule == "bot" ? card == "JAIL_457" : OrderAreaBuffs.Contains(card);
                if (!attack && !play) continue;
                var key = (game.Turn, rule);
                if (!turns.TryGetValue(key, out var first)) { turns[key] = (attack, attack || legal.Any(t => Face(t, type)), value); continue; }
                if (first.AttackFirst == attack || !seen0.TryAdd((seed, key.Turn, rule), 0)) continue;
                Interlocked.Increment(ref moments);
                string line = JsonSerializer.Serialize(new { Seed = seed, Seat = actor, game.Turn, Rule = rule, first.AttackFirst, first.Free, Value = Math.Round(first.Value, 4), Primary = decks[actor].Label });
                lock (gate) output.WriteLine(line);
            }
        }

        void Compare(Game game, AutoMatchTrace trace, int step, PlayerTask[] tasks, int chosen, int fix, string rule, AutoStoneSeatPolicy seat,
            int seed, int actor, ImportedDeck[] decks)
        {
            Interlocked.Increment(ref moments);
            var snapshot = game.CloneExact(history: true);
            var history = trace.ForkReplay();
            var card = CollapseSlots(seat.LastRoot.Actions, seat.LastLogits);
            string source = DescribeAutoRerankAction(tasks[fix]).Src;
            // A: the policy's attack, B: the card first. Afterwards the policy plays both sides. Later: A still played the card this turn.
            var (a, b, later) = (new double[replicates], new double[replicates], new bool[replicates]);
            for (int r = 0; r < replicates; r++)
                try
                {
                    int branch = Salt(seed, actor, step, 100 + r);
                    a[r] = Playout(snapshot, history, step, chosen, BotAction.From(tasks[chosen]), branch, actor, decks, source, out later[r]);
                    b[r] = Playout(snapshot, history, step, fix, BotAction.From(tasks[fix]), branch, actor, decks, null, out _);
                    Interlocked.Add(ref playouts, 2);
                }
                catch (Exception error) when (error is not OutOfMemoryException)
                {
                    a[r] = b[r] = -1;
                    if (Interlocked.Increment(ref lost) <= 5) Console.Error.WriteLine($"seed {seed} step {step}: {error}");
                }
            string line = JsonSerializer.Serialize(new { Seed = seed, Seat = actor, game.Turn, Step = step, Rule = rule, Card = source,
                Primary = decks[actor].Label, Opponent = decks[3 - actor].Label, Value = Math.Round(seat.LastValue, 5),
                ProbA = Math.Round(Math.Exp(AutoLogProb(card, chosen, 1)), 5), ProbB = Math.Round(Math.Exp(AutoLogProb(card, fix, 1)), 5),
                A = a, B = b, Later = later.Count(x => x) });
            lock (gate) output.WriteLine(line);
        }

        double Playout(Game start, AutoMatchTrace history, int step, int idx, BotAction move, int branch, int actor, ImportedDeck[] decks,
            string watch, out bool later)
        {
            var (game, trace) = (start.CloneExact(history: true), history.ForkReplay());
            game.Reseed(branch);
            game.Player1.DeckZone.Shuffle();
            game.Player2.DeckZone.Shuffle();
            var self = policies.Create(branch, actor, decks[actor], trace, learner: true);
            int turn = game.Turn;
            bool found = false;
            PlayCfGame(game, trace, branch, actor, decks[actor], decks[3 - actor], run.Meta, run.Brain, policies, step,
                (g, l, _) =>
                {
                    var task = self.Choose(g, l, false);
                    if (watch != null && g.Turn == turn && task.PlayerTaskType is not (PlayerTaskType.MINION_ATTACK or PlayerTaskType.HERO_ATTACK)
                        && DescribeAutoRerankAction(task).Src == watch) found = true;
                    return task;
                }, otherRecordPolicy: false,
                force: (g, l, at) =>
                {
                    if (at != step) return null;
                    var task = CfRerankLegal(g, trace, l, play.PlacementRule)[idx];
                    return BotAction.From(task).Equals(move) ? task : throw new InvalidOperationException($"Move {idx} is {BotAction.From(task)}, not {move}.");
                });
            later = found;
            int winner = Winner(game);
            return winner == 0 ? 0.5 : winner == actor ? 1 : 0;
        }
    }
}
