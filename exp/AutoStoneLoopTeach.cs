using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

// Raza DH's loop: Collapsing Star, Enduring Roach and Eredar Deceptor on the board, then trade a Tradeable card (draw, a Demon,
// the hero power is refreshed), use the hero power (2 Mana back), run the Demons into minions for room, again. The policy owns the pieces but does not loop.
//   autostone-loop-teach: replays recorded games; on every turn that can pay for the pieces a fixed script and the policy play the rest of
//   the turn from the same shuffles. The script's turns are written as examples (states, moves, chosen move) for exp/loop_teach.py.
// Nobody sees the order of the deck: it is shuffled for every try, and script and policy only use what the player sees.
internal static partial class TurnValueExperiment
{
    private static readonly HashSet<string> LoopRush = ["TTN_843t1", "BE_873t", "TLC_630t1", "TLC_903t"], LoopDraws = ["JAIL_206", "END_004", "EDR_840", "CATA_526", "CORE_YOP_001"];

    /// <summary>Mana for the pieces that are not there yet; 99 and more: one is missing.</summary>
    private static int LoopCost(Controller p)
    {
        int Of(string id, bool have) => have ? 0 : p.HandZone.Where(c => c.Card.Id == id).Select(c => c.Cost).DefaultIfEmpty(99).Min();
        return Of("JAIL_EVENT_101", p.Hero.HeroPower.Card.Id == "JAIL_EVENT_101hp") + Of("END_008", p.BoardZone.Any(m => m.Card.Id == "END_008")) + Of("CORE_TTN_843", p.BoardZone.Any(m => m.Card.Id == "CORE_TTN_843"));
    }

    /// <summary>The script: the best move by fixed ranks, below 0 never. Variants: 1 upgrades the power early, 2 runs Demons into minions at once,
    /// 4 (modifiers: 8 no spells at the portal's Demon, 16 布洛克斯加的奋战 as before, 32 no axe and hero attacks as before): portals are free fuel. Their Demon has 1 Health, its death draws a card (with Deceptor a Demon and a new hero power) and brings the next portal:
    /// opened as soon as something can kill it, killed with Demons, the axe (which draws a portal), 2-damage spells or 布洛克斯加的奋战.</summary>
    private static bool LoopPortalKill(Controller p, int variant) => (variant & 32) == 0 && p.Hero.CanAttack && p.Hero.AttackDamage > 0 && !p.Opponent.BoardZone.Any(m => m.HasTaunt)
        || p.BoardZone.Any(x => LoopRush.Contains(x.Card.Id) && x.CanAttack) && !p.Opponent.BoardZone.Any(m => m.HasTaunt)
        || (variant & 8) == 0 && p.HandZone.Any(c => c.Card.Id is "BE_877" or "TLC_630t" && c.Cost <= p.RemainingMana);

    /// <summary>See above.</summary>
    private static double LoopScore(Controller p, PlayerTask t, int variant)
    {
        var B = p.BoardZone; bool star = p.Hero.HeroPower.Card.Id == "JAIL_EVENT_101hp", roach = B.Any(m => m.Card.Id == "END_008"), dec = B.Any(m => m.Card.Id == "CORE_TTN_843");
        bool roachHand = p.HandZone.Any(c => c.Card.Id == "END_008"), full = B.Count >= 7; string id = t.Source?.Card.Id ?? "";
        bool early = (variant & 1) != 0, eager = (variant & 2) != 0; var opp = p.Opponent.Hero; int mana = p.RemainingMana;
        // Bit 128: two Roaches give 4 Mana back for each hero power: the second one as soon as it still leaves the Mana for the power; then the Demons make room at once.
        if ((variant & 128) != 0)
        {
            // A second Roach costs 3 Mana and a board slot. Each Hero Power use returns 2 extra Mana.
            // Require a ready Hero Power, enough Mana to use it and at least two potential refreshes.
            if (id == "END_008" && t.PlayerTaskType == PlayerTaskType.PLAY_CARD && roach)
            {
                int fuel = p.HandZone.Count(c => LoopDraws.Contains(c.Card.Id) || c.Card.Id is "CORE_SW_066" or "CORE_SW_072" or "CORE_EX1_002" or "TLC_255" || c.Card.Id.StartsWith("TIME_020t") && c is Spell);
                return (variant & 256) == 0 && dec && star && !p.Hero.HeroPower.IsExhausted && B.Count <= 4 && fuel >= 2 && p.DeckZone.Count > 1
                    && mana - ((IPlayable)t.Source).Cost >= p.Hero.HeroPower.Cost ? 100.5 : -1;
            }
            if (B.Count(m => m.Card.Id == "END_008") >= 2) eager = true;
        }
        if ((variant & 64) != 0 && LoopRoomScore(p, t, id) is { } room) return room;
        if ((variant & 4) != 0 && LoopPortalScore(p, t, id, dec, variant) is { } score) return score;
        switch (t.PlayerTaskType)
        {
            case PlayerTaskType.HERO_POWER: return star ? roach ? 100 : roachHand && !full && mana >= 3 ? -1 : 50 : roach ? 98 : -1;
            case PlayerTaskType.TRADE_CARD: return dec && !full ? 80 : -1;
            case PlayerTaskType.MINION_ATTACK:
            case PlayerTaskType.HERO_ATTACK:
                if (t.ActionTarget == opp) return 97;
                if (t.ActionTarget is not Minion m) return -1;
                bool token = LoopRush.Contains(id); int atk = (t.Source as Character)?.AttackDamage ?? 0;
                if (m.Card.Id.StartsWith("TIME_020t")) return token ? 90 : -1;
                double worth = (m.HasTaunt ? 3 : 0) + (atk >= m.Health ? 2 : 0) + (m.AttackDamage > 0 ? 1 : -3);
                return token ? (full || eager ? 85 : B.Count >= 6 ? 79 : 12) + worth : m.HasTaunt ? 28 + worth : -1;
            case PlayerTaskType.PLAY_CARD:
                if (id == "JAIL_EVENT_101") return !star ? 96 : early && roach && dec ? 93 : 20;
                if (id == "END_008") return full ? -1 : roach ? 70 : 95;
                if (id == "CORE_TTN_843") return full ? -1 : dec ? 65 : 94;
                if (id == "TIME_020") return 99;
                if (id.StartsWith("TIME_020t") && t.Source is Spell) return p.Opponent.BoardZone.Count < 7 && B.Any(x => LoopRush.Contains(x.Card.Id) && x.CanAttack) ? 91 : -1;
                if (id == "BE_877") return t.ActionTarget == opp ? t.Source is IPlayable c && c.Cost == 0 ? 92 : 25 : -1;
                if (id == "TLC_630t") return t.ActionTarget == opp && !full ? 35 : -1;
                if (LoopDraws.Contains(id)) return dec && !full ? (((IPlayable)t.Source).Cost == 0 ? 83 : 60) : 15;
                return -1;
            case PlayerTaskType.END_TURN: return 0;
            default: return -1;
        }
    }

    /// <summary>Variant 4's moves with portals; null: the usual rank.</summary>
    private static double? LoopPortalScore(Controller p, PlayerTask t, string id, bool dec, int variant)
    {
        static bool Demon(IEntity e) => e is Minion m && m.Card.Id.StartsWith("TIME_020t");
        bool soon = !dec && p.HandZone.Any(c => c.Card.Id == "CORE_TTN_843" && c.Cost <= p.RemainingMana);
        switch (t.PlayerTaskType)
        {
            case PlayerTaskType.PLAY_CARD when id.StartsWith("TIME_020t") && t.Source is Spell:
                return p.Opponent.BoardZone.Count >= 7 || soon || !LoopPortalKill(p, variant) ? -1 : dec ? 101 : 30;
            case PlayerTaskType.PLAY_CARD when id == "TIME_020t1" && (variant & 32) == 0: return p.Hero.Weapon == null ? 26 : -1;
            case PlayerTaskType.PLAY_CARD when (variant & 8) == 0 && id is "BE_877" or "TLC_630t" && Demon(t.ActionTarget): return soon ? -1 : 88;
            case PlayerTaskType.PLAY_CARD when id == "CATA_526" && (variant & 16) == 0:
                int deaths = p.BoardZone.Concat(p.Opponent.BoardZone).Count(m => m.Health == 1 && !m.HasDivineShield);
                return p.BoardZone.Any(m => m.Card.Id is "END_008" or "CORE_TTN_843" && m.Health <= 1) || deaths == 0 ? -1 : deaths >= 3 ? 86 : 15;
            case PlayerTaskType.HERO_ATTACK when (variant & 32) == 0 && t.ActionTarget is Minion m && (Demon(m) || p.Hero.Weapon?.Card.Id == "TIME_020t1" && m.Health <= p.Hero.AttackDamage && !m.HasDivineShield): return soon ? -1 : Demon(m) ? 98 : 99;
            case PlayerTaskType.MINION_ATTACK when Demon(t.ActionTarget):
                return soon ? -1 : LoopRush.Contains(id) ? 97.5 : t.Source is Minion own && own.Health > ((Minion)t.ActionTarget).AttackDamage ? 87 : -1;
            default: return null;
        }
    }

    /// <summary>Variant bit 64: the board full of small Demons that cannot attack stops the loop (a fifth of the launches). 布洛克斯加的奋战 kills them and
    /// draws a card for each; 饥渴洞窟 (free after a death), 烟雾熏蒸 and the stinger make room by hitting them. null: the usual rank.</summary>
    private static double? LoopRoomScore(Controller p, PlayerTask t, string id)
    {
        if (t.PlayerTaskType != PlayerTaskType.PLAY_CARD || id is not ("CATA_526" or "BE_877" or "TLC_901" or "TLC_630t")) return null;
        var dec = p.BoardZone.FirstOrDefault(m => m.Card.Id == "CORE_TTN_843");
        bool Small(Minion m) => LoopRush.Contains(m.Card.Id) && m.Health == 1 && !m.HasDivineShield;
        int idle = p.BoardZone.Count(m => Small(m) && !m.CanAttack), count = p.BoardZone.Count;
        if (id == "CATA_526")
        {
            int deaths = p.BoardZone.Concat(p.Opponent.BoardZone).Count(m => m.Health == 1 && !m.HasDivineShield);
            if (dec == null || dec.Health <= 1 || p.BoardZone.Any(m => m.Card.Id == "END_008" && m.Health <= 1) || deaths == 0) return null;
            return idle >= 2 && count >= 6 ? 91.5 : null;  // holding it back otherwise cost win rate
        }
        bool fuel = p.DeckZone.Count > 0 && p.HandZone.Any(c => c != t.Source && (LoopDraws.Contains(c.Card.Id) || c.Card.Id is "CORE_SW_066" or "CORE_SW_072" or "CORE_EX1_002" or "TLC_255"));
        bool needed = dec != null && count >= (p.BoardZone.Count(m => m.Card.Id == "END_008") >= 2 ? 6 : 7) && fuel && idle > 0;
        if (t.ActionTarget is not Minion own || own.Controller != p || !Small(own) || own.CanAttack) return id == "TLC_901" ? -1 : null;
        return !needed ? -1 : id switch
        {
            "BE_877" => 93,
            "TLC_901" => idle >= 3 && dec.Health > 3 ? 92.5 : -1,
            _ => p.Opponent.BoardZone.Count > 0 ? 80 : -1
        };
    }

    /// <summary>Casting Soul Sacrifice while the hero power is not Collapsing Star, or null.</summary>
    private static PlayerTask LoopStar(Controller p, IEnumerable<PlayerTask> tasks) => p.Hero.HeroPower.Card.Id == "JAIL_EVENT_101hp" ? null
        : tasks.FirstOrDefault(t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD && t.Source?.Card.Id == "JAIL_EVENT_101");

    private sealed record LoopTry(bool Win, int Left, int Powers, AutoStep[] Steps, double[] Chances);

    /// <summary>One try of the turn without a model (choices at random).</summary>
    private static (bool Win, int Left, int Powers) LoopScript(Game root, int seat, int seed, int variant)
    {
        var g = root.CloneForSimulation(seed);
        var p = Seat(g, seat);
        p.DeckZone.Shuffle();
        var random = new Random(seed);
        int turn = g.Turn, powers = 0;
        for (int step = 0; step < 250 && g.State != State.COMPLETE && g.Turn == turn; step++)
        {
            var legal = Legal(g, 0);
            var best = legal[0].PlayerTaskType == PlayerTaskType.CHOOSE ? legal[random.Next(legal.Count)]
                : legal.MaxBy(t => LoopScore(p, t, variant) + random.NextDouble() * .5);
            if (best.PlayerTaskType == PlayerTaskType.END_TURN) break;
            if (best.PlayerTaskType == PlayerTaskType.HERO_POWER) powers++;
            Apply(g, best);
        }
        return (Winner(g) == seat, p.Opponent.Hero.Health + p.Opponent.Hero.Armor, powers);
    }

    /// <summary>Options: model, in (records with Replay, Raza DH as Primary), out, decks, infer_decks, placement_rule (5), worlds (24: tries of the
    /// script a turn), tries (8: of the policy, and of the script with examples), min_kill (.3: examples only from turns the script wins this often),
    /// holdout (4: one game in 4, by a hash of the seed, gives no examples), threads.</summary>
    public static int AutoStoneLoopTeach(string[] args)
    {
        var options = V7Options(args);
        int worlds = V7Int(options, "worlds", 24), tries = V7Int(options, "tries", 8), holdout = V7Int(options, "holdout", 4);
        double minKill = V7Double(options, "min_kill", .3);
        var play = AutoSearch(new Dictionary<string, string> { ["rollout_k"] = "1", ["mull_mode"] = "policy",
            ["placement_rule"] = options.GetValueOrDefault("placement_rule", "5"), ["quest_keep"] = options.GetValueOrDefault("quest_keep", "v2") });
        var run = new AutoRun(options, seeds: 1);
        using var model = new AutoStoneGpuClient(V7Required(options, "model"));
        using var output = V7Output(V7Required(options, "out"));
        object gate = new();
        int games = 0, failed = 0, turns = 0;
        Parallel.ForEach(File.ReadLines(V7Required(options, "in")), new ParallelOptions { MaxDegreeOfParallelism = V7Int(options, "threads", 12) }, line =>
        {
            using var document = JsonDocument.Parse(line);
            var row = document.RootElement;
            int seed = row.GetProperty("Seed").GetInt32(), me = row.GetProperty("Seat").GetInt32();
            try
            {
                var replay = row.GetProperty("Replay").Deserialize<AutoReplay>(AutoJson);
                ImportedDeck Deck(string key) => Array.Find(run.Decks, d => d.Label == row.GetProperty(key).GetString()) ?? throw new InvalidDataException($"Unknown deck {row.GetProperty(key)}.");
                var (own, other) = (Deck("Primary"), Deck("Opponent"));
                var live = CreateGame(own, other, me, replay.DealSeed ?? seed, run.Meta);
                var trace = new AutoMatchTrace(seed, me == 1 ? own : other, me == 1 ? other : own, run.Brain, captureOpening: false, privileged: false) { UsesHandTokens = model.UsesHandTokens };
                int seen = 0;
                for (int step = 0; live.State != State.COMPLETE; step++)
                {
                    var legal = Legal(live, step);
                    if (step >= replay.Choices.Length || AutoLegalHash(legal) != replay.Legal[step]) throw new InvalidDataException($"The replay differs at step {step}.");
                    trace.BeforeDecision(live);
                    var p = Seat(live, me);
                    if (live.Step != Step.BEGIN_MULLIGAN && live.Turn != seen && legal[0].Controller.PlayerId == me)
                    {
                        seen = live.Turn;
                        if (legal[0].PlayerTaskType != PlayerTaskType.CHOOSE && LoopCost(p) <= p.RemainingMana) Turn(live, trace, seed, me, own, other, row);
                    }
                    var task = legal[replay.Choices[step]];
                    trace.BeforeEndTurn(live, legal, task);
                    trace.BeforeTask(live, legal, task, false);
                    Apply(live, task);
                    trace.AfterTask(live);
                }
                Interlocked.Increment(ref games);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                if (Interlocked.Increment(ref failed) <= 5) Console.Error.WriteLine($"seed {seed}: {error}");
            }
        });
        Console.WriteLine(JsonSerializer.Serialize(new { games, failed, turns }));
        return games > 0 ? 0 : 1;

        void Turn(Game live, AutoMatchTrace trace, int seed, int me, ImportedDeck own, ImportedDeck other, JsonElement row)
        {
            int Seed(int kind, int i) => Salt(seed, me, live.Turn, kind + i);
            // The best variant is chosen on other shuffles than those that count.
            int variant = Enumerable.Range(0, 4).MaxBy(v => { var r = Enumerable.Range(0, worlds / 2).Select(i => LoopScript(live, me, Seed(70000 + 1000 * v, i), v)).ToArray();
                return r.Average(x => x.Win ? 1.0 : 0) - .0001 * r.Average(x => x.Win ? 0 : x.Left); });
            var script = Enumerable.Range(0, worlds).Select(i => LoopScript(live, me, Seed(80000, i), variant)).ToArray();
            double kill = script.Average(x => x.Win ? 1.0 : 0);
            var policy = Enumerable.Range(0, tries).Select(i => Try(live, trace, Seed(90000, i), me, own, -1, false)).ToArray();
            bool held = holdout > 0 && ((uint)seed * 2654435761u >> 16) % holdout == 0;  // the seeds of a run are not spread over all remainders
            var examples = kill >= minKill ? Enumerable.Range(0, tries).Select(i => Try(live, trace, Seed(90000, i), me, own, variant, !held)).ToArray() : [];
            var p = Seat(live, me);
            string text = JsonSerializer.Serialize(new { Seed = seed, Seat = me, live.Turn, Round = row.GetProperty("Round").GetInt32(), Won = row.GetProperty("Winner").GetInt32() == me, Held = held,
                Primary = own.Label, Opponent = other.Label, Variant = variant, Kill = kill, Left = script.Average(x => x.Win ? 0 : x.Left), Powers = script.Average(x => x.Powers),
                PolicyKill = policy.Average(x => x.Win ? 1.0 : 0), PolicyPowers = policy.Average(x => x.Powers), ExampleKill = examples.Length == 0 ? (double?)null : examples.Average(x => x.Win ? 1.0 : 0),
                Health = p.Opponent.Hero.Health + p.Opponent.Hero.Armor, Mana = p.RemainingMana, OnBoard = new[] { "END_008", "CORE_TTN_843" }.Count(id => p.BoardZone.Any(m => m.Card.Id == id)),
                Examples = held ? [] : examples }, AutoJson);
            Interlocked.Increment(ref turns);
            lock (gate) output.WriteLine(text);
        }

        // variant -1: the policy's likeliest moves; otherwise the script, choices and board places by the policy.
        LoopTry Try(Game root, AutoMatchTrace history, int seed, int me, ImportedDeck own, int variant, bool record)
        {
            var (g, trace) = (root.CloneExact(history: true), history.ForkReplay());
            g.Reseed(seed);
            var p = Seat(g, me);
            p.DeckZone.Shuffle();
            var seat = new AutoStoneSeatPolicy(model, seed, me, own, 0, 0, play, trace, 0, 1);
            int turn = g.Turn, powers = 0;
            var steps = new List<AutoStep>();
            var chances = new List<double>();
            for (int step = 0; step < 250 && g.State != State.COMPLETE && g.Turn == turn; step++)
            {
                var legal = Legal(g, step);
                trace.BeforeDecision(g);
                var task = legal[0];
                if (legal.Count > 1)
                {
                    task = seat.Choose(g, legal, false);
                    if (variant >= 0 && legal[0].PlayerTaskType != PlayerTaskType.CHOOSE && seat.LastDecision is { Tasks: { Length: > 1 } tasks })
                    {
                        var logits = seat.LastLogits;
                        int best = Enumerable.Range(0, tasks.Length).MaxBy(i => LoopScore(p, tasks[i], variant) + .4 * Math.Exp(AutoLogProb(logits, i, 1)));
                        task = tasks[best];
                        chances.Add(Math.Round(Math.Exp(AutoLogProb(CollapseSlots(seat.LastRoot.Actions, logits), best, 1)), 4));
                        if (record) steps.Add(new AutoStep(me, g.Turn, 0, seat.LastRoot.State, seat.LastRoot.Actions, best, null, p.Hero.Health + p.Hero.Armor, p.Opponent.Hero.Health + p.Opponent.Hero.Armor));
                    }
                }
                if (task.PlayerTaskType == PlayerTaskType.END_TURN) break;
                if (task.PlayerTaskType == PlayerTaskType.HERO_POWER) powers++;
                trace.BeforeTask(g, legal, task, false);
                Apply(g, task);
                trace.AfterTask(g);
            }
            return new(Winner(g) == me, p.Opponent.Hero.Health + p.Opponent.Hero.Armor, powers, steps.ToArray(), chances.ToArray());
        }
    }

    /// <summary>What the script's rules are worth in whole games when lethal can take multiple turns. Rules, on every one of our turns:
    /// 1 launch: as soon as Star, Roach and Deceptor are there (board or hand) and can be paid, the script plays until it finds no move, the policy ends the turn;
    /// 2 early: Soul Sacrifice is cast as soon as it can be paid while the hero power is not Collapsing Star, so that the launch costs 2 Mana less.
    /// From the first moment of a recorded game at which a rule applies (from=launch: rule 1 only) it is played to the end, both players with the
    /// policy's likeliest moves, every arm from the same shuffles. arms (0,1,2,3): 0 the policy, 1, 2, 3 = both rules, 4 the taught model without rules;
    /// 5: rule 1, and Soul Sacrifice early only when Roach and Deceptor are there; 6: rule 1, and Soul Sacrifice only when the policy would end the turn; 7: rule 1 with the use of portals; 8: 6 and 7 together; 9: 6 and room on the full board; 10: 9 and the second Roach early; 11: 6 and the second Roach only when it pays; 12: 6 without a second Roach; 100 + bits: 7 without the parts of LoopScore's bits 8, 16, 32.
    /// Options as above without tries and min_kill; taught, replicates (16). record=1: the first arm only, its games as examples: every move a rule chose, with the result.
    /// show="seed:seat:shuffle:arm;...": only these playouts, written as games for the replay
    /// page (frames of the whole game; loop = first frame after the recorded part, by = script or policy, chance = the policy's for the move, value = its forecast).</summary>
    public static int AutoStoneLoopPlay(string[] args)
    {
        var options = V7Options(args);
        var show = options.GetValueOrDefault("show", "").Split(';', StringSplitOptions.RemoveEmptyEntries).Select(x => Array.ConvertAll(x.Split(':'), int.Parse)).ToArray();
        int replicates = V7Int(options, "replicates", 16), worlds = V7Int(options, "worlds", 24);
        var armList = options.GetValueOrDefault("arms", "0,1,2,3").Split(',').Select(int.Parse).ToArray();
        bool record = V7Int(options, "record", 0) != 0, early = options.GetValueOrDefault("from", "early") == "early";
        var play = AutoSearch(new Dictionary<string, string> { ["rollout_k"] = "1", ["mull_mode"] = "policy",
            ["placement_rule"] = options.GetValueOrDefault("placement_rule", "5"), ["quest_keep"] = options.GetValueOrDefault("quest_keep", "v2") });
        var run = new AutoRun(options, seeds: 1);
        using var model = new AutoStoneGpuClient(V7Required(options, "model"));
        using var taught = options.ContainsKey("taught") ? new AutoStoneGpuClient(options["taught"]) : null;
        using var output = V7Output(V7Required(options, "out"));
        object gate = new();
        int games = 0, failed = 0;
        Parallel.ForEach(File.ReadLines(V7Required(options, "in")), new ParallelOptions { MaxDegreeOfParallelism = V7Int(options, "threads", 12) }, line =>
        {
            using var document = JsonDocument.Parse(line);
            var row = document.RootElement;
            int seed = row.GetProperty("Seed").GetInt32(), me = row.GetProperty("Seat").GetInt32();
            try
            {
                var replay = row.GetProperty("Replay").Deserialize<AutoReplay>(AutoJson);
                ImportedDeck Deck(string key) => Array.Find(run.Decks, d => d.Label == row.GetProperty(key).GetString()) ?? throw new InvalidDataException($"Unknown deck {row.GetProperty(key)}.");
                ImportedDeck[] decks = [null, null, null];
                (decks[me], decks[3 - me]) = (Deck("Primary"), Deck("Opponent"));
                var live = CreateGame(decks[me], decks[3 - me], me, replay.DealSeed ?? seed, run.Meta);
                var trace = new AutoMatchTrace(seed, decks[1], decks[2], run.Brain, captureOpening: false, privileged: false) { UsesHandTokens = model.UsesHandTokens };
                var wanted = show.Where(x => x[0] == seed && x[1] == me).ToArray();
                if (show.Length > 0 && wanted.Length == 0) return;
                var frames = new List<System.Text.Json.Nodes.JsonNode>();
                for (int step = 0; live.State != State.COMPLETE; step++)
                {
                    var legal = Legal(live, step);
                    if (step >= replay.Choices.Length || AutoLegalHash(legal) != replay.Legal[step]) throw new InvalidDataException($"The replay differs at step {step}.");
                    trace.BeforeDecision(live);
                    var p = Seat(live, me);
                    if (live.Step != Step.BEGIN_MULLIGAN && legal[0].Controller.PlayerId == me && legal[0].PlayerTaskType != PlayerTaskType.CHOOSE && (LoopCost(p) <= p.RemainingMana || early && LoopStar(p, legal) != null))
                    {
                        bool launch = LoopCost(p) <= p.RemainingMana;
                        int best = launch ? Variant(live, me, Salt(seed, me, live.Turn, 70000)) : 0;
                        double kill = launch ? Enumerable.Range(0, worlds).Average(i => LoopScript(live, me, Salt(seed, me, live.Turn, 80000 + i), best).Win ? 1.0 : 0) : 0;
                        if (record)
                        {
                            for (int r = 0; r < replicates; r++)
                            {
                                var steps = new List<AutoStep>();
                                var end = End(live, trace, Salt(seed, me, live.Turn, 95000 + r), me, decks, armList[0], steps: steps);
                                if (steps.Count == 0) continue;
                                string example = JsonSerializer.Serialize(new { Seed = seed, Seat = me, GroupId = r, Primary = decks[me].Label, Opponent = decks[3 - me].Label,
                                    Winner = end.Item1 == .5 ? 0 : end.Item1 == 1 ? me : 3 - me, Turns = steps[^1].Turn, Steps = steps }, AutoJson);
                                lock (gate) output.WriteLine(example);
                            }
                            break;
                        }
                        foreach (var x in wanted)
                        {
                            var all = new List<System.Text.Json.Nodes.JsonNode>(frames.Select(f => f.DeepClone()));
                            var end = End(live, trace, Salt(seed, me, live.Turn, 95000 + x[2]), me, decks, x[3], all);
                            string game = JsonSerializer.Serialize(new { seed, seat = me, shuffle = x[2], arm = x[3], decks = new[] { decks[1].Label, decks[2].Label }, winner = end.Item1 == .5 ? 0 : end.Item1 == 1 ? me : 3 - me,
                                kill, variant = best, loop = frames.Count, turn = live.Turn, frames = all });
                            lock (gate) output.WriteLine(game);
                        }
                        if (show.Length > 0) return;
                        var arms = armList.Select(_ => new List<(double Win, int Powers, int Drawn, int Portals, int Launches, int StarTurn)>()).ToArray();
                        for (int r = 0; r < replicates; r++)
                            for (int a = 0; a < armList.Length; a++) arms[a].Add(End(live, trace, Salt(seed, me, live.Turn, 95000 + r), me, decks, armList[a]));
                        string text = JsonSerializer.Serialize(new { Seed = seed, Seat = me, live.Turn, Primary = decks[me].Label, Opponent = decks[3 - me].Label, Kill = kill, Launch = launch, Star = p.Hero.HeroPower.Card.Id == "JAIL_EVENT_101hp", Arms = armList,
                            Win = arms.Select(a => a.Select(x => x.Win)), Powers = arms.Select(a => a.Average(x => x.Powers)), Drawn = arms.Select(a => a.Average(x => x.Drawn)), Portals = arms.Select(a => a.Average(x => x.Portals)),
                            Pair = p.BoardZone.Count(m => m.Card.Id == "END_008") + p.HandZone.Count(c => c.Card.Id == "END_008") >= 2, Launches = arms.Select(a => a.Average(x => x.Launches)), StarTurn = arms.Select(a => a.Average(x => x.StarTurn)) });
                        lock (gate) output.WriteLine(text);
                        break;
                    }
                    var task = legal[replay.Choices[step]];
                    if (wanted.Length > 0 && legal.Count > 1) frames.Add(JsonSerializer.SerializeToNode(PlayFrame(live, task, 0)));
                    trace.BeforeEndTurn(live, legal, task);
                    trace.BeforeTask(live, legal, task, false);
                    Apply(live, task);
                    trace.AfterTask(live);
                }
                Interlocked.Increment(ref games);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                if (Interlocked.Increment(ref failed) <= 5) Console.Error.WriteLine($"seed {seed}: {error}");
            }
        });
        if (show.Length > 0) games = show.Length;
        Console.WriteLine(JsonSerializer.Serialize(new { games, failed }));
        return games > 0 ? 0 : 1;

        int Variant(Game game, int me, int seed, int more = 0) => Enumerable.Range(more, 4).MaxBy(v =>
        {
            var r = Enumerable.Range(0, worlds / 3).Select(i => LoopScript(game, me, Salt(seed, v, i, 1), v)).ToArray();
            return r.Average(x => x.Win ? 1.0 : 0) - .0001 * r.Average(x => x.Win ? 0 : x.Left);
        });

        // The result; most hero powers in one turn; cards drawn in the rest of the game (deck shrinks); our highest portal (5: the last one, 6: Broxigar);
        // turns with a launch (by the script, or for the policy: all three on the board); our turns until Collapsing Star (99: never).
        (double, int, int, int, int, int) End(Game root, AutoMatchTrace history, int seed, int me, ImportedDeck[] decks, int arm,
            List<System.Text.Json.Nodes.JsonNode> frames = null, List<AutoStep> steps = null)
        {
            var (g, trace) = (root.CloneExact(history: true), history.ForkReplay());
            g.Reseed(seed);
            g.Player1.DeckZone.Shuffle();
            g.Player2.DeckZone.Shuffle();
            var p = Seat(g, me);
            var seats = new AutoStoneSeatPolicy[3];
            for (int s = 1; s <= 2; s++) seats[s] = new(s == me && arm == 4 ? taught : model, seed, s, decks[s], 0, 0, play, trace, 0, 1);
            int turn = 0, start = g.Turn, deck = p.DeckZone.Count, powers = 0, most = 0, portals = 0, launches = 0, starTurn = 99, variant = -1;
            bool done = false, seen = false;  // of this turn: the launch is over; counted as a launch
            for (int step = 0; g.State != State.COMPLETE; step++)
            {
                if (step >= 4000) throw new InvalidOperationException("Too many moves.");
                if (g.Turn != turn) (turn, powers, variant, done, seen) = (g.Turn, 0, -1, false, false);
                var legal = Legal(g, step);
                trace.BeforeDecision(g);
                int actor = legal[0].Controller.PlayerId;
                var task = legal[0];
                string by = "policy";
                double? chance = null;
                if (legal.Count > 1)
                {
                    task = seats[actor].Choose(g, legal, false);
                    if (actor == me && arm is >= 1 and not 4 && legal[0].PlayerTaskType != PlayerTaskType.CHOOSE && seats[actor].LastDecision is { Tasks: { Length: > 1 } tasks })
                    {
                        var logits = seats[actor].LastLogits;
                        int best = -1;
                        if (arm != 2 && !done && variant < 0 && LoopCost(p) <= p.RemainingMana) variant = Variant(g, me, Salt(seed, g.Turn, step, 2), arm >= 100 ? 4 + arm - 100 : arm is 7 or 8 ? 4 : arm == 9 ? 64 : arm == 10 ? 192 : arm == 11 ? 128 : arm == 12 ? 384 : 0);
                        if (!done && variant >= 0)
                        {
                            best = Enumerable.Range(0, tasks.Length).MaxBy(i => LoopScore(p, tasks[i], variant) + .4 * Math.Exp(AutoLogProb(logits, i, 1)));
                            if (tasks[best].PlayerTaskType == PlayerTaskType.END_TURN) (done, best) = (true, -1);
                        }
                        else if (LoopStar(p, tasks) is { } star && (arm is 2 or 3 || arm is 6 or >= 8 and <= 12 && task.PlayerTaskType == PlayerTaskType.END_TURN
                            || arm == 5 && new[] { "END_008", "CORE_TTN_843" }.All(id => p.BoardZone.Any(m => m.Card.Id == id) || p.HandZone.Any(c => c.Card.Id == id)))) best = Array.IndexOf(tasks, star);
                        if (best >= 0)
                        {
                            (task, by, chance) = (tasks[best], "script", Math.Exp(AutoLogProb(CollapseSlots(seats[actor].LastRoot.Actions, logits), best, 1)));
                            steps?.Add(new AutoStep(me, g.Turn, 0, seats[actor].LastRoot.State, seats[actor].LastRoot.Actions, best, null, p.Hero.Health + p.Hero.Armor, p.Opponent.Hero.Health + p.Opponent.Hero.Armor));
                        }
                    }
                }
                if (actor == me && task.PlayerTaskType == PlayerTaskType.HERO_POWER) most = Math.Max(most, ++powers);
                if (actor == me && p.Hero.HeroPower.Card.Id == "JAIL_EVENT_101hp")
                {
                    if (starTurn == 99) starTurn = (g.Turn - start) / 2;
                    if (!seen && p.BoardZone.Any(m => m.Card.Id == "END_008") && p.BoardZone.Any(m => m.Card.Id == "CORE_TTN_843")) (seen, launches) = (true, launches + 1);
                }
                foreach (var c in p.HandZone)
                    if (c.Card.Id is "TIME_020") portals = 6;
                    else if (c.Card.Id.StartsWith("TIME_020t") && c.Card.Id[^1] is >= '2' and <= '5') portals = Math.Max(portals, c.Card.Id[^1] - '0');
                if (frames != null && legal.Count > 1)
                {
                    var frame = JsonSerializer.SerializeToNode(PlayFrame(g, task, 0));
                    (frame["by"], frame["chance"], frame["value"]) = (by, chance, seats[actor].LastValue);
                    frames.Add(frame);
                }
                trace.BeforeEndTurn(g, legal, task);
                trace.BeforeTask(g, legal, task, false);
                Apply(g, task);
                trace.AfterTask(g);
            }
            frames?.Add(JsonSerializer.SerializeToNode(PlayFrame(g, null, 0)));
            int winner = Winner(g);
            return (winner == 0 ? .5 : winner == me ? 1 : 0, most, deck - p.DeckZone.Count, portals, launches, starTurn);
        }
    }
}
