using System.Globalization;
using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

// The search as a teacher.
// 1. Rollouts, teach_share > 0: a share of the recorded decisions is searched and gets the target distribution
//    policy * exp(win probability / teach_tau). The move that is played stays the policy's own sample, so PPO is not affected.
// 2. autostone-teacher-check: positions of the policy's own games; where a search wants another move than the policy, every
//    such move is played to the end by the policy on both sides. Says whether the search is right, and by how much.
internal static partial class TurnValueExperiment
{
    /// <summary>teach_share, teach_tau, teach_max_prob (surer decisions are skipped); teach_min_gain: no label unless the best move
    /// beats the policy's favourite by this win probability (0: every searched decision); teach.KEY=VALUE is a search option.</summary>
    private sealed record AutoTeachOptions(double Share, double Tau, double MaxProb, double MinGain, AutoSearchOptions Search)
    {
        public static AutoTeachOptions Read(Dictionary<string, string> options, AutoSearchOptions play)
        {
            double share = V7Double(options, "teach_share", 0), tau = V7Double(options, "teach_tau", 0.02);
            double maxProb = V7Double(options, "teach_max_prob", 0.99);
            double minGain = V7Double(options, "teach_min_gain", 0);
            if (!(minGain >= 0 && minGain < 1)) throw new ArgumentException("Expected teach_min_gain in [0, 1).");
            if (!(share >= 0 && share <= 1) || !(tau > 0) || !double.IsFinite(tau) || !(maxProb > 0 && maxProb <= 1))
                throw new ArgumentException("Expected teach_share in 0..1, teach_tau > 0 and teach_max_prob in (0, 1].");
            if (share == 0) return null;
            if (play.RolloutK > 1) throw new ArgumentException("teach_share needs rollouts without search (rollout_k=1).");
            var search = AutoCheckSearch(options, "teach.", play);
            if (search.GumbelScale != 0 || search.EvRerankTop <= 0)
                throw new ArgumentException("The teacher needs gumbel_scale=0 and ev_rerank_top > 0.");
            return new(share, tau, maxProb, minGain, search);
        }

        public AutoTeacher Create(IAutoStoneEvaluator model, int seed, int seat, ImportedDeck deck, AutoMatchTrace trace, int group) =>
            new(this, new AutoStoneSeatPolicy(model, seed, seat, deck, 0, 0, Search, trace, group, 1),
                new Random(Salt(seed, seat, unchecked(9091 + group * 1009))));
    }

    /// <summary>The tuned search of the evaluations, changed by the options that start with prefix. No reuse of plans.</summary>
    private static AutoSearchOptions AutoCheckSearch(Dictionary<string, string> options, string prefix, AutoSearchOptions play)
    {
        var fields = new Dictionary<string, string> { ["search_mode"] = "gumbel", ["rollout_k"] = "16", ["gumbel_scale"] = "0",
            ["ev_prior_lambda"] = ".01", ["ev_rerank_top"] = "16", ["ev_worlds"] = "12" };
        foreach (var (key, value) in options)
            if (key.StartsWith(prefix, StringComparison.Ordinal)) fields[key[prefix.Length..]] = value;
        fields["plan_reuse"] = "0";
        return AutoSearch(fields) with { PlacementRule = play.PlacementRule, QuestKeep = play.QuestKeep, MullMode = play.MullMode };
    }

    private sealed class AutoTeacher(AutoTeachOptions options, AutoStoneSeatPolicy searcher, Random random)
    {
        /// <summary>Q: log weights of the target over all actions, Visits: 1 everywhere (marks a label). Null: no label.</summary>
        public AutoSearchResult Label(Game game, PlayerTask[] tasks, float value, float[] logits, AutoAction[] actions,
            FairFacts facts, AutoState rootSample)
        {
            if (random.NextDouble() >= options.Share) return null;
            var logp = Enumerable.Range(0, logits.Length).Select(i => AutoLogProb(logits, i, 1)).ToArray();
            if (Math.Exp(logp.Max()) >= options.MaxProb) return null;
            var found = searcher.ChooseGumbelSearch(game, tasks, value, CollapseSlots(actions, logits), LethalBound.Plausible(facts),
                recordPolicy: false, rootSample: rootSample);
            if (found.Chosen < 0 || found.Ev is not { } tried) return null;
            if (options.MinGain > 0 && !found.DeterministicWin)
            {
                var cards = CollapseSlots(actions, logits);
                double favourite = SpreadSlots(actions, tried)[Array.IndexOf(cards, cards.Max())];
                if (double.IsNaN(favourite) || tried.Where(ev => !double.IsNaN(ev)).Max() - favourite < options.MinGain) return null;
            }
            var target = AutoTeachTarget(logp, SpreadSlots(actions, tried), options.Tau,
                found.DeterministicWin ? 1 / (1 + Math.Exp(-value)) : null);
            return target == null ? null : new AutoSearchResult(found.Chosen, target, Array.ConvertAll(target, _ => 1), 0, null);
        }
    }

    /// <summary>Log weights: log policy + (win probability - mean) / tau for the moves that were tried. The mean is that of the
    /// tried moves under the policy, so a move that was not tried counts as an average one. others: the value of every other move
    /// when the search stopped at a sure win. Null when nothing can be compared.</summary>
    internal static double[] AutoTeachTarget(double[] logp, double[] ev, double tau, double? others = null)
    {
        double mass = 0, sum = 0;
        int tried = 0;
        for (int i = 0; i < ev.Length; i++)
            if (!double.IsNaN(ev[i])) (mass, sum, tried) = (mass + Math.Exp(logp[i]), sum + Math.Exp(logp[i]) * ev[i], tried + 1);
        if (others == null && tried < 2 || tried == 0 || !(mass > 0)) return null;
        double mean = others ?? sum / mass;
        return Enumerable.Range(0, ev.Length)
            .Select(i => Math.Round(Math.Max(-60, logp[i] + (double.IsNaN(ev[i]) ? 0 : (ev[i] - mean) / tau)), 4)).ToArray();
    }

    // The search tries one slot of a card for all of them (CollapseSlots): its value counts for every slot, so the target
    // changes how likely the card is, not where it goes.
    private static double[] SpreadSlots(AutoAction[] actions, double[] ev)
    {
        var result = (double[])ev.Clone();
        for (int i = 0; i < result.Length;)
        {
            int end = i + 1;
            if (actions[i].RuleSlot > 0)
                while (end < result.Length && actions[end].RuleSlot > 0 && actions[end].Position != actions[end].RuleSlot - 1) end++;
            double best = double.NaN;
            for (int j = i; j < end; j++) if (!double.IsNaN(ev[j]) && !(ev[j] <= best)) best = ev[j];
            for (int j = i; j < end; j++) result[j] = best;
            i = end;
        }
        return result;
    }

    private sealed record TeacherMove(int Idx, string Type, string Src, string Tgt, double Prob, double[] Wins);
    private sealed record TeacherPick(int Idx, string Kind, double? Ev, double? EvPolicy, double Ms, int? Differ = null, double? Sigmas = null, double? Gap = null);

    /// <summary>Options: model, out, first, seeds, workers, decks, infer_decks, placement_rule; temp (1: the games the positions come
    /// from), check_share, check_max_prob, replicates; searches: how many are compared (2);
    /// a.KEY, b.KEY, c.KEY, ...: the search options of each.</summary>
    public static int AutoStoneTeacherCheck(string[] args)
    {
        var options = V7Options(args);
        double share = V7Double(options, "check_share", 0.05), maxProb = V7Double(options, "check_max_prob", 0.99);
        double temp = V7Double(options, "temp", 1);
        int replicates = V7Int(options, "replicates", 16), lethalMs = V7Int(options, "lethal_ms", 15);
        if (!(share > 0 && share <= 1) || replicates < 1 || !(temp >= 0)) throw new ArgumentException("Expected check_share in (0, 1], replicates >= 1, temp >= 0.");
        var play = AutoSearch(new Dictionary<string, string> { ["rollout_k"] = "1", ["mull_mode"] = "policy",
            ["placement_rule"] = options.GetValueOrDefault("placement_rule", "4"), ["quest_keep"] = options.GetValueOrDefault("quest_keep", "v2") });
        var searches = Enumerable.Range(0, V7Int(options, "searches", 2)).Select(i => AutoCheckSearch(options, (char)('a' + i) + ".", play)).ToArray();
        if (searches.Length == 0) throw new ArgumentException("Expected searches >= 1.");
        var run = new AutoRun(options, seeds: 1);
        using var model = new AutoStoneGpuClient(V7Required(options, "model"));
        var policies = new CfPolicies(model, model, play, play, 0, 0, 1, Self: true);
        using var output = V7Output(V7Required(options, "out"));
        object gate = new();
        int games = 0, errors = 0, positions = 0, changed = 0, playouts = 0, lost = 0;
        run.Play(1, (_, seed, seat, _, primary, opponent) =>
        {
            if (seat == 2) return;  // self-play: both players are checked in one game
            try
            {
                var trace = new AutoMatchTrace(seed, primary, opponent, run.Brain, captureOpening: false, privileged: false)
                    { UsesHandTokens = model.UsesHandTokens };
                ImportedDeck[] decks = [null, primary, opponent];
                var seats = new AutoStoneSeatPolicy[3];
                var searchers = new AutoStoneSeatPolicy[3][];
                for (int s = 1; s <= 2; s++)
                {
                    int who = s;
                    seats[s] = new(model, seed, s, decks[s], temp, 0, play, trace, 0, 1);
                    searchers[s] = Array.ConvertAll(searches, search => new AutoStoneSeatPolicy(model, seed, who, decks[who], 0, lethalMs, search, trace, 0, 1) { TrackLastRerank = true });
                }
                var random = new Random(Salt(seed, 0, 4243));
                var game = CreateGame(primary, opponent, 1, seed, run.Meta);
                for (int step = 0; game.State != State.COMPLETE; step++)
                {
                    var legal = Legal(game, step);
                    trace.BeforeDecision(game);
                    int actor = legal[0].Controller.PlayerId;
                    bool check = game.Step != Step.BEGIN_MULLIGAN && legal.Count > 1 && random.NextDouble() < share;
                    var task = seats[actor].Choose(game, legal, false);
                    if (check && seats[actor].LastDecision.Tasks is { Length: > 1 } tasks && legal[0].Controller.Choice?.ChoiceAction != ChoiceAction.REWIND)
                        Check(game, trace, step, legal, tasks, seats[actor].LastLogits, searchers[actor], seed, actor, decks);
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
        Console.WriteLine(JsonSerializer.Serialize(new { games, errors, positions, changed, playouts, lost, ReplyTurns, ReplyLost,
            ReplyPairedDraws, ReplyDroppedDraws, ReplyFallbacks, ReplyReplaySamples, ReplyCapped, ReplyOwnValues, ReplyViewLost,
            replyHands = ReplyHandCards.ToDictionary(x => x.Key, x => $"{x.Value.Real}/{x.Value.Cards}") }));
        return games > 0 ? 0 : 1;

        void Check(Game game, AutoMatchTrace trace, int step, List<PlayerTask> legal, PlayerTask[] tasks, float[] logits,
            AutoStoneSeatPolicy[] searchers, int seed, int actor, ImportedDeck[] decks)
        {
            int top = Array.IndexOf(logits, logits.Max());
            double Prob(int i) => Math.Exp(AutoLogProb(logits, i, 1));
            if (Prob(top) >= maxProb) return;
            var snapshot = game.CloneExact(history: true);
            var history = trace.ForkReplay();
            var picks = Array.ConvertAll(searchers, searcher =>
            {
                long started = System.Diagnostics.Stopwatch.GetTimestamp();
                var move = BotAction.From(searcher.Choose(game, legal, false));
                double ms = System.Diagnostics.Stopwatch.GetElapsedTime(started).TotalMilliseconds;
                int idx = Array.FindIndex(tasks, t => BotAction.From(t).Equals(move));  // its list may hold other task objects
                var ev = searcher.LastDecision.Search?.Ev;
                double? At(int i) => ev == null || i < 0 || double.IsNaN(ev[i]) ? null : Math.Round(ev[i], 5);
                return new TeacherPick(idx, searcher.LastDecision.Kind, At(idx), At(top), Math.Round(ms, 1), searcher.LastRerank?.Differ,
                    searcher.LastRerank is { } last ? Math.Round(last.Sigmas, 2) : null, searcher.LastRerank is { } r ? Math.Round(r.Gap, 3) : null);
            });
            Interlocked.Increment(ref positions);
            var moves = picks.Select(p => p.Idx).Where(i => i >= 0).Append(top).Distinct().Order().ToArray();
            var played = new List<TeacherMove>();
            if (moves.Length > 1)
            {
                Interlocked.Increment(ref changed);
                foreach (int idx in moves)
                {
                    var wins = new double[replicates];
                    for (int r = 0; r < replicates; r++)
                    {
                        // The same shuffles and random numbers for every move of the position.
                        try { wins[r] = Playout(snapshot, history, step, idx, BotAction.From(tasks[idx]), Salt(seed, actor, step, 100 + r), actor, decks); Interlocked.Increment(ref playouts); }
                        catch (Exception error) when (error is not OutOfMemoryException)
                        {
                            wins[r] = -1;
                            if (Interlocked.Increment(ref lost) <= 5) Console.Error.WriteLine($"seed {seed} step {step} move {idx}: {error}");
                        }
                    }
                    var (type, src, tgt) = DescribeAutoRerankAction(tasks[idx]);
                    played.Add(new(idx, type, src, tgt, Math.Round(Prob(idx), 5), wins));
                }
            }
            string line = JsonSerializer.Serialize(new { Seed = seed, Seat = actor, game.Turn, Step = step, Primary = decks[actor].Label,
                Opponent = decks[3 - actor].Label, Legal = tasks.Length, Top = top, TopProb = Math.Round(Prob(top), 5), Picks = picks, Moves = played });
            lock (gate) output.WriteLine(line);
        }

        double Playout(Game start, AutoMatchTrace history, int step, int idx, BotAction move, int branch, int actor, ImportedDeck[] decks)
        {
            var (game, trace) = (start.CloneExact(history: true), history.ForkReplay());
            game.Reseed(branch);
            // The search does not know the order of either deck. The opponent's hand stays: over many positions it is a fair sample.
            game.Player1.DeckZone.Shuffle();
            game.Player2.DeckZone.Shuffle();
            var self = policies.Create(branch, actor, decks[actor], trace, learner: true);
            PlayCfGame(game, trace, branch, actor, decks[actor], decks[3 - actor], run.Meta, run.Brain, policies, step,
                (g, l, _) => self.Choose(g, l, false), otherRecordPolicy: false,
                force: (g, l, at) =>
                {
                    if (at != step) return null;
                    var task = CfRerankLegal(g, trace, l, play.PlacementRule)[idx];
                    return BotAction.From(task).Equals(move) ? task : throw new InvalidOperationException($"Move {idx} is {BotAction.From(task)}, not {move}.");
                });
            int winner = Winner(game);
            return winner == 0 ? 0.5 : winner == actor ? 1 : 0;
        }
    }
}
