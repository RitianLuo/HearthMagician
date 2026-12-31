using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

// The enemy's turn after the best lines of the search. The policy plays the enemy's turn from its own seat, for several
// hands the enemy may hold; every line meets the same hands. The mean change against the value at the end of the own turn is added to the line.
//   reply_hands=head   hands drawn from the chances of the model's hand head
//   reply_hands=prior  hands drawn from a deck list that fits the enemy's public plays (as the old reply search)
//   reply_hands=true   the real hand. Measurement only: it is not known in a real game
//   reply_view=own     evaluate the post-reply position from our seat (default enemy)
//   reply_draws (4)    hands; reply_lines (4) lines, plus the policy's own; reply_share (1) how much of the change counts
// The deck behind the hand is always drawn from a fitting list. Assumed cards have their printed Cost.
internal static partial class TurnValueExperiment
{
    private static string ReadReplyHands(Dictionary<string, string> options)
    {
        string mode = options.GetValueOrDefault("reply_hands", "").ToLowerInvariant();
        return mode is "" or "head" or "prior" or "true" ? mode : throw new ArgumentException("Expected reply_hands=head, prior or true.");
    }

    internal static long ReplyTurns, ReplyLost;
    private static int replyOther;
    /// <summary>Checks only: cards of the enemy's hand in the simulated turns, and how many are the real ones, by source of the hands.</summary>
    internal static readonly System.Collections.Concurrent.ConcurrentDictionary<string, (long Cards, long Real)> ReplyHandCards = new();

    private static T TryReply<T>(string step, Func<T> simulate) where T : class
    {
        try { return simulate(); }
        catch (Exception error) when (error is not OutOfMemoryException)
        {
            if (Interlocked.Increment(ref ReplyLost) <= 12)
                Console.Error.WriteLine($"reply lost ({step}): {error.GetType().Name}: {error.Message} {string.Join(" ", (error.StackTrace ?? "").Split('\n').Where(line => !line.Contains("System.")).Take(6).Select(line => line.Trim()))}");
            return null;
        }
    }

    /// <summary>One hand by entity from the hand head's chances: the surest slot first. Cards from the deck keep the copy limit.</summary>
    private static Dictionary<int, string> DrawHand((int Entity, bool Drawn, (string Card, float Chance)[] Cards)[] slots,
        IEnumerable<string> seen, Random random, CardClass enemyClass)
    {
        var used = seen.GroupBy(id => id, StringComparer.Ordinal).ToDictionary(g => g.Key, g => g.Count(), StringComparer.Ordinal);
        // Only public evidence: a Warrior can run Hogger even before he is played.
        bool mayHaveHogger = enemyClass == CardClass.WARRIOR || used.ContainsKey(HoggerId);
        var hand = new Dictionary<int, string>();
        foreach (var (entity, drawn, cards) in slots.OrderByDescending(s => s.Cards.Length == 0 ? 0 : s.Cards.Max(c => c.Chance)))
        {
            bool Free(string id) => TryCard(id) is { } card && card.Type != CardType.INVALID &&
                (!drawn || used.GetValueOrDefault(id) < (card.Rarity == Rarity.LEGENDARY && (!mayHaveHogger || id == HoggerId) ? 1 : 2));
            var open = cards.Where(c => c.Chance > 0 && Free(c.Card)).ToArray();
            double left = random.NextDouble() * open.Sum(c => (double)c.Chance);
            if (open.Length == 0) continue;
            string pick = open[^1].Card;
            foreach (var (id, chance) in open)
                if ((left -= chance) < 0) { pick = id; break; }
            hand[entity] = pick;
            if (drawn) used[pick] = used.GetValueOrDefault(pick) + 1;
        }
        return hand;
    }

    private sealed partial class AutoStoneSeatPolicy
    {
        // Save the same replay branch that supplied the EV (turn_after may try several).
        // A bounded prefix of the evaluated worlds gets one paired opponent draw each.
        private AutoEventLog ReplyWorldLog(int world, AutoEventLog rootLog) =>
            search.ReplyHands != "" && search.ReplyShare > 0 && world <= search.ReplyDraws ? rootLog : null;

        private static void SaveReplyWorld(SearchLane lane, int world, BeamReplay replay)
        {
            var p = replay.Position;
            if (p.ReplyLog == null) return;
            lane.ReplySamples ??= [];
            lane.ReplySamples.Remove(world);
            if (!p.State.IsTerminal && (!p.EndedTurn || p.BeforeEnd == null || p.BeforePassLog == null)) return;
            lane.ReplySamples[world] = new AutoEndpoint(p.State, p.BeforePassLog, lane.RootIndex, p.BeforeEnd, p.ReplyLog);
        }

        private (SearchLane Lane, double Probability)[] WithReplies((SearchLane Lane, double Probability)[] lines, Game game, FairBotState root,
            Func<double, SearchLane, double> score, Func<SearchLane, double> priorGap)
        {
            if (search.ReplyShare == 0 || lines.Length < 2) return lines;
            var asked = lines.OrderByDescending(line => score(line.Probability, line.Lane)).Take(search.ReplyLines).ToList();
            var own = lines.OrderByDescending(line => priorGap(line.Lane)).ThenByDescending(line => line.Probability).First();
            if (!asked.Any(line => ReferenceEquals(line.Lane, own.Lane))) asked.Add(own);
            if (asked.Select(line => line.Lane.RootIndex).Distinct().Count() < 2) return lines;
            var delta = ReplyChanges(asked.ConvertAll(line => line.Lane), ReplyHandDraws(game, root),
                Salt(seed, actor, game.Turn, 5501), TrackLastRerank ? RealHand(game, root) : null);
            if (delta == null) return lines;
            return asked.Select((line, i) => (line.Lane,
                Math.Clamp(line.Probability + search.ReplyShare * delta[i], 0, 1))).ToArray();
        }

        /// <summary>By place in the hand: the fair view gives hidden cards other entity ids.</summary>
        private Dictionary<int, string> RealHand(Game game, FairBotState root)
        {
            var (real, view) = (Seat(game, 3 - actor).HandZone.ToArray(), Seat(root.FingerprintGame, 3 - actor).HandZone.ToArray());
            if (real.Length != view.Length) throw new InvalidOperationException("The fair view has another number of cards in hand.");
            return view.Select((card, i) => (card.Id, real[i].Card.Id)).ToDictionary(x => x.Item1, x => x.Item2);
        }

        private Dictionary<int, string>[] ReplyHandDraws(Game game, FairBotState root)
        {
            var draws = new Dictionary<int, string>[search.ReplyDraws];
            var enemy = Seat(root.FingerprintGame, 3 - actor);  // the fair view: hidden cards have no name here
            var ids = enemy.HandZone.Select(card => card.Id).ToArray();
            if (search.ReplyHands == "prior" || ids.Length == 0) return draws;
            if (search.ReplyHands == "true")
            {
                Array.Fill(draws, RealHand(game, root));
                return draws;
            }
            var tokens = LastRoot.State.Tokens.Where(t => t.CardId == "__PUBLIC_OPP_HAND__").ToDictionary(t => t.Slot, t => t.Attrs);
            var slots = model.PredictHand(LastRoot.State, trace.Log(actor).Recent()).Where(s => s.Slot < ids.Length)
                .Select(s => (ids[s.Slot], tokens[s.Slot][3] + tokens[s.Slot][7] + tokens[s.Slot][8] + tokens[s.Slot][9] > 0, s.Cards)).ToArray();
            var seen = PublicOriginals(enemy).ToArray();
            for (int i = 0; i < draws.Length; i++) draws[i] = DrawHand(slots, seen, new Random(Salt(seed, actor, game.Turn, 5601 + i)), enemy.BaseClass);
            return draws;
        }

        internal int ReplyStepLimit { get; set; } = 24; // Override only in the truncation regression fixture.

        private sealed record PairedReplyJob(int Lane, int Draw, FairBotState Start, AutoEventLog OwnLog,
            FairBotState State, AutoEventLog Log, FairBotState Observer, AutoEventLog ObserverLog);

        // New entities can have different IDs after masking. Choices must refer to
        // the same ordered offers, including when the numeric IDs happen to overlap.
        internal static PlayerTask ObserverTask(PlayerTask task, Controller observer)
        {
            var legal = observer.Options();
            if (task is ChooseTask pick)
            {
                if (task.Controller.Choice == null || observer.Choice == null) return null;
                var from = task.Controller.Choice.Choices.ToArray();
                var to = observer.Choice.Choices.ToArray();
                if (from.Length != to.Length) return null;
                for (int i = 0; i < from.Length; i++)
                    if (task.Controller.Game.IdEntityDic[from[i]].Card.Id != observer.Game.IdEntityDic[to[i]].Card.Id)
                        return null;
                var positions = pick.Choices.Select(id => Array.IndexOf(from, id)).ToArray();
                if (positions.Any(i => i < 0)) return null;
                var ids = positions.Select(i => to[i]).ToArray();
                return legal.OfType<ChooseTask>().SingleOrDefault(t => t.Choices.SequenceEqual(ids));
            }
            var action = BotAction.From(task);
            static bool Same(IPlayable x, IPlayable y) => x == null || y == null ? x == y :
                x.Card.Id == y.Card.Id && x.Controller.PlayerId == y.Controller.PlayerId &&
                x.Zone?.Type == y.Zone?.Type && x.ZonePosition == y.ZonePosition;
            bool Matches(PlayerTask t) => Same(t.Source, task.Source) && Same(t.ActionTarget, task.ActionTarget);
            var exact = legal.FirstOrDefault(t => action.Matches(t) && Matches(t));
            if (exact != null) return exact;
            var mapped = legal.Where(t => t.PlayerTaskType == task.PlayerTaskType && t.ChooseOne == task.ChooseOne &&
                (t as PlayCardTask)?.ZonePosition == (task as PlayCardTask)?.ZonePosition && Matches(t)).Take(2).ToArray();
            return mapped.Length == 1 ? mapped[0] : null;
        }

        // Estimate E[V(after reply)-V(before reply)] in matching worlds. Re-evaluate the
        // sampled turn boundary because materializing hidden cards can change the end phase.
        private double[] ReplyChanges(List<SearchLane> lanes, Dictionary<int, string>[] hands, int turnSeed, Dictionary<int, string> realHand)
        {
            var changes = new double?[lanes.Count, hands.Length];
            var running = new List<PairedReplyJob>();
            var ended = new List<PairedReplyJob>();
            for (int i = 0; i < lanes.Count; i++)
            {
                var lane = lanes[i];
                for (int draw = 0; draw < hands.Length; draw++)
                {
                    AutoEndpoint endpoint;
                    if (lane.Random && search.EvWorlds > 1)
                    {
                        int world = 1 + draw % (search.EvWorlds - 1);
                        endpoint = lane.ReplySamples?.GetValueOrDefault(world);
                        if (endpoint == null) continue;
                        Interlocked.Increment(ref ReplyReplaySamples);
                    }
                    else endpoint = new AutoEndpoint(lane.State, lane.PreEndLog, lane.RootIndex, lane.BeforeEnd, lane.ReplyLog);
                    if (endpoint.State.IsTerminal)
                    {
                        changes[i, draw] = 0; // no reply in this world, including a random lethal
                        continue;
                    }
                    if (endpoint.BeforeEnd == null || endpoint.Log == null || endpoint.ReplyLog == null) continue;
                    Interlocked.Increment(ref ReplyTurns);
                    var log = endpoint.ReplyLog.Clone();
                    var ownLog = endpoint.Log.Clone();
                    var next = SampleReplyEnd(endpoint, log, turnSeed, draw, hands[draw], ownLog);
                    if (next == null) continue;
                    if (realHand != null)
                    {
                        var held = Seat(next.FingerprintGame, 3 - actor).HandZone.Where(card => realHand.ContainsKey(card.Id)).ToArray();
                        int right = held.Count(card => card.Card.Id == realHand[card.Id]);
                        if (search.ReplyHands == "true" && right < held.Length && Interlocked.Increment(ref replyOther) <= 8)
                            Console.Error.WriteLine($"reply hand differs: {right}/{held.Length}");
                        ReplyHandCards.AddOrUpdate(search.ReplyHands, (held.Length, right), (_, sum) => (sum.Cards + held.Length, sum.Real + right));
                    }
                    if (next.IsTerminal || next.CurrentPlayerId == actor)
                    {
                        changes[i, draw] = 0;
                        continue;
                    }
                    var reply = TryReply("view", () => next.ForReply(keepDeckOrder: true));
                    if (reply == null) continue;
                    var observer = search.ReplyOwnView ? TryReply("observer", next.StartReplyObserver) : null;
                    if (search.ReplyOwnView && observer == null) { Interlocked.Increment(ref ReplyViewLost); continue; }
                    running.Add(new(i, draw, next, ownLog, reply, log, observer, observer == null ? null : ownLog.Clone()));
                }
            }
            for (int step = 0; running.Count > 0; step++)
            {
                if (step >= ReplyStepLimit)
                {
                    Interlocked.Add(ref ReplyCapped, running.Count);
                    break; // unfinished hands must never be scored as an end of turn
                }
                var ask = new List<(PairedReplyJob Job, PlayerTask[] Tasks, PolicyInput Input)>();
                var moves = new List<(PairedReplyJob Job, PlayerTask Task)>();
                foreach (var job in running)
                {
                    var tasks = TryReply("legal", () => AutoSearchTasks(job.State, search.PlacementRule));
                    if (tasks == null || tasks.Length == 0) continue;
                    if (tasks.Length == 1) moves.Add((job, tasks[0]));
                    else
                    {
                        var input = TryReply("input", () => SampleSimulationPolicy(job.State, job.Log, tasks, reply: true));
                        if (input != null) ask.Add((job, tasks, input));
                    }
                }
                if (ask.Count > 0)
                {
                    var answers = model.EvaluateSteps(ask.Select(a => a.Input.State).ToArray(), ask.Select(a => a.Input.Events).ToArray(),
                        ask.Select(a => a.Input.Actions).ToArray());
                    for (int i = 0; i < ask.Count; i++)
                        moves.Add((ask[i].Job, ask[i].Tasks[V7Select(CollapseSlots(ask[i].Input.Actions, answers[i].PolicyLogits), 0, random)]));
                }
                running = [];
                foreach (var (job, task) in moves)
                {
                    var next = TryReply("move", () =>
                    {
                        var played = job.Log.Before(job.State.FingerprintGame, task);
                        var result = job.State.Apply(BotAction.From(task));
                        job.Log.After(result.FingerprintGame, played);
                        return result;
                    });
                    if (next == null) continue;
                    FairBotState observed = null;
                    if (job.Observer != null)
                    {
                        observed = TryReply("observe", () =>
                        {
                            var game = job.Observer.FingerprintGame;
                            var local = ObserverTask(task, game.CurrentPlayer);
                            if (local == null) return null;
                            var ev = job.ObserverLog.Before(game, local);
                            var result = job.Observer.ObserveReply(BotAction.From(local));
                            job.ObserverLog.After(result.FingerprintGame, ev);
                            if (result.IsTerminal != next.IsTerminal || result.CurrentPlayerId != next.CurrentPlayerId ||
                                result.FingerprintGame.Turn != next.FingerprintGame.Turn) return null;
                            return result;
                        });
                        if (observed == null) { Interlocked.Increment(ref ReplyViewLost); continue; }
                    }
                    var advanced = job with { State = next, Observer = observed };
                    if (next.IsTerminal || next.CurrentPlayerId == actor) ended.Add(advanced);
                    else if (task.PlayerTaskType != PlayerTaskType.END_TURN) running.Add(advanced);
                }
            }
            if (ended.Count > 0)
            {
                var samples = new List<AutoState>();
                var histories = new List<AutoEvent[]>();
                var pairs = new List<(PairedReplyJob Job, int Start, int End)>();
                foreach (var job in ended)
                {
                    var start = TryReply("baseline", () => SimulationSample(job.Start, job.OwnLog, out _, needPointers: false));
                    if (start == null) continue;
                    var finish = job.State.IsTerminal ? null : TryReply("endpoint", () =>
                        SimulationSample(job.Observer ?? job.State, job.ObserverLog ?? job.Log, out _,
                            reply: job.Observer == null, needPointers: false));
                    if (!job.State.IsTerminal && finish == null) continue;
                    int index = samples.Count;
                    samples.Add(start);
                    histories.Add(job.OwnLog.Recent());
                    if (finish != null)
                    {
                        samples.Add(finish);
                        histories.Add((job.ObserverLog ?? job.Log).Recent());
                    }
                    pairs.Add((job, index, finish == null ? -1 : index + 1));
                }
                if (samples.Count > 0)
                {
                    var values = model.EvaluateValues(samples.ToArray(), histories.ToArray());
                    foreach (var (job, start, end) in pairs)
                    {
                        double after = end < 0 ? 1 - ScoreToProb(V7TerminalScore(job.State, 1_000_000))
                            : job.Observer != null ? ScoreToProb(values[end]) : 1 - ScoreToProb(values[end]);
                        if (end >= 0 && job.Observer != null) Interlocked.Increment(ref ReplyOwnValues);
                        changes[job.Lane, job.Draw] = after - ScoreToProb(values[start]);
                    }
                }
            }
            var mean = CommonReplyChanges(changes, out int count);
            Interlocked.Add(ref ReplyPairedDraws, count);
            Interlocked.Add(ref ReplyDroppedDraws, hands.Length - count);
            if (count == 0) Interlocked.Increment(ref ReplyFallbacks);
            return mean;
        }
    }

    internal static long ReplyPairedDraws, ReplyDroppedDraws, ReplyFallbacks, ReplyReplaySamples, ReplyCapped, ReplyOwnValues, ReplyViewLost;

    private static double[] CommonReplyChanges(double?[,] changes, out int count)
    {
        var sums = new double[changes.GetLength(0)];
        count = 0;
        for (int draw = 0; draw < changes.GetLength(1); draw++)
        {
            bool valid = true;
            for (int i = 0; i < sums.Length; i++)
                if (changes[i,draw] is not double value || !double.IsFinite(value)) { valid = false; break; }
            if (!valid) continue;
            count++;
            for (int i = 0; i < sums.Length; i++) sums[i] += changes[i,draw].Value;
        }
        if (count == 0) return null;
        for (int i = 0; i < sums.Length; i++) sums[i] /= count;
        return sums;
    }
}
