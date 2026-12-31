using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

// autostone-mulligan-verify decks=PATH [first=N] [seeds=N] [workers=N] [show=1] [model=gpu:HOST:PORT/SLOT]
// model: also report how much the model's own keep / replace choices move with the leaked information.
// Both players mulligan at the same time in Hearthstone, but the engine asks one after the other. The later one must not
// see what the earlier one did: its whole input has to be the same whether the other side kept or replaced its cards.
// Afterwards both sides must see which cards were kept (the control: the check can tell the two cases apart).
internal static partial class TurnValueExperiment
{
    /// <summary>A real model whose replace probabilities are written down.</summary>
    private sealed class MulliganProbe(IAutoStoneEvaluator inner) : IAutoStoneEvaluator
    {
        public readonly List<double> Replace = [];
        public bool UsesHandTokens => inner.UsesHandTokens;
        public bool NeedsEventHistory => inner.NeedsEventHistory;
        public int FeatureLayout => inner.FeatureLayout;
        public (float ValueLogit, float[] PolicyLogits) EvaluateStep(AutoState state, AutoEvent[] events, AutoAction[] legal)
        {
            var result = inner.EvaluateStep(state, events, legal);
            Replace.Add(1 / (1 + Math.Exp(result.PolicyLogits[0] - result.PolicyLogits[1])));
            return result;
        }
        public (float ValueLogit, float[] PolicyLogits)[] EvaluateSteps(AutoState[] states, AutoEvent[][] events, AutoAction[][] legal) =>
            inner.EvaluateSteps(states, events, legal);
        public float[] EvaluateValues(AutoState[] states, AutoEvent[][] histories) => inner.EvaluateValues(states, histories);
        public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask) =>
            inner.ChooseMulligan(offered, hasCoin, deckCardIds, ownClass, oppClass, seed, drawsPerMask);
    }

    public static int AutoStoneMulliganVerify(string[] args)
    {
        var options = V7Options(args);
        var run = new AutoRun(options, seeds: 24);
        var search = AutoSearch(new Dictionary<string, string> { ["rollout_k"] = "1", ["mull_mode"] = "policy", ["placement_rule"] = "1", ["quest_keep"] = "v2" }, duel: true);
        int notDealt = 0, games = 0, compared = 0, leaks = 0, controls = 0, visible = 0;
        var gate = new object();
        using var client = options.TryGetValue("model", out var spec) ? new AutoStoneGpuClient(spec) : null;
        int decided = 0, keepChanged = 0, laterFirst = 0; double shift = 0, shiftMax = 0, replaceKept = 0, replaceReplaced = 0;
        run.Play(1, (index, seed, seat, _, primary, opponent) =>
        {
            var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
            // The input at the later mulligan and at the first decision, after the earlier player kept all, none or one card.
            string dealt = null, masked = null;
            string[] later = new string[3], first = new string[3], keepSets = new string[3];
            var probs = new double[3]; bool onPlay = false;
            for (int variant = 0; variant < 3; variant++)
            {
                var trace = new AutoMatchTrace(seed, deck1, deck2, run.Brain, captureOpening: false, privileged: false) { UsesHandTokens = true };
                var seats = new AutoStoneSeatPolicy[3];
                foreach (int s in new[] { 1, 2 })
                    seats[s] = new AutoStoneSeatPolicy(new StateHashEvaluator(), seed, s, s == 1 ? deck1 : deck2, 0, 0, search, trace, group: 0, 16, null);
                var live = CreateGame(primary, opponent, seat, seed, run.Meta);
                int laterSeat = 0;
                for (int step = 0; step < 3; step++)
                {
                    var legal = Legal(live, step);
                    trace.BeforeDecision(live);
                    int actor = legal[0].Controller.PlayerId;
                    PlayerTask task;
                    StateHashEvaluator.Seen = [];
                    // The opposing hand (without the Coin) before anyone answers, as the later player would see it.
                    string Hand(int viewer) => JsonSerializer.Serialize(PublicHandTokens(live, Seat(live, viewer), trace.OpeningInfo).Take(3).ToArray(), AutoJson);
                    if (step == 0) dealt = Hand(3 - actor);
                    if (live.Step == Step.BEGIN_MULLIGAN && step == 0)
                    {
                        var keeps = legal.OfType<ChooseTask>().OrderBy(t => t.Choices.Count).ToArray();
                        task = variant == 0 ? keeps[^1] : variant == 1 ? keeps[0] : keeps[1];
                    }
                    else if (live.Step == Step.BEGIN_MULLIGAN)
                    {
                        laterSeat = actor;
                        masked = Hand(actor);
                        if (masked != dealt) lock (gate) notDealt++;
                        seats[actor].Choose(live, legal, false);
                        later[variant] = StateHashEvaluator.Seen.FirstOrDefault();
                        task = legal.OfType<ChooseTask>().OrderBy(t => t.Choices.Count).Last();
                        onPlay = live.FirstPlayer.PlayerId == actor;
                        if (client != null)
                        {
                            var probe = new MulliganProbe(client);
                            var real = new AutoStoneSeatPolicy(probe, seed, actor, actor == 1 ? deck1 : deck2, 0, 0, search, trace, group: 0, 16, null);
                            keepSets[variant] = string.Join(",", ((ChooseTask)real.Choose(live, legal, false)).Choices);
                            probs[variant] = probe.Replace.Count == 0 ? double.NaN : probe.Replace[0];
                        }
                    }
                    else
                    {
                        // What the later player reads about the opposing hand once both are done.
                        var ctrl = Seat(live, laterSeat);
                        first[variant] = JsonSerializer.Serialize(PublicHandTokens(live, ctrl, trace.OpeningInfo).ToArray(), AutoJson);
                        break;
                    }
                    StateHashEvaluator.Seen = null;
                    trace.BeforeTask(live, legal, task, false);
                    Apply(live, task);
                    trace.AfterTask(live);
                }
            }
            lock (gate)
            {
                games++;
                if (onPlay) laterFirst++;
                if (client != null && !double.IsNaN(probs[0]))
                {
                    decided++;
                    if (keepSets[0] != keepSets[1]) keepChanged++;
                    double d = Math.Abs(probs[0] - probs[1]); shift += d; shiftMax = Math.Max(shiftMax, d);
                    replaceKept += probs[0]; replaceReplaced += probs[1];
                }
                for (int v = 1; v < 3; v++)
                {
                    if (first[0] != first[v]) visible++;
                    controls++;
                    if (later[0] == null) continue;  // only quests in hand: nothing to decide
                    compared++;
                    if (later[0] == later[v]) continue;
                    if (leaks++ < 6) Console.WriteLine($"LEAK seed {seed} {primary.Label} vs {opponent.Label} seat {seat}: {FirstDifference(later[0], later[v])}");
                }
                if (games == 1 && options.GetValueOrDefault("show") == "1")
                    foreach (var text in later)
                        Console.WriteLine(string.Join("\n", JsonDocument.Parse(text).RootElement.GetProperty("Tokens").EnumerateArray()
                            .Where(t => t.GetRawText().Contains("__PUBLIC_OPP_HAND__")).Select(t => t.GetRawText()[..Math.Min(170, t.GetRawText().Length)])) + "\n");
            }
        });
        Console.WriteLine(JsonSerializer.Serialize(new { games, compared, leaks, notDealt, afterwardsVisible = visible, controls, laterPlayerGoesFirst = laterFirst,
            decided, keepSetChanged = keepChanged, meanShift = shift / Math.Max(1, decided), shiftMax,
            meanReplaceIfTheyKept = replaceKept / Math.Max(1, decided), meanReplaceIfTheyReplaced = replaceReplaced / Math.Max(1, decided) }));
        return leaks == 0 && notDealt == 0 && compared > 0 && visible == controls ? 0 : 1;
    }
}
