using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

// Labels for the value head from real results: several ways to play the same turn, each finished many times.
// The value head only ever saw one result per game, which says little about two lines of one turn that differ by a point.
internal static partial class TurnValueExperiment
{
    private sealed record ValueLine(AutoEot Eot, AutoEvent[] Events, double[] Wins, int Line = 0);

    /// <summary>Options: model, out, first, seeds, workers, decks, infer_decks, placement_rule; share: how many of the decisions of
    /// self-play games become positions; lines: ways to end the turn (the first follows the policy, the others are drawn at
    /// line_temp in the same world, equal end positions count once); replicates: games per line, both decks shuffled, the policy
    /// plays both sides. The end positions are encoded like the EotSamples of training games.</summary>
    public static int AutoStoneValuePairs(string[] args)
    {
        var options = V7Options(args);
        double share = V7Double(options, "share", 0.05), temp = V7Double(options, "temp", 1), lineTemp = V7Double(options, "line_temp", 1.5);
        int lines = V7Int(options, "lines", 5), replicates = V7Int(options, "replicates", 16);
        // arms=CAP_106,CAP_104 with=CAP_107t: instead of several lines, one position per seat and game whose own board holds a `with`
        // gets every card of arms and the variants differ in which of them are silenced (line k: card i works when bit i of k is set).
        // after=1: silenced only after the end of the turn, all variants from the same end position (Eot shows every card working).
        var arms = options.GetValueOrDefault("arms", "").Split(',', StringSplitOptions.RemoveEmptyEntries);
        bool after = V7Int(options, "after", 0) != 0;
        string with = options.GetValueOrDefault("with", "");
        var armed = new HashSet<(int, int)>();
        if (arms.Length > 0) lines = 1 << arms.Length;
        if (!(share > 0 && share <= 1) || lines < 2 || replicates < 2 || !(temp >= 0) || !(lineTemp > 0))
            throw new ArgumentException("Expected share in (0, 1], lines >= 2, replicates >= 2, temp >= 0, line_temp > 0.");
        var play = AutoSearch(new Dictionary<string, string> { ["rollout_k"] = "1", ["mull_mode"] = "policy",
            ["placement_rule"] = options.GetValueOrDefault("placement_rule", "4"), ["quest_keep"] = options.GetValueOrDefault("quest_keep", "v2") });
        var run = new AutoRun(options, seeds: 1);
        using var model = new AutoStoneGpuClient(V7Required(options, "model"));
        var policies = new CfPolicies(model, model, play, play, 0, 0, 1, Self: true);
        using var output = V7Output(V7Required(options, "out"));
        object gate = new();
        int games = 0, errors = 0, positions = 0, ends = 0, single = 0, playouts = 0, lost = 0;
        run.Play(1, (_, seed, seat, _, primary, opponent) =>
        {
            if (seat == 2) return;
            try
            {
                var trace = new AutoMatchTrace(seed, primary, opponent, run.Brain, captureOpening: false, privileged: false)
                    { UsesHandTokens = model.UsesHandTokens };
                ImportedDeck[] decks = [null, primary, opponent];
                AutoStoneSeatPolicy[] seats = [null, new(model, seed, 1, primary, temp, 0, play, trace, 0, 1), new(model, seed, 2, opponent, temp, 0, play, trace, 0, 1)];
                var random = new Random(Salt(seed, 0, 6151));
                var game = CreateGame(primary, opponent, 1, seed, run.Meta);
                for (int step = 0; game.State != State.COMPLETE; step++)
                {
                    var legal = Legal(game, step);
                    trace.BeforeDecision(game);
                    int actor = legal[0].Controller.PlayerId;
                    if (game.Step != Step.BEGIN_MULLIGAN && actor == game.CurrentPlayer.PlayerId && legal[0].Controller.Choice == null &&
                        legal.Count > 2 && random.NextDouble() < share && (arms.Length == 0 || Arm(game, seed, actor)))
                        Position(game, trace, step, seed, actor, decks);
                    var task = seats[actor].Choose(game, legal, false);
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
        Console.WriteLine(JsonSerializer.Serialize(new { games, errors, positions, lines = ends, single, playouts, lost }));
        return games > 0 ? 0 : 1;

        bool Arm(Game game, int seed, int actor)
        {
            var board = game.CurrentPlayer.BoardZone;
            if (board.Count + arms.Length > 7 || !board.Any(m => m.Card.Id == with) || board.Any(m => arms.Contains(m.Card.Id))) return false;
            lock (gate) return armed.Add((seed, actor));
        }

        void Position(Game live, AutoMatchTrace history, int step, int seed, int actor, ImportedDeck[] decks)
        {
            var world = live.CloneExact(history: true);
            world.Reseed(Salt(seed, actor, step, 77));
            world.Player1.DeckZone.Shuffle();
            world.Player2.DeckZone.Shuffle();
            var seen = new HashSet<string>(StringComparer.Ordinal);
            var found = new List<ValueLine>();
            for (int k = 0; k < lines; k++)
            {
                var (game, trace) = (world.CloneExact(history: true), history.ForkReplay());
                trace.KeepEot = true;
                for (int i = 0; i < arms.Length; i++)
                {
                    var minion = (Minion)Entity.FromCard(game.CurrentPlayer, Cards.FromId(arms[i]));
                    Generic.SummonBlock(game, minion, game.CurrentPlayer.BoardZone.Count, minion);
                    if (!after && (k >> i & 1) == 0) minion.Silence();
                }
                if (arms.Length > 0) game.AuraUpdate();
                int branch = Salt(seed, actor, step, 1000 + (after ? 0 : k));
                var own = new AutoStoneSeatPolicy(model, branch, actor, decks[actor], k == 0 || arms.Length > 0 ? 0 : lineTemp, 0, play, trace, 0, 1);
                int used = PlayCfGame(game, trace, branch, actor, decks[actor], decks[3 - actor], run.Meta, run.Brain, policies, step,
                    (g, l, _) => own.Choose(g, l, false), otherRecordPolicy: false, stop: g => trace.EotSamples.Count > 0);
                if (game.State == State.COMPLETE || !seen.Add(ComboStateKey(game, actor)) && arms.Length == 0) continue;
                var eot = trace.EotSamples.Single();
                if (eot.Seat != actor) throw new InvalidOperationException($"End of turn of seat {eot.Seat}, expected {actor}.");
                if (after)
                {
                    var side = game.Player1.PlayerId == actor ? game.Player1 : game.Player2;
                    for (int i = 0; i < arms.Length; i++)
                        foreach (var minion in side.BoardZone.Where(m => (k >> i & 1) == 0 && m.Card.Id == arms[i]).ToArray()) minion.Silence();
                    game.AuraUpdate();
                }
                var wins = new double[replicates];
                for (int r = 0; r < replicates; r++)
                {
                    // The same shuffles and random numbers for every line of the position.
                    try { wins[r] = Finish(game, trace, step + used, Salt(seed, actor, step, 100 + r), actor, decks); Interlocked.Increment(ref playouts); }
                    catch (Exception error) when (error is not OutOfMemoryException)
                    {
                        wins[r] = -1;
                        if (Interlocked.Increment(ref lost) <= 5) Console.Error.WriteLine($"seed {seed} step {step} line {k}: {error}");
                    }
                }
                found.Add(new(eot, trace.Log(actor).All(), wins, k));
            }
            if (found.Count < 2) { Interlocked.Increment(ref single); return; }
            Interlocked.Increment(ref positions);
            Interlocked.Add(ref ends, found.Count);
            lock (gate) AutoWrite(output, new { Seed = seed, Seat = actor, live.Turn, Step = step, Primary = decks[actor].Label,
                Opponent = decks[3 - actor].Label, FeatureLayout = AutoFeatureLayout, Lines = found });
        }

        double Finish(Game end, AutoMatchTrace history, int step, int branch, int actor, ImportedDeck[] decks)
        {
            var (game, trace) = (end.CloneExact(history: true), history.ForkReplay());
            game.Reseed(branch);
            game.Player1.DeckZone.Shuffle();
            game.Player2.DeckZone.Shuffle();
            var self = policies.Create(branch, actor, decks[actor], trace, learner: true);
            PlayCfGame(game, trace, branch, actor, decks[actor], decks[3 - actor], run.Meta, run.Brain, policies, step,
                (g, l, _) => self.Choose(g, l, false), otherRecordPolicy: false);
            int winner = Winner(game);
            return winner == 0 ? 0.5 : winner == actor ? 1 : 0;
        }
    }
}
