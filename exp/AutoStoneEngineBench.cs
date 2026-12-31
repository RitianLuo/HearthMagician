using System.Diagnostics;
using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

// Local sampling benchmarks without a GPU.
//
//   autostone-engine-bench decks=PATH [first=N] [seeds=N] [workers=N] [check=0|1]
//       Layer A: the engine alone. Uniformly random legal actions from a per-game seeded RNG, no trace, no encoding.
//       check=1 also hashes every legal list (FullPrint), so two builds can be compared decision by decision.
//
//   autostone-rollout ... model=mock[:LAYOUT[:hand]]
//       Layer B: PPO's own rollout path with AutoMockEvaluator instead of the GPU client: facts, filtering, encoding,
//       trace, replay and JSON output all run, only the network is replaced by deterministic pseudo-logits.
internal static partial class TurnValueExperiment
{
    /// <summary>Deterministic stand-in for the network: logits from a stable hash of each action, value 0. Same input,
    /// same output, so a rollout file is reproducible and can be compared across engine builds.</summary>
    internal sealed class AutoMockEvaluator : IAutoStoneEvaluator, IDisposable
    {
        public AutoMockEvaluator(int layout, bool handTokens, bool bindProcess = true)
        {
            if (layout != 0 && bindProcess) BindAutoFeatureLayout(layout);
            FeatureLayout = layout;
            UsesHandTokens = handTokens;
        }

        public bool UsesHandTokens { get; }
        public bool NeedsEventHistory => false;
        public int FeatureLayout { get; }

        public static AutoMockEvaluator Parse(string spec, bool bindProcess = true)
        {
            var parts = spec.Split(':');
            int layout = parts.Length > 1 ? int.Parse(parts[1]) : AutoLatestFeatureLayout;
            return new AutoMockEvaluator(layout, parts.Length > 2 && parts[2] == "hand", bindProcess);
        }

        public (float ValueLogit, float[] PolicyLogits) EvaluateStep(AutoState state, AutoEvent[] events, AutoAction[] actions) =>
            (0, Array.ConvertAll(actions, Logit));

        private static float Logit(AutoAction a)
        {
            uint h = 2166136261;
            void Mix(int v) => h = (h ^ (uint)v) * 16777619;
            Mix(a.ActionType); Mix(a.SourceTokenIdx); Mix(a.TargetTokenIdx); Mix(a.Position); Mix(a.ChooseOne);
            foreach (char c in a.SourceCardId ?? "") Mix(c);
            foreach (char c in a.TargetCardId ?? "") Mix(c);
            return (h % 1000) / 250f - 2f;
        }

        public (float ValueLogit, float[] PolicyLogits)[] EvaluateSteps(AutoState[] states, AutoEvent[][] events,
            AutoAction[][] actions) => actions.Select((set, i) => EvaluateStep(states[i], events[i], set)).ToArray();

        public float[] EvaluateValues(AutoState[] states, AutoEvent[][] histories) => new float[states.Length];

        public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask) => [];

        public void Dispose() { }
    }

    private static IAutoStoneEvaluator AutoRolloutModel(string spec) =>
        spec.StartsWith("mock", StringComparison.Ordinal) ? AutoMockEvaluator.Parse(spec) : new AutoStoneGpuClient(spec);

    // One entry of opp_model. Like the GPU client's, a fake opponent's layout does not bind the process.
    private static IAutoStoneEvaluator AutoOpponentModel(string spec) =>
        spec.StartsWith("mock", StringComparison.Ordinal) ? AutoMockEvaluator.Parse(spec, bindProcess: false)
            : new AutoStoneGpuClient(spec) { BindProcessLayout = false };

    public static int AutoStoneEngineBench(string[] args)
    {
        var options = V7Options(args);
        bool check = options.GetValueOrDefault("check", "0") == "1";
        var run = new AutoRun(options, seeds: 64);
        long games = 0, decisions = 0, errors = 0;
        ulong checksum = 0;
        int gen0 = GC.CollectionCount(0), gen1 = GC.CollectionCount(1), gen2 = GC.CollectionCount(2);
        long allocated = GC.GetTotalAllocatedBytes(precise: true);
        var timer = Stopwatch.StartNew();
        var cpu = Process.GetCurrentProcess().TotalProcessorTime;
        run.Play(1, (index, seed, seat, _, primary, opponent) =>
        {
            var random = new Random(Salt(seed, seat, 4242));
            uint hash = 2166136261;
            void Mix(uint v) => hash = (hash ^ v) * 16777619;
            int step = 0;
            try
            {
                var live = CreateGame(primary, opponent, seat, seed, run.Meta);
                for (; live.State != State.COMPLETE; step++)
                {
                    var legal = Legal(live, step);
                    int chosen = random.Next(legal.Count);
                    Mix((uint)legal.Count);
                    Mix((uint)chosen);
                    if (check) Mix(AutoLegalHash(legal));
                    Apply(live, legal[chosen]);
                }
                Mix((uint)Winner(live));
                Mix((uint)live.Turn);
                Interlocked.Increment(ref games);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Interlocked.Increment(ref errors);
                Mix(0xDEAD);
                Console.Error.WriteLine($"seed {seed} seat {seat}: {error.GetType().Name}: {error.Message}");
            }
            Interlocked.Add(ref decisions, step);
            // Order-free combination of per-game hashes: same games, same checksum, whatever the thread schedule.
            ulong mixed = unchecked(((ulong)hash * 0x9E3779B97F4A7C15UL) ^ (ulong)index);
            lock (run) checksum = unchecked(checksum + mixed);
        });
        double seconds = timer.Elapsed.TotalSeconds;
        double cpuSeconds = (Process.GetCurrentProcess().TotalProcessorTime - cpu).TotalSeconds;
        long bytes = GC.GetTotalAllocatedBytes(precise: true) - allocated;
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            mode = "engine", games, errors, decisions, workers = run.Workers, seconds = Math.Round(seconds, 3),
            cpu_seconds = Math.Round(cpuSeconds, 3),
            games_per_sec = Math.Round(games / seconds, 2), decisions_per_sec = Math.Round(decisions / seconds, 1),
            cpu_ms_per_decision = Math.Round(cpuSeconds * 1000 / Math.Max(1, decisions), 4),
            kb_alloc_per_decision = Math.Round(bytes / 1024.0 / Math.Max(1, decisions), 2),
            gc = new { gen0 = GC.CollectionCount(0) - gen0, gen1 = GC.CollectionCount(1) - gen1, gen2 = GC.CollectionCount(2) - gen2 },
            checksum = checksum.ToString("x16"), check,
        }));
        return errors == 0 ? 0 : 1;
    }
}
