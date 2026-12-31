using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using SabberStoneCore.Model;

// Rollout watchdog. A game that runs past max_steps decisions or max_turns turns is dropped (counted in errors and
// limit_games) and written to stuck-<out file name> with its replay record, so autostone-replay-check can rerun it without the
// model. A decision step that takes longer than step_timeout_s (an engine loop or a deadlock: the thread cannot be
// stopped) is written the same way. Once every running game is stuck and no game finished for two checks, the shard prints
// its summary (stuck games and games queued behind them on the stuck threads count as errors) and exits, instead of
// holding the rollout until the trainer's deadline.
internal static partial class TurnValueExperiment
{
    private sealed class AutoGameLimitException(string message) : Exception(message);

    private sealed class AutoWatchdog : IDisposable
    {
        public sealed class Slot
        {
            public int Seed, Seat, Group;
            public volatile int Step, Turn;
            public long StepStarted;
            public volatile bool Hung;
            public Func<string, string> Dump;
        }

        [ThreadStatic] private static Slot current;
        private static int maxSteps = int.MaxValue, maxTurns = int.MaxValue, testHangSeed = int.MinValue;

        private readonly string stuckPath, failedPath;
        private readonly int total;
        private readonly long timeoutTicks;
        private readonly Func<int> finishAbandoned;
        private readonly object sync = new();
        private readonly HashSet<Slot> active = [];
        private readonly Thread thread;
        private volatile bool disposed;
        private int finished, hung, limited, lastFinished = -1, quietChecks;

        public int Limited => Volatile.Read(ref limited);
        public int Hung => Volatile.Read(ref hung);

        public AutoWatchdog(Dictionary<string, string> options, string outPath, int total, Func<int> finishAbandoned)
        {
            maxSteps = V7Int(options, "max_steps", 600);
            maxTurns = V7Int(options, "max_turns", 90);
            double timeout = V7Double(options, "step_timeout_s", 300);
            testHangSeed = V7Int(options, "test_hang_seed", int.MinValue);  // tests only: that seed blocks at decision 5
            if (maxSteps < 1 || maxTurns < 1 || !(timeout > 0))
                throw new ArgumentException("Expected max_steps, max_turns and step_timeout_s > 0.");
            string full = Path.GetFullPath(outPath);
            stuckPath = Path.Combine(Path.GetDirectoryName(full)!, "stuck-" + Path.GetFileName(full));
            failedPath = Path.Combine(Path.GetDirectoryName(full)!, "failed-" + Path.GetFileName(full));
            this.total = total;
            this.finishAbandoned = finishAbandoned;
            timeoutTicks = (long)(timeout * Stopwatch.Frequency);
            thread = new Thread(Watch) { IsBackground = true, Name = "autostone-watchdog" };
            thread.Start();
        }

        // Called before each decision of AutoPlayMatch's direct loop; a no-op on threads without a watched game.
        public static void Step(Game game, int step)
        {
            var slot = current;
            if (slot == null) return;
            if (step >= maxSteps || game.Turn > maxTurns)
                throw new AutoGameLimitException($"game limit: decision {step}, turn {game.Turn} " +
                    $"(max_steps {maxSteps}, max_turns {maxTurns})");
            slot.Step = step;
            slot.Turn = game.Turn;
            Volatile.Write(ref slot.StepStarted, Stopwatch.GetTimestamp());
            if (slot.Seed == testHangSeed && step == 5) Thread.Sleep(Timeout.Infinite);
        }

        public Slot Begin(int seed, int seat, int group)
        {
            var slot = new Slot { Seed = seed, Seat = seat, Group = group, StepStarted = Stopwatch.GetTimestamp() };
            lock (sync) active.Add(slot);
            current = slot;
            return slot;
        }

        public void Failed(Slot slot, Exception error)
        {
            bool limit = error is AutoGameLimitException;
            if (limit) Interlocked.Increment(ref limited);
            // Keep partial replays outside the training shard. A diagnostics failure
            // must not replace the original exception or abort the remaining games.
            try { Write(slot, limit ? error.Message : error.ToString(), limit ? stuckPath : failedPath); }
            catch (Exception dump) when (dump is not OutOfMemoryException)
            { Console.Error.WriteLine($"seed {slot.Seed} failure dump unavailable: {dump.Message}"); }
        }

        public void End(Slot slot)
        {
            current = null;
            lock (sync)
            {
                active.Remove(slot);
                finished++;
            }
        }

        private void Write(Slot slot, string reason, string path = null)
        {
            path ??= stuckPath;
            string line;
            try { line = slot.Dump?.Invoke(reason); }
            catch (Exception error) { line = null; Console.Error.WriteLine($"watchdog dump failed: {error.Message}"); }
            line ??= JsonSerializer.Serialize(new { slot.Seed, slot.Seat, GroupId = slot.Group, Reason = reason });
            lock (stuckPath) File.AppendAllText(path, line + "\n");
            Console.Error.WriteLine($"seed {slot.Seed} seat {slot.Seat} group {slot.Group}: {reason} -> {path}");
        }

        private void Watch()
        {
            while (!disposed)
            {
                Thread.Sleep(5000);
                long now = Stopwatch.GetTimestamp();
                Slot[] slots;
                lock (sync) slots = active.ToArray();
                foreach (var slot in slots)
                {
                    long elapsed = now - Volatile.Read(ref slot.StepStarted);
                    if (slot.Hung || elapsed < timeoutTicks) continue;
                    slot.Hung = true;
                    Interlocked.Increment(ref hung);
                    Write(slot, string.Format(CultureInfo.InvariantCulture,
                        "step timeout: decision {0}, turn {1} running {2:F0} s", slot.Step, slot.Turn,
                        elapsed / (double)Stopwatch.Frequency));
                }
                bool onlyStuck;
                lock (sync)
                {
                    onlyStuck = Hung > 0 && active.All(s => s.Hung);
                    quietChecks = onlyStuck && finished == lastFinished ? quietChecks + 1 : 0;
                    lastFinished = finished;
                }
                if (quietChecks >= 2 || (onlyStuck && finished + Hung >= total))
                {
                    Console.Error.Flush();
                    int code = finishAbandoned();
                    Console.Out.Flush();
                    Environment.Exit(code);
                }
            }
        }

        public void Dispose() => disposed = true;
    }
}
