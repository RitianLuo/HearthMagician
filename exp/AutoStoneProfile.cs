using System.Diagnostics;
using System.Text.Json;

// Sampling profile counters. Off unless AUTOSTONE_PROFILE names an output prefix;
// then each process adds wall-clock ticks into these process-wide counters and writes <prefix>.<pid>.json on exit
// of autostone-rollout. When off, every hook is one static readonly bool test and nothing else.
internal static class AutoStoneProfile
{
    private static readonly string OutputPrefix = Environment.GetEnvironmentVariable("AUTOSTONE_PROFILE");
    public static readonly bool On = !string.IsNullOrEmpty(OutputPrefix);
    private static long firstGameUtcTicks;

    public static void FirstGame()
    {
        if (On && Volatile.Read(ref firstGameUtcTicks) == 0)
            Interlocked.CompareExchange(ref firstGameUtcTicks, DateTime.UtcNow.Ticks, 0);
    }

    // Wall-clock ticks summed over game threads.
    public static long GameTicks, Games;
    public static long DecisionTicks, Decisions;     // AutoStoneSeatPolicy.Choose after the mulligan
    public static long FactsFilterTicks;             // facts + legal-action filter inside Choose
    public static long EncodeTicks;                  // EvaluateRoot: history, EncodeAutoState, action descriptions
    public static long SerializeTicks;               // request body written into the frame (all RPC kinds)
    public static long RpcTicks;                     // socket write until the whole response is read (all RPC kinds)
    public static long ParseTicks;                   // EvaluateStep response parse
    public static long MulliganTicks, Mulligans;     // ChooseMulligan, its RPCs included
    // AutoPlayMatch (direct engine path) and the rollout writer.
    public static long LegalTicks, ApplyTicks, TraceDecisionTicks, EndTurnTicks, TraceBeforeTicks, TraceAfterTicks, WriteTicks, Gc0, Gc1, Gc2, AllocBytes;
    public static long Rpcs, RpcRows, BytesSent, BytesReceived;
    public static readonly long[] RpcsByOpcode = new long[8], RpcTicksByOpcode = new long[8],
        SerializeTicksByOpcode = new long[8];

    public static long Stamp() => On ? Stopwatch.GetTimestamp() : 0;

    public static void Add(ref long field, long started)
    {
        if (On) Interlocked.Add(ref field, Stopwatch.GetTimestamp() - started);
    }

    public static void Count(ref long field, long amount = 1)
    {
        if (On) Interlocked.Add(ref field, amount);
    }

    // frame = 4-byte length, then opcode, slot, ushort row count (see autostone_gpu_server REQUEST_HEADER).
    public static void Rpc(byte[] frame, int length, int received, long encodeStarted, long sendStarted)
    {
        if (!On) return;
        long now = Stopwatch.GetTimestamp();
        Interlocked.Add(ref SerializeTicks, sendStarted - encodeStarted);
        Interlocked.Add(ref RpcTicks, now - sendStarted);
        Interlocked.Increment(ref Rpcs);
        Interlocked.Add(ref BytesSent, length);
        Interlocked.Add(ref BytesReceived, received + sizeof(uint));
        if (length < 8) return;
        byte opcode = frame[4];
        int count = frame[6] | frame[7] << 8;
        int op = Math.Min((int)opcode, RpcsByOpcode.Length - 1);
        Interlocked.Increment(ref RpcsByOpcode[op]);
        Interlocked.Add(ref RpcTicksByOpcode[op], now - sendStarted);
        Interlocked.Add(ref SerializeTicksByOpcode[op], sendStarted - encodeStarted);
        long rows = opcode switch { 0 => 0, 1 => 1, 4 or 5 => count + 1, _ => count };
        Interlocked.Add(ref RpcRows, rows);
    }

    public static void Write(string mode)
    {
        if (!On) return;
        static double Ms(long ticks) => 1000.0 * ticks / Stopwatch.Frequency;
        using var process = Process.GetCurrentProcess();
        var report = new
        {
            mode,
            pid = Environment.ProcessId,
            process_wall_ms = (DateTime.Now - process.StartTime).TotalMilliseconds,
            startup_to_first_game_ms = firstGameUtcTicks == 0 ? (double?)null :
                TimeSpan.FromTicks(firstGameUtcTicks - process.StartTime.ToUniversalTime().Ticks).TotalMilliseconds,
            // Cumulative over threads and includes JIT during games. Do not add to startup wall time.
            jit_total_ms = System.Runtime.JitInfo.GetCompilationTime().TotalMilliseconds,
            process_cpu_ms = process.TotalProcessorTime.TotalMilliseconds,
            games = Games,
            game_ms = Ms(GameTicks),
            decisions = Decisions,
            decision_ms = Ms(DecisionTicks),
            facts_filter_ms = Ms(FactsFilterTicks),
            encode_ms = Ms(EncodeTicks),
            serialize_ms = Ms(SerializeTicks),
            rpc_ms = Ms(RpcTicks),
            parse_ms = Ms(ParseTicks),
            legal_ms = Ms(LegalTicks),
            apply_ms = Ms(ApplyTicks),
            trace_decision_ms = Ms(TraceDecisionTicks),
            end_turn_ms = Ms(EndTurnTicks),
            trace_before_ms = Ms(TraceBeforeTicks),
            trace_after_ms = Ms(TraceAfterTicks),
            write_ms = Ms(WriteTicks),
            gc = new[] { GC.CollectionCount(0), GC.CollectionCount(1), GC.CollectionCount(2) },
            alloc_mb = GC.GetTotalAllocatedBytes(precise: true) / 1048576.0,
            gc_pause_ms = GC.GetTotalPauseDuration().TotalMilliseconds,
            mulligans = Mulligans,
            mulligan_ms = Ms(MulliganTicks),
            rpcs = Rpcs,
            rpc_rows = RpcRows,
            bytes_sent = BytesSent,
            bytes_received = BytesReceived,
            rpcs_by_opcode = RpcsByOpcode,
            rpc_ms_by_opcode = Array.ConvertAll(RpcTicksByOpcode, Ms),
            serialize_ms_by_opcode = Array.ConvertAll(SerializeTicksByOpcode, Ms),
        };
        File.WriteAllText($"{OutputPrefix}.{Environment.ProcessId}.json", JsonSerializer.Serialize(report));
    }
}
