using System.Globalization;
using System.Diagnostics;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

// V2 P0.1/P0.2: deck provenance, replayable rollout records, and hidden-information audits.
//
// A replay record stores the seed, decks and the index of every chosen task in the engine's legal list, plus a hash of
// that list. The engine is deterministic for a fixed seed, so replaying the indices restores every decision point. The
// record is private (the seed fixes every hidden card): training never reads it, only the replayer does.
internal static partial class TurnValueExperiment
{
    private const int AutoReplayVersion = 1;

    private sealed record AutoDeckPool(string Path, string Sha256, ImportedDeck[] Decks, string[] Labels, string[] Skipped)
    {
        public static AutoDeckPool Load(string requested, ExperimentMeta meta, bool strict)
        {
            if (string.IsNullOrWhiteSpace(requested)) throw new ArgumentException("Empty deck path.");
            string path = strict ? requested : V7Path(requested);
            if (strict && !System.IO.Path.IsPathRooted(path))
                throw new ArgumentException($"strict_decks=1 requires an absolute deck path: {requested}");
            if (!File.Exists(path)) throw new FileNotFoundException($"Deck file not found: {requested}", requested);
            path = System.IO.Path.GetFullPath(path);
            byte[] bytes = File.ReadAllBytes(path);
            var list = JsonSerializer.Deserialize<Dictionary<string, string>>(bytes)
                ?? throw new InvalidDataException($"{path}: expected a deck-name to deck-code dictionary.");
            var decks = new List<ImportedDeck>();
            var skipped = new List<string>();
            const string primary = "防战";
            // Keep V7ReadDecks ordering: seed-to-deck pairing depends on it.
            foreach (var (label, code) in list.OrderByDescending(pair => pair.Key == primary))
            {
                try { decks.Add(ImportedDeck.Parse(label, code, meta)); }
                catch (ArgumentException error)
                {
                    skipped.Add(label);
                    Console.Error.WriteLine($"Skipped deck {label}: {error.Message}");
                }
            }
            if (strict && skipped.Count > 0)
                throw new InvalidDataException($"{path}: {skipped.Count} deck(s) failed to import: {string.Join(", ", skipped)}");
            return new AutoDeckPool(path, Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant(), decks.ToArray(),
                decks.Select(d => d.Label).ToArray(), skipped.ToArray());
        }
    }

    private static class AutoProvenance
    {
        private static readonly Lazy<string> engine = new(() => FileHash(typeof(Game).Assembly.Location));
        private static readonly Lazy<string> code = new(() => FileHash(typeof(TurnValueExperiment).Assembly.Location));
        private static readonly Lazy<string> cards = new(() =>
        {
            var text = new StringBuilder();
            foreach (var card in SabberStoneCore.Model.Cards.All.OrderBy(c => c.Id, StringComparer.Ordinal))
                text.Append(card.Id).Append('|').Append(card.Cost).Append('|').Append(card.ATK).Append('|')
                    .Append(card.Health).Append('|').Append((int)card.Type).Append('|').Append(card.Text).Append('\n');
            return Hex(SHA256.HashData(Encoding.UTF8.GetBytes(text.ToString())));
        });

        public static string Engine => engine.Value;
        public static string Code => code.Value;
        public static string Cards => cards.Value;

        private static string FileHash(string path) =>
            string.IsNullOrEmpty(path) || !File.Exists(path) ? "unknown" : Hex(SHA256.HashData(File.ReadAllBytes(path)));

        private static string Hex(byte[] hash) => Convert.ToHexString(hash, 0, 16).ToLowerInvariant();
    }

    private sealed record AutoReplay(int Version, string Patch, string Engine, string Code, string Cards, string Decks,
        string InferDecks, string Model, bool HandTokens, bool HandLabels, bool Privileged, bool RecordOther,
        int[] Choices, uint[] Legal, int PlacementRule = 0,
        // The seed the game was dealt with, where it is not the record's own (AutoRun.DealSeed).
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int? DealSeed = null);

    private sealed class AutoReplayRecorder
    {
        private readonly List<int> choices = [];
        private readonly List<uint> legal = [];

        public void Record(List<PlayerTask> options, PlayerTask task)
        {
            int index = options.IndexOf(task);
            if (index < 0)
            {
                var move = BotAction.From(task);
                index = options.FindIndex(candidate => move.Equals(BotAction.From(candidate)));
            }
            if (index < 0) throw new InvalidOperationException("Replay: the chosen task is absent from the legal list.");
            choices.Add(index);
            legal.Add(AutoLegalHash(options));
        }

        public AutoReplay Build(AutoRun run, string model, string patch, bool handTokens, bool handLabels, bool privileged,
            bool recordOther, int placementRule = 0, int? dealSeed = null) =>
            new(AutoReplayVersion, patch, AutoProvenance.Engine, AutoProvenance.Code, AutoProvenance.Cards, run.Pool.Sha256,
                run.InferencePool.Sha256, model, handTokens, handLabels, privileged, recordOther, choices.ToArray(),
                legal.ToArray(), placementRule, dealSeed);
    }

    // FNV-1a over the engine's own task descriptions. Entity IDs are deterministic within a replayed game.
    private static uint AutoLegalHash(List<PlayerTask> options)
    {
        uint hash = 2166136261;
        foreach (var task in options)
        {
            foreach (char c in task.FullPrint()) hash = (hash ^ c) * 16777619;
            hash = (hash ^ '\n') * 16777619;
        }
        return hash;
    }

    // Source coverage of the public opponent-hand tokens, split by the live record path and everything else (search).
    private static class AutoHandSourceStats
    {
        private const int Columns = 16;
        [ThreadStatic] private static int recording;
        private static readonly long[] counts = new long[2 * Columns];

        public readonly struct Scope : IDisposable
        {
            public void Dispose() => recording--;
        }

        public static Scope Record()
        {
            recording++;
            return new Scope();
        }

        public static void Reset() => Array.Clear(counts);

        public static void Count(int kind, bool hasCreator, bool publicIdentity)
        {
            int row = recording > 0 ? 0 : Columns;
            Interlocked.Increment(ref counts[row]);
            if (publicIdentity) Interlocked.Increment(ref counts[row + 1]);
            if (kind == 4 && !publicIdentity && !hasCreator) Interlocked.Increment(ref counts[row + 2]);
            if (kind is >= 3 and <= 12) Interlocked.Increment(ref counts[row + kind]);
        }

        public static object Snapshot()
        {
            object Bucket(int row)
            {
                long Read(int column) => Interlocked.Read(ref counts[row + column]);
                long tokens = Read(0);
                double Rate(long value) => tokens == 0 ? 0 : Math.Round(value / (double)tokens, 6);
                return new
                {
                    tokens, public_identity = Read(1),
                    unknown_origin = Read(6), unknown_origin_rate = Rate(Read(6)),
                    generated_no_creator = Read(2), generated_no_creator_rate = Rate(Read(2)),
                    opening_resolved = Read(7) + Read(8),
                    kinds = Enumerable.Range(3, 10).ToDictionary(k => k.ToString(), Read),
                };
            }
            return new { record = Bucket(0), search = Bucket(Columns) };
        }
    }

    private static bool AutoIsAssemblyPart(IEntity entity) =>
        entity != null && (entity[AssembleRules.FirstHalf] != 0 || entity[AssembleRules.SecondHalf] != 0);

    private static string AutoDecisionKind(Game game, List<PlayerTask> legal, int learnerSeat)
    {
        if (game.Step == Step.BEGIN_MULLIGAN) return "mulligan";
        var ctrl = legal[0].Controller;
        var offered = ctrl.Choice?.Choices ?? [];
        bool assemble = legal.Any(task => AutoIsAssemblyPart(task.Source)) ||
                        offered.Any(id => game.IdEntityDic.TryGetValue(id, out var entity) && AutoIsAssemblyPart(entity));
        if (ctrl.Choice != null) return assemble ? "assemble_choice" : "discover";
        if (assemble) return "assemble";
        return ctrl.PlayerId == learnerSeat ? "normal" : "reply";
    }

    private static object AutoDecisionExample(Game game, List<PlayerTask> legal, int index, int chosen, string kind,
        int seed, int seat, int group)
    {
        var ctrl = legal[0].Controller;
        var offered = (ctrl.Choice?.Choices ?? []).Select(id =>
            game.IdEntityDic.TryGetValue(id, out var entity) ? entity.Card?.Id ?? "?" : "?").ToArray();
        return new
        {
            seed, seat, group, decision = index, kind, actor = ctrl.PlayerId, turn = game.Turn, chosen,
            chosen_task = legal[chosen].FullPrint(), legal = legal.Select(task => task.FullPrint()).ToArray(),
            choice_type = ctrl.Choice?.ChoiceType.ToString(), visible_options = offered,
        };
    }

    // autostone-replay in=ROLLOUT.jsonl decks=PATH [limit=N] [states=1] [examples=1] [out=REPORT.json]
    //     [outcomes=LABELS.jsonl]  Also write rule outcome labels (P0.3) for every game that replays exactly.
    //     [start=BYTE count=N]     Only the N records from byte offset BYTE (a line start), for parallel shards.
    private static object ViewerFrame(Game game, PlayerTask task)
    {
        object Card(IPlayable p) => p == null ? null : new {
            id=p.Card.Id, name=p.Card.Name, uid=p.Id, cost=p.Cost,
            atk=p is ICharacter c ? c.AttackDamage : p is Weapon w ? w.AttackDamage : (int?)null,
            hp=p is ICharacter h ? h.Health : p is Weapon v ? v.Durability : p is BoardObject loc ? loc.Durability : (int?)null,
            tags=p is Character a ? string.Join(" ",new[]{a.HasTaunt?"嘲讽":"",a.HasDivineShield?"圣盾":"",
                a.IsFrozen?"冻结":"",a.HasStealth?"潜行":"",a.IsImmune?"免疫":"",a.IsSilenced?"沉默":""}.Where(x=>x!="")) : p is BoardObject ? "地标" : ""
        };
        object Side(Controller p) => new {
            hero=Card(p.Hero), armor=p.Hero.Armor, mana=p.RemainingMana, max=p.BaseMana,
            weapon=Card(p.Hero.Weapon), power=Card(p.Hero.HeroPower), deck=p.DeckZone.Count,
            hand=p.HandZone.Select(Card).ToArray(), board=p.BoardZone.Slots.Select(Card).ToArray(),
            secrets=p.SecretZone.Select(Card).ToArray()
        };
        var (source,target)=task==null ? (null,null) : AutoEntities(task,AutoActionType(task.PlayerTaskType));
        return new {turn=game.Turn, actor=task?.Controller.PlayerId, action=task?.PlayerTaskType.ToString(),
            source=Card(source),target=Card(target), detail=task?.FullPrint(),
            options=task is ChooseTask ? task.Controller.Choice?.Choices.Select(i=>Card(game.IdEntityDic[i])).ToArray() : null,
            picks=(task as ChooseTask)?.Choices.ToArray(),
            players=new[]{Side(game.Player1),Side(game.Player2)}};
    }

    public static int AutoStoneReplayCheck(string[] args)
    {
        var options = V7Options(args);
        string inPath = V7Required(options, "in");
        int limit = V7Int(options, "limit", int.MaxValue);
        bool states = options.GetValueOrDefault("states", "1") == "1";
        int perKind = V7Int(options, "examples", 1);
        var run = new AutoRun(options, seeds: 1);
        var timer = Stopwatch.StartNew();
        var failures = new List<object>();
        var kinds = new SortedDictionary<string, int>(StringComparer.Ordinal);
        var examples = new SortedDictionary<string, List<object>>(StringComparer.Ordinal);
        int games = 0, ok = 0, noReplay = 0;
        long decisions = 0, comparedStates = 0;
        var provenance = new HashSet<string>();
        using var outcomeOutput = options.TryGetValue("outcomes", out var outcomePath) ? V7Output(outcomePath) : null;
        using var viewer = options.TryGetValue("viewer", out var viewerPath) ? V7Output(viewerPath) : null;
        long outcomeSteps = 0;
        long start = options.TryGetValue("start", out var startText) ? long.Parse(startText, CultureInfo.InvariantCulture) : 0;
        int count = V7Int(options, "count", int.MaxValue);
        if (start < 0 || count < 1) throw new ArgumentException("Expected start >= 0 and count >= 1.");
        limit = Math.Min(limit, count);
        foreach (string line in ReplayLines(inPath, start))
        {
            if (string.IsNullOrWhiteSpace(line)) continue;
            if (games >= limit) break;
            games++;
            using var document = JsonDocument.Parse(line);
            var root = document.RootElement;
            int seed = root.GetProperty("Seed").GetInt32(), seat = root.GetProperty("Seat").GetInt32();
            int group = root.TryGetProperty("GroupId", out var groupId) ? groupId.GetInt32() : 0;
            if (!root.TryGetProperty("Replay", out var replayElement) || replayElement.ValueKind != JsonValueKind.Object)
            {
                noReplay++;
                continue;
            }
            var replay = replayElement.Deserialize<AutoReplay>(AutoJson);
            void Fail(string reason) => failures.Add(new { seed, seat, group, reason });
            if (replay.Version != AutoReplayVersion) { Fail($"replay version {replay.Version}"); continue; }
            if (replay.Decks != run.Pool.Sha256) { Fail("deck file hash differs from the record"); continue; }
            if (replay.Engine != AutoProvenance.Engine || replay.Cards != AutoProvenance.Cards)
                provenance.Add($"engine {replay.Engine}->{AutoProvenance.Engine}, cards {replay.Cards}->{AutoProvenance.Cards}");
            var primary = Array.Find(run.Decks, d => d.Label == root.GetProperty("Primary").GetString());
            var opponent = Array.Find(run.Decks, d => d.Label == root.GetProperty("Opponent").GetString());
            if (primary == null || opponent == null) { Fail("deck label missing from the pool"); continue; }
            var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
            int deal = replay.DealSeed ?? seed;
            var trace = new AutoMatchTrace(deal, deck1, deck2, run.Brain, captureOpening: true, replay.Privileged)
                {
                    UsesHandTokens = replay.HandTokens, HandLabels = replay.HandLabels,
                    PlacementRule = replay.PlacementRule,
                    Outcomes = outcomeOutput != null ? new AutoOutcomeRecorder() : null,
                };
            string failure = null;
            try
            {
                var live = CreateGame(primary, opponent, seat, deal, run.Meta);
                var frames = viewer == null ? null : new List<object>();
                int step = 0;
                for (; live.State != State.COMPLETE; step++)
                {
                    var legal = Legal(live, step);
                    if (step >= replay.Choices.Length) { failure = $"game continues past {step} recorded decisions"; break; }
                    if (AutoLegalHash(legal) != replay.Legal[step]) { failure = $"legal actions differ at decision {step}"; break; }
                    int chosen = replay.Choices[step];
                    if ((uint)chosen >= (uint)legal.Count) { failure = $"choice out of range at decision {step}"; break; }
                    trace.BeforeDecision(live);
                    var task = legal[chosen];
                    frames?.Add(ViewerFrame(live, task));
                    string kind = AutoDecisionKind(live, legal, seat);
                    kinds[kind] = kinds.GetValueOrDefault(kind) + 1;
                    if (!examples.TryGetValue(kind, out var list)) examples[kind] = list = [];
                    if (list.Count < perKind) list.Add(AutoDecisionExample(live, legal, step, chosen, kind, seed, seat, group));
                    bool capture = legal[0].Controller.PlayerId == seat || replay.RecordOther;
                    trace.BeforeEndTurn(live, legal, task);
                    trace.BeforeTask(live, legal, task, capture);
                    Apply(live, task);
                    trace.AfterTask(live);
                }
                decisions += step;
                if (failure == null && step != replay.Choices.Length)
                    failure = $"game ended after {step} of {replay.Choices.Length} recorded decisions";
                if (failure == null && Winner(live) != root.GetProperty("Winner").GetInt32())
                    failure = "winner differs";
                if (failure == null && states) failure = CompareReplayStates(root, trace, ref comparedStates);
                if (failure == null && frames != null)
                {
                    frames.Add(ViewerFrame(live, null));
                    viewer.WriteLine(JsonSerializer.Serialize(new {seed, decks=new[]{deck1.Label,deck2.Label},winner=Winner(live),frames}));
                }
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                failure = $"{error.GetType().Name}: {error.Message}";
            }
            if (failure == null && trace.Outcomes != null && trace.Outcomes.Outcomes.Count != trace.Steps.Count)
                failure = $"outcome labels for {trace.Outcomes.Outcomes.Count} of {trace.Steps.Count} steps";
            if (failure == null && trace.Outcomes?.Outcomes.Contains(null) == true)
                failure = "a recorded step has no outcome label";
            if (failure == null) ok++;
            else Fail(failure);
            if (failure == null && outcomeOutput != null)
            {
                outcomeOutput.WriteLine(JsonSerializer.Serialize(new
                {
                    Version = AutoOutcomeVersion, Seed = seed, Seat = seat, GroupId = group,
                    Primary = root.GetProperty("Primary").GetString(), Opponent = root.GetProperty("Opponent").GetString(),
                    Steps = trace.Steps.Count, Outcomes = trace.Outcomes.Outcomes,
                }));
                outcomeSteps += trace.Steps.Count;
            }
        }
        var report = new
        {
            input = Path.GetFullPath(inPath), games, ok, no_replay = noReplay, failed = failures.Count, decisions,
            compared_states = comparedStates, outcome_steps = outcomeSteps, kinds, provenance_changes = provenance.ToArray(),
            engine = AutoProvenance.Engine, cards = AutoProvenance.Cards, decks_sha256 = run.Pool.Sha256,
            seconds = timer.Elapsed.TotalSeconds, failures = failures.Take(50).ToArray(),
        };
        if (options.TryGetValue("out", out var outPath))
        {
            using var output = V7Output(outPath);
            output.Write(JsonSerializer.Serialize(new { report, examples }, new JsonSerializerOptions { WriteIndented = true }));
        }
        Console.WriteLine(JsonSerializer.Serialize(report));
        return failures.Count == 0 && ok > 0 ? 0 : 1;
    }

    private static IEnumerable<string> ReplayLines(string path, long start)
    {
        if (start == 0)
        {
            foreach (string line in File.ReadLines(path)) yield return line;
            yield break;
        }
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read, 1 << 20);
        stream.Seek(start, SeekOrigin.Begin);
        using var reader = new StreamReader(stream, new UTF8Encoding(false), detectEncodingFromByteOrderMarks: false, 1 << 20);
        while (reader.ReadLine() is { } line) yield return line;
    }

    private static string CompareReplayStates(JsonElement root, AutoMatchTrace trace, ref long compared)
    {
        string Check(string field, IReadOnlyList<object> rebuilt, Func<object, (int Seat, int Turn, int Cursor, AutoState State)> read)
        {
            if (!root.TryGetProperty(field, out var recorded) || recorded.ValueKind != JsonValueKind.Array)
                return rebuilt.Count == 0 ? null : $"{field} missing from the record";
            if (recorded.GetArrayLength() != rebuilt.Count)
                return $"{field}: {recorded.GetArrayLength()} recorded, {rebuilt.Count} replayed";
            int i = 0;
            foreach (var sample in recorded.EnumerateArray())
            {
                var (seat, turn, cursor, state) = read(rebuilt[i]);
                if (sample.GetProperty("Seat").GetInt32() != seat ||
                    (sample.TryGetProperty("Turn", out var t) && t.GetInt32() != turn) ||
                    (sample.TryGetProperty("EventCursor", out var c) && c.GetInt32() != cursor))
                    return $"{field}[{i}] seat, turn or event cursor differs";
                if (sample.GetProperty("State").GetRawText() != JsonSerializer.Serialize(state, AutoJson))
                    return $"{field}[{i}] public state differs";
                i++;
            }
            return null;
        }

        int count = trace.Steps.Count + trace.EotSamples.Count + trace.Openings.Length;
        string failure = Check("Steps", trace.Steps, s => s is AutoStep x ? (x.Seat, x.Turn, x.EventCursor, x.State) : default)
            ?? Check("EotSamples", trace.EotSamples, s => s is AutoEot x ? (x.Seat, x.Turn, x.EventCursor, x.State) : default)
            ?? Check("Turn0Samples", trace.Openings, s => s is AutoOpening x ? (x.Seat, x.State.Turn, 0, x.State) : default);
        if (failure == null) compared += count;
        return failure;
    }

    // autostone-hidden-swap-verify decks=PATH [first=N] [seeds=N] [workers=N] [every=2] [swaps=2] [control=0] [out=REPORT.json]
    // Plays heuristic games. At sampled decisions it copies the game, replaces every card the viewer cannot see (the
    // opposing hand slots without public identity and the opposing deck), and requires the viewer's public input to be
    // byte-identical. Both seats are audited, so the opponent never sees our unrevealed hand either.
    public static int AutoStoneHiddenSwapVerify(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("first", "7990000");
        int every = Math.Max(1, V7Int(options, "every", 2)), swaps = Math.Max(1, V7Int(options, "swaps", 2));
        // Negative control: swap the viewer's own visible hand. The audit must then report mismatches.
        bool control = options.GetValueOrDefault("control", "0") == "1";
        var run = new AutoRun(options, seeds: 4);
        string[] pool = run.Decks.SelectMany(d => d.Main).Select(c => c.Id).Distinct().Order(StringComparer.Ordinal).ToArray();
        var timer = Stopwatch.StartNew();
        long audits = 0, swappedCards = 0, mismatches = 0, games = 0;
        var failures = new List<object>();
        AutoHandSourceStats.Reset();
        run.Play(1, (index, seed, seat, _, primary, opponent) =>
        {
            var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
            var trace = new AutoMatchTrace(seed, deck1, deck2, run.Brain, captureOpening: true, privileged: false)
                { UsesHandTokens = true };
            var random = new Random(Salt(seed, seat, 991));
            try
            {
                var live = CreateGame(primary, opponent, seat, seed, run.Meta);
                for (int step = 0; live.State != State.COMPLETE; step++)
                {
                    var legal = Legal(live, step);
                    trace.BeforeDecision(live);
                    if (live.Step != Step.BEGIN_MULLIGAN && step % every == 0)
                        foreach (var viewer in new[] { live.Player1, live.Player2 })
                        {
                            string baseline = JsonSerializer.Serialize(trace.EncodePublic(live, viewer), AutoJson);
                            var tokens = trace.EncodePublic(live, viewer).Tokens;
                            var hiddenSlots = tokens.Where(t => t.CardId == "__PUBLIC_OPP_HAND__" && t.Attrs[13] == 0)
                                .Select(t => t.Slot).ToArray();
                            for (int k = 0; k < swaps; k++)
                            {
                                var copy = live.CloneExact(history: true);
                                var victim = Seat(copy, control ? viewer.PlayerId : 3 - viewer.PlayerId);
                                int changed = SwapHiddenCards(copy, victim,
                                    control ? Enumerable.Range(0, victim.HandZone.Count).ToArray() : hiddenSlots, pool, random);
                                if (changed == 0) continue;
                                string swapped = JsonSerializer.Serialize(
                                    trace.EncodePublic(copy, Seat(copy, viewer.PlayerId)), AutoJson);
                                Interlocked.Increment(ref audits);
                                Interlocked.Add(ref swappedCards, changed);
                                if (swapped == baseline) continue;
                                Interlocked.Increment(ref mismatches);
                                lock (failures)
                                    if (failures.Count < 20)
                                        failures.Add(new { seed, seat, decision = step, viewer = viewer.PlayerId,
                                            turn = live.Turn, first_difference = FirstDifference(baseline, swapped) });
                            }
                        }
                    var task = live.Step == Step.BEGIN_MULLIGAN ? legal[random.Next(legal.Count)] : LocalBot.Choose(legal);
                    trace.BeforeEndTurn(live, legal, task);
                    trace.BeforeTask(live, legal, task, false);
                    Apply(live, task);
                    trace.AfterTask(live);
                }
                Interlocked.Increment(ref games);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                lock (failures) failures.Add(new { seed, seat, error = $"{error.GetType().Name}: {error.Message}" });
            }
        });
        var report = new
        {
            games, audits, swapped_cards = swappedCards, mismatches, decks_sha256 = run.Pool.Sha256,
            hand_sources = AutoHandSourceStats.Snapshot(), seconds = timer.Elapsed.TotalSeconds,
            failures = failures.ToArray(),
        };
        if (options.TryGetValue("out", out var outPath))
        {
            using var output = V7Output(outPath);
            output.Write(JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true }));
        }
        Console.WriteLine(JsonSerializer.Serialize(report));
        return (control ? mismatches > 0 : mismatches == 0) && audits > 0 && failures.Count == 0 ? 0 : 1;
    }

    private static int SwapHiddenCards(Game game, Controller victim, int[] hiddenSlots, string[] pool, Random random)
    {
        string Other(string current)
        {
            for (int attempt = 0; attempt < 32; attempt++)
            {
                string id = pool[random.Next(pool.Length)];
                if (id != current) return id;
            }
            return null;
        }

        // As the search does when it masks a card: a trigger or aura that works from the hand or deck must not outlive it.
        static void Silence(IPlayable card) { card.ActivatedTrigger?.Remove(); card.OngoingEffect?.Remove(); }

        int changed = 0;
        foreach (int slot in hiddenSlots)
        {
            if (slot >= victim.HandZone.Count) continue;
            var card = victim.HandZone.ReadSlot(slot);
            if (card is Unknown || Other(card.Card.Id) is not { } id) continue;
            Silence(card);
            ReplaceUnknown(null, game, victim, card, id);
            changed++;
        }
        for (int position = 0; position < victim.DeckZone.Count; position++)
        {
            var card = victim.DeckZone.ReadSlot(position);
            if (card is Unknown || Other(card.Card.Id) is not { } id) continue;
            Silence(card);
            ReplaceUnknown(null, game, victim, card, id, position);
            changed++;
        }
        return changed;
    }

    private static string FirstDifference(string a, string b)
    {
        int i = 0;
        while (i < a.Length && i < b.Length && a[i] == b[i]) i++;
        int start = Math.Max(0, i - 120);
        return $"@{i}: ...{a.Substring(start, Math.Min(a.Length, i + 80) - start)} | ...{b.Substring(start, Math.Min(b.Length, i + 80) - start)}";
    }
}
