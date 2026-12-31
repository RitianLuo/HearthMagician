#if ENGINE_SOURCE
using EngineGame = SabberStoneCore.Model.Game;
using EngineController = SabberStoneCore.Model.Entities.Controller;
using EngineZone = SabberStoneCore.Enums.Zone;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Runtime.CompilerServices;
using System.Threading;
using SabberStoneCore.Enums;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Model.HistoryIndex;

// Observation memory contains definitions seen by this player, never a hidden-zone snapshot.
internal sealed class OwnDeckLedger
{
    // CloneExact shares immutable fact objects but intentionally drops presentation history.
    private static readonly ConditionalWeakTable<HistoryFact, Dictionary<int, OwnDeckLedger>> observations
        = new ConditionalWeakTable<HistoryFact, Dictionary<int, OwnDeckLedger>>();
    private readonly HistoryFact first, last;
    private readonly int owner;
    private readonly int powerHistoryCount;
    private readonly bool hadChoice;
    private readonly WeakReference<EngineGame> observedGame;
    private readonly Dictionary<int, string> definitions;
    private readonly Dictionary<long, string> moveDefinitions;
    private readonly HashSet<long> neutralTransforms;
    internal bool Observed(int id) => definitions.ContainsKey(id);
    private OwnDeckLedger(EngineGame game, EngineController player, HistoryFact first, HistoryFact last,
        Dictionary<int, string> definitions, Dictionary<long, string> moveDefinitions, HashSet<long> neutralTransforms)
    {
        this.first = first;
        this.last = last;
        owner = player.Id;
        powerHistoryCount = game.PowerHistory?.Full.Count ?? 0;
        hadChoice = player.Choice != null;
        observedGame = new WeakReference<EngineGame>(game);
        this.definitions = definitions;
        this.moveDefinitions = moveDefinitions;
        this.neutralTransforms = neutralTransforms;
    }

    // OWN_LEDGER_MODE: "full" rescans the whole packet history on every observation (the original behaviour);
    // "check" scans incrementally and also in full, and throws if the two ledgers differ; anything else: incremental.
    private static readonly string LedgerMode = Environment.GetEnvironmentVariable("OWN_LEDGER_MODE") ?? "";
    // Packet scan state after the stable prefix of the power history, so the next observation scans only new packets.
    // The next observation takes it over and continues it in place; whoever finds it gone scans in full.
    private LedgerScan scan;
    // The facts Observe and Prepare look up, indexed. Taken over like the scan.
    private FactIndex index;

    internal static OwnDeckLedger Observe(EngineGame game, EngineController player, OwnDeckLedger previous)
    {
        var first = game.HistoryFacts.FirstRecord;
        var last = game.HistoryFacts.LastRecord;
        int packetCount = game.PowerHistory?.Full.Count ?? 0;
        // Forks can share facts while carrying different visible entities or presentation history.
        bool Matches(OwnDeckLedger ledger) => ledger != null && last != null && ledger.owner == player.Id
            && ReferenceEquals(ledger.first, first) && ReferenceEquals(ledger.last, last)
            && ledger.powerHistoryCount == packetCount && !ledger.hadChoice && player.Choice == null
            && ledger.observedGame.TryGetTarget(out var observed) && ReferenceEquals(game, observed);
        if (Matches(previous)) return previous;
        Dictionary<int, OwnDeckLedger> remembered = last == null ? null : observations.GetValue(last, _ => new Dictionary<int, OwnDeckLedger>());
        OwnDeckLedger inherited = null;
        if (remembered != null) lock (remembered) remembered.TryGetValue(player.Id, out inherited);
        if (Matches(inherited)) return inherited;
        // A fact's sequence number is its position, so this asks whether the history contains previous.last.
        bool Contains(HistoryFact fact) => fact != null && fact.Sequence >= 1 && fact.Sequence <= game.HistoryFacts.Count
            && ReferenceEquals(game.HistoryFacts.RecordAt(fact.Sequence), fact);
        if (previous == null || !ReferenceEquals(previous.first, first) || previous.owner != player.Id
            || !Contains(previous.last)) previous = inherited;
        bool same = previous != null && previous.owner == player.Id && ReferenceEquals(previous.first, first);
        // The power history is append-only except inside its unflushed batch (Last, a suffix of Full), which the engine
        // may still reorder or edit in place. Scan state is kept only up to the start of that batch; the batch itself is
        // rescanned on a copy each time.
        var packets = game.PowerHistory?.Full ?? new List<IPowerHistoryEntry>();
        var batch = game.PowerHistory?.Last;
        int stable = batch == null || batch.Count == 0 ? packets.Count
            : batch.Count <= packets.Count && ReferenceEquals(packets[packets.Count - batch.Count], batch[0]) ? packets.Count - batch.Count : 0;
        LedgerScan resume = null;
        FactIndex indexed = null;
        if (LedgerMode != "full" && same && previous.observedGame.TryGetTarget(out var previousGame) && ReferenceEquals(previousGame, game))
        {
            resume = Interlocked.Exchange(ref previous.scan, null);
            if (resume != null && !resume.Continues(packets, stable)) resume = null;
            indexed = Interlocked.Exchange(ref previous.index, null);
            if (indexed != null && !indexed.Continues(game.HistoryFacts)) indexed = null;
        }
        int resumedAt = resume?.Count ?? 0;
        bool resumed = resume != null || indexed != null;

        OwnDeckLedger Build(LedgerScan checkpoint, FactIndex facts)
        {
            facts.Extend();
            var definitions = same ? new Dictionary<int, string>(previous.definitions) : new Dictionary<int, string>();
            if (inherited != null)
                foreach (var pair in inherited.definitions)
                    definitions[pair.Key] = pair.Value;
            var frozen = same ? new Dictionary<long, string>(previous.moveDefinitions) : new Dictionary<long, string>();
            if (inherited != null) foreach (var pair in inherited.moveDefinitions) if (!frozen.ContainsKey(pair.Key)) frozen.Add(pair.Key, pair.Value);
            var transforms = same ? new HashSet<long>(previous.neutralTransforms) : new HashSet<long>();
            if (inherited != null) transforms.UnionWith(inherited.neutralTransforms);
            var tentativeArrivals = new HashSet<long>();
            checkpoint.Run(packets, stable, player.PlayerId, facts, frozen, transforms, tentativeArrivals);
            var full = stable < packets.Count ? checkpoint.Copy() : checkpoint;
            full.Run(packets, packets.Count, player.PlayerId, facts, frozen, transforms, tentativeArrivals);
            // Each definition the packet scan wrote, at its last write: what rescanning every packet would leave.
            foreach (var pair in full.Definitions) definitions[pair.Key] = pair.Value;
            void Remember(int id, string definition)
            {
                if (string.IsNullOrEmpty(definition)) return;
                definitions[id] = definition;
            }
            foreach (var pair in facts.Definitions) definitions[pair.Key] = pair.Value;
            // Snapshot-only callers can recover visible cards; absent observations stay unknown.
            foreach (var actor in player.HandZone) Remember(actor.Id, actor.Card.Id);
            for (int i = 0; i < player.BoardZone.SlotCount; i++)
            {
                var actor = player.BoardZone.GetSlot(i);
                Remember(actor.Id, actor.Card.Id);
            }
            foreach (var actor in player.GraveyardZone) Remember(actor.Id, actor.Card.Id);
            foreach (int id in player.Choice?.Choices ?? new List<int>())
            {
                var offer = game.IdEntityDic[id];
                Remember(id, offer.Card.Id);
                int bound = offer[SabberStoneCore.Actions.DiscoverRealRules.BoundEntity];
                if (bound != 0) Remember(bound, offer.Card.Id);
            }
            // Offers can be shuffled without a HAND packet. Freeze the last observation before that move,
            // so a later draw/transform cannot rewrite the insertion either.
            if (same && previous.last != null)
                for (int i = facts.Moves.Count - 1; i >= 0 && facts.Moves[i].Sequence > previous.last.Sequence; i--)
                {
                    var move = facts.Moves[i];
                    if (!move.Entered) continue;
                    var origin = FactIndex.Before(facts.Residences, move.EntityId, move.Sequence);
                    if (!frozen.ContainsKey(move.Sequence) && (origin == null || origin.ControllerId == player.Id)
                        && previous.definitions.TryGetValue(move.EntityId, out string definition)) frozen.Add(move.Sequence, definition);
                }
            return new OwnDeckLedger(game, player, first, last, definitions, frozen, transforms) { scan = checkpoint, index = facts };
        }

        var result = Build(resume ?? new LedgerScan(), indexed ?? new FactIndex(game.HistoryFacts, player.Id));
        if (LedgerMode == "check" && resumed)
        {
            var reference = Build(new LedgerScan(), new FactIndex(game.HistoryFacts, player.Id));
            if (!SameEntries(result.definitions, reference.definitions) || !SameEntries(result.moveDefinitions, reference.moveDefinitions)
                || !result.neutralTransforms.SetEquals(reference.neutralTransforms))
                throw new InvalidOperationException($"OwnDeckLedger: incremental scan differs from a full rescan (player {player.PlayerId}, " +
                    $"packets {packets.Count}, resumed at {resumedAt}).");
            Interlocked.Increment(ref Checks);
        }
        if (remembered != null) lock (remembered) remembered[player.Id] = result;
        return result;
    }

    internal static long Checks;
    private static bool SameEntries<TKey>(Dictionary<TKey, string> a, Dictionary<TKey, string> b) =>
        a.Count == b.Count && a.All(pair => b.TryGetValue(pair.Key, out var value) && value == pair.Value);

    // One player's facts by entity, in history order. The store only grows, so Extend reads the new facts and nothing else.
    private sealed class FactIndex
    {
        private static readonly ulong kinds = HistoryKinds<ResidenceChangedFact>.Mask | HistoryKinds<HandEnteredFact>.Mask
            | HistoryKinds<HistoryCardFact>.Mask | HistoryKinds<TurnStartedFact>.Mask;
        private readonly HistoryFacts store;
        private readonly int owner;
        private int count;
        internal long OpeningEnd = long.MaxValue;
        // Moves: this player's deck arrivals and departures. Residences: every entity's, under either player.
        internal readonly List<ResidenceChangedFact> Moves = new List<ResidenceChangedFact>();
        internal readonly Dictionary<int, List<ResidenceChangedFact>> DeckMoves = new Dictionary<int, List<ResidenceChangedFact>>(),
            Residences = new Dictionary<int, List<ResidenceChangedFact>>();
        internal readonly Dictionary<int, List<CardPlayedFact>> Plays = new Dictionary<int, List<CardPlayedFact>>();
        internal readonly Dictionary<int, List<HandEnteredFact>> Hand = new Dictionary<int, List<HandEnteredFact>>();
        internal readonly Dictionary<int, List<HistoryCardFact>> Appearances = new Dictionary<int, List<HistoryCardFact>>();
        // The definition of each entity's latest appearance.
        internal readonly Dictionary<int, string> Definitions = new Dictionary<int, string>();
        internal FactIndex(HistoryFacts store, int owner) { this.store = store; this.owner = owner; }

        internal bool Continues(HistoryFacts history) => ReferenceEquals(store, history) && count <= history.Count;

        internal void Extend()
        {
            if (count == 0) foreach (var fact in store.Scan(kinds)) Add(fact);
            else for (long sequence = count + 1; sequence <= store.Count; sequence++) Add(store.RecordAt(sequence));
            count = store.Count;
        }

        private void Add(HistoryFact fact)
        {
            if (fact is ResidenceChangedFact move)
            {
                Append(Residences, move.EntityId, move);
                if (move.ControllerId != owner || move.Zone != EngineZone.DECK) return;
                Moves.Add(move);
                Append(DeckMoves, move.EntityId, move);
            }
            else if (fact is HandEnteredFact entry)
            {
                if (entry.ControllerId == owner) Append(Hand, entry.EntityId, entry);
            }
            else if (fact is TurnStartedFact)
            {
                if (OpeningEnd == long.MaxValue) OpeningEnd = fact.Sequence;
            }
            else if (fact is HistoryCardFact card && card.ControllerId == owner)
            {
                if (card is CardPlayedFact play) Append(Plays, play.EntityId, play);
                if (!card.DefinitionKnown) return;
                Append(Appearances, card.EntityId, card);
                string definition = Cards.FromAssetId(card.DbfId).Id;
                if (!string.IsNullOrEmpty(definition)) Definitions[card.EntityId] = definition;
            }
        }

        private static void Append<T>(Dictionary<int, List<T>> lists, int entity, T fact)
        {
            if (!lists.TryGetValue(entity, out var list)) lists.Add(entity, list = new List<T>(2));
            list.Add(fact);
        }

        internal static T At<T>(Dictionary<int, List<T>> lists, int entity, int index) where T : class =>
            lists.TryGetValue(entity, out var list) && index < list.Count ? list[index] : null;

        internal static T Before<T>(Dictionary<int, List<T>> lists, int entity, long sequence) where T : HistoryFact
        {
            if (lists.TryGetValue(entity, out var list))
                for (int i = list.Count - 1; i >= 0; i--)
                    if (list[i].Sequence < sequence) return list[i];
            return null;
        }

        internal static T After<T>(Dictionary<int, List<T>> lists, int entity, long sequence) where T : HistoryFact
        {
            if (lists.TryGetValue(entity, out var list))
                foreach (var fact in list)
                    if (fact.Sequence > sequence) return fact;
            return null;
        }

        // The index-th arrival in (or departure from) this player's deck.
        internal ResidenceChangedFact DeckMove(int entity, bool entered, int index)
        {
            if (DeckMoves.TryGetValue(entity, out var list))
                foreach (var move in list)
                    if (move.Entered == entered && index-- == 0) return move;
            return null;
        }

        internal ResidenceChangedFact DepartureBefore(int entity, long sequence)
        {
            if (DeckMoves.TryGetValue(entity, out var list))
                for (int i = list.Count - 1; i >= 0; i--)
                    if (!list[i].Entered && list[i].Sequence < sequence) return list[i];
            return null;
        }
    }

    // The per-packet state of Observe's history scan. Run continues it from Count; Copy forks it.
    private sealed class LedgerScan
    {
        public int Count;
        // The packets this scan read. Copies made for the unflushed batch do not record theirs.
        private List<IPowerHistoryEntry> read = new List<IPowerHistoryEntry>();
        // SHOW precedes HAND for generated cards. Read the frozen definition only once admission makes it visible.
        public Dictionary<int, PowerHistoryEntity> Snapshots = new Dictionary<int, PowerHistoryEntity>();
        public HashSet<int> VisibleSnapshots = new HashSet<int>();
        public Dictionary<int, int> Zones = new Dictionary<int, int>(), Arrivals = new Dictionary<int, int>(),
            DeckArrivals = new Dictionary<int, int>(), PlayCounts = new Dictionary<int, int>();
        public Dictionary<int, long> RevealedArrivals = new Dictionary<int, long>();
        public CardPlayedFact CurrentPlay;
        // The last definition this scan remembered per entity.
        public Dictionary<int, string> Definitions = new Dictionary<int, string>();

        public LedgerScan Copy() => new LedgerScan
        {
            Count = Count, read = null, CurrentPlay = CurrentPlay,
            Snapshots = new Dictionary<int, PowerHistoryEntity>(Snapshots), VisibleSnapshots = new HashSet<int>(VisibleSnapshots),
            Zones = new Dictionary<int, int>(Zones), Arrivals = new Dictionary<int, int>(Arrivals),
            DeckArrivals = new Dictionary<int, int>(DeckArrivals), PlayCounts = new Dictionary<int, int>(PlayCounts),
            RevealedArrivals = new Dictionary<int, long>(RevealedArrivals), Definitions = new Dictionary<int, string>(Definitions),
        };

        // The history still starts with exactly the packets this scan read: none changed, removed or inserted.
        public bool Continues(List<IPowerHistoryEntry> packets, int stable)
        {
            if (Count > stable) return false;
            for (int i = 0; i < Count; i++)
                if (!ReferenceEquals(packets[i], read[i])) return false;
            return true;
        }

        private void Remember(int id, string definition)
        {
            if (string.IsNullOrEmpty(definition)) return;
            Definitions[id] = definition;
        }

        public void Run(List<IPowerHistoryEntry> packets, int end, int playerId, FactIndex facts, Dictionary<long, string> frozen,
            HashSet<long> transforms, HashSet<long> tentativeArrivals)
        {
            var snapshots = Snapshots;
            var zones = Zones;
            var visibleSnapshots = VisibleSnapshots;
            void ObserveDeck(int id, bool entered, bool visible)
            {
                int index = DeckArrivals.TryGetValue(id, out int count) ? count : 0;
                if (!entered) index = Math.Max(0, index - 1);
                var arrival = facts.DeckMove(id, true, index);
                if (arrival != null && visible && snapshots.TryGetValue(id, out var snapshot) && !string.IsNullOrEmpty(snapshot.Name))
                {
                    if (!entered) RevealedArrivals[id] = arrival.Sequence;
                    if (!frozen.ContainsKey(arrival.Sequence))
                    {
                        frozen.Add(arrival.Sequence, snapshot.Name);
                        if (!entered) tentativeArrivals.Add(arrival.Sequence);
                    }
                    Remember(id, snapshot.Name);
                }
                if (entered) { DeckArrivals[id] = index + 1; visibleSnapshots.Remove(id); }
            }
            void ObserveHand(int id, bool entered)
            {
                if (!snapshots.TryGetValue(id, out var snapshot)) return;
                int index = Arrivals.TryGetValue(id, out int count) ? count : 0;
                if (!entered) index = Math.Max(0, index - 1);
                var arrival = FactIndex.At(facts.Hand, id, index);
                if (arrival == null) return;
                Remember(id, snapshot.Name);
                visibleSnapshots.Add(id);
                if (entered)
                {
                    var departure = facts.DepartureBefore(id, arrival.Sequence);
                    if (departure != null && !string.IsNullOrEmpty(snapshot.Name) && !frozen.ContainsKey(departure.Sequence))
                        frozen.Add(departure.Sequence, snapshot.Name);
                }
                if (entered) Arrivals[id] = index + 1;
            }
            for (; Count < end; Count++)
            {
                var entry = packets[Count];
                read?.Add(entry);
                if (entry is PowerHistoryBlockStart block)
                {
                    // An automatic play (Fyrakk's casts, autoplay) is not one of the deck's card plays.
                    if (block.BlockType == BlockType.PLAY && !(block is PowerHistoryEffectPlayStart))
                    {
                        int index = PlayCounts.TryGetValue(block.Source, out int count) ? count : 0;
                        CurrentPlay = FactIndex.At(facts.Plays, block.Source, index);
                        PlayCounts[block.Source] = index + 1;
                    }
                    // dbf 116495 is EDR_873, Envoy of the Glade: its Battlecry turns the Neutral cards in its player's deck
                    // into Druid cards in place, without revealing which. The ledger can no longer track those entries by
                    // identity, so it keeps a "?druid" slot and later matches a departing card only against the Druid pool
                    // for this dbf.
                    // Observe activation, not CHANGE_ENTITY targets/definitions or an unsuccessful play.
                    if (block.BlockType == BlockType.POWER && CurrentPlay != null && block.Source == CurrentPlay.EntityId
                        && CurrentPlay.DefinitionKnown && CurrentPlay.DbfId == 116495) transforms.Add(CurrentPlay.Sequence);
                }
                var snapshot = (entry as PowerHistoryShowEntity)?.Entity ?? (entry as PowerHistoryFullEntity)?.Entity
                    ?? (entry as PowerHistoryChangeEntity)?.Entity;
                if (entry is PowerHistoryChangeEntity transformed && snapshots.TryGetValue(transformed.Entity.Id, out var priorSnapshot))
                {
                    snapshot = new PowerHistoryEntity { Id = transformed.Entity.Id, Name = transformed.CardId,
                        Tags = new Dictionary<GameTag, int>(priorSnapshot.Tags) };
                    foreach (var tag in transformed.Entity.Tags) snapshot.Tags[tag.Key] = tag.Value;
                    if (zones.TryGetValue(snapshot.Id, out int currentZone)) snapshot.Tags[GameTag.ZONE] = currentZone;
                }
                if (snapshot != null)
                {
                    if (!snapshot.Tags.TryGetValue(GameTag.CONTROLLER, out int controller) || controller != playerId)
                    { snapshots.Remove(snapshot.Id); zones.Remove(snapshot.Id); visibleSnapshots.Remove(snapshot.Id); continue; }
                    snapshots[snapshot.Id] = snapshot;
                    if (snapshot.Tags.TryGetValue(GameTag.ZONE, out int zone))
                    {
                        if (zone == (int)EngineZone.HAND) ObserveHand(snapshot.Id, !zones.TryGetValue(snapshot.Id, out int old) || old != zone);
                        if (zone == (int)EngineZone.DECK)
                            ObserveDeck(snapshot.Id, !zones.TryGetValue(snapshot.Id, out int prior) || prior != zone,
                                entry is PowerHistoryShowEntity && (!snapshot.Tags.TryGetValue(SabberStoneCore.Actions.Generic.PrivateDecisionOfferTag, out int privateOwner) || privateOwner == 0)
                                && (!snapshot.Tags.TryGetValue(SabberStoneCore.Actions.PayloadRules.Stored, out int stored) || stored == 0));
                        zones[snapshot.Id] = zone;
                    }
                }
                else if (entry is PowerHistoryTagChange change)
                {
                    if (change.Tag == GameTag.CONTROLLER && change.Value != playerId)
                    { snapshots.Remove(change.EntityId); zones.Remove(change.EntityId); visibleSnapshots.Remove(change.EntityId); }
                    if (change.Tag == GameTag.ZONE && snapshots.ContainsKey(change.EntityId))
                    {
                        if (zones.TryGetValue(change.EntityId, out int origin) && origin == (int)EngineZone.DECK
                            && (change.Value == (int)EngineZone.GRAVEYARD || change.Value == (int)EngineZone.REMOVEDFROMGAME))
                        {
                            var departure = facts.DeckMove(change.EntityId, false,
                                Math.Max(0, (DeckArrivals.TryGetValue(change.EntityId, out int count) ? count : 0) - 1));
                            // The public SHOW immediately before this exit describes the burn, not its old insertion.
                            if (departure != null && RevealedArrivals.TryGetValue(change.EntityId, out long arrival))
                            {
                                if (tentativeArrivals.Remove(arrival)) frozen.Remove(arrival);
                                if (!frozen.ContainsKey(departure.Sequence)) frozen.Add(departure.Sequence, snapshots[change.EntityId].Name);
                            }
                        }
                        if (change.Value == (int)EngineZone.HAND && (!zones.TryGetValue(change.EntityId, out int old) || old != change.Value))
                            ObserveHand(change.EntityId, true);
                        if (change.Value == (int)EngineZone.DECK && (!zones.TryGetValue(change.EntityId, out int prior) || prior != change.Value))
                            ObserveDeck(change.EntityId, true, visibleSnapshots.Contains(change.EntityId));
                        zones[change.EntityId] = change.Value;
                    }
                }
            }
        }
    }

    // originals (optional) receives, per sampled definition, how many sampled copies are bag slots that started
    // in this deck: decklist slots, and observed returns of the owner's own original cards. Flags ride along with
    // definitions, so the sampled multiset and its RNG draws are unchanged.
    internal Dictionary<string, int> Sample(EngineGame game, EngineController player, int seed, List<string> retained = null,
        Dictionary<string, int> originals = null)
        => Prepare(game, player).Replay(seed, retained, originals, out _);

    internal PreparedDeckSample Prepare(EngineGame game, EngineController player)
    {
        var kept = Interlocked.Exchange(ref index, null);
        bool reused = kept != null && owner == player.Id && kept.Continues(game.HistoryFacts);
        var facts = reused ? kept : new FactIndex(game.HistoryFacts, player.Id);
        facts.Extend();
        var result = Prepare(game, player, facts);
        if (LedgerMode == "check" && reused)
        {
            var fresh = new FactIndex(game.HistoryFacts, player.Id);
            fresh.Extend();
            if (!result.SameAs(Prepare(game, player, fresh)))
                throw new InvalidOperationException($"OwnDeckLedger: the kept fact index differs from a new one (player {player.PlayerId}).");
        }
        // For the next call: this ledger's own index, or a new one of its own game.
        if (kept == null && owner == player.Id && observedGame.TryGetTarget(out var observed) && ReferenceEquals(observed, game)) kept = facts;
        Volatile.Write(ref index, kept);
        return result;
    }

    private PreparedDeckSample Prepare(EngineGame game, EngineController player, FactIndex facts)
    {
        var initialBag = player.DeckCards.Select(c => new Slot(string.IsNullOrEmpty(c.Id) ? null : c.Id, true)).ToArray();
        var operations = new List<HistoryFact>();
        long openingEnd = facts.OpeningEnd;
        int initial = player.DeckCards.Count;
        foreach (var move in facts.Moves)
        {
            if (move.Entered && move.Turn == 0 && initial > 0) { initial--; continue; }
            operations.Add(move);
        }
        if (neutralTransforms.Count != 0)
        {
            foreach (long sequence in neutralTransforms)
                if (sequence >= 1 && sequence <= game.HistoryFacts.Count && game.HistoryFacts.RecordAt(sequence) is CardPlayedFact play) operations.Add(play);
            operations.Sort((a, b) => a.Sequence.CompareTo(b.Sequence));
        }
        // Hogger's declared copies are known from the decklist, including originals already drawn at game start.
        var copies = player.DeckCards.Where(c => c.Id == "JAIL_384").SelectMany(_ =>
            player.DeckCards.Where(c => c.Id != "JAIL_384" && c[GameTag.ELITE] == 1)).Select(c => c.Id).OrderBy(id => id, StringComparer.Ordinal).ToArray();
        var startCopies = copies.Length == 0 ? null : new HashSet<long>(operations.OfType<ResidenceChangedFact>()
            .Where(f => f.Entered && f.Sequence < openingEnd).Reverse().Take(copies.Length).Select(f => f.Sequence));
        int copy = 0;
        var prepared = new List<DeckOperation>(operations.Count);
        var unknownDepartures = new Dictionary<int, (long Sequence, int Index)>();
        // The owner sees whether its own observed cards were created; unobserved cards never read an origin.
        bool Original(int entity) => game.HistoryFacts.Origin(entity, player.Id) == true;
        // What the deck's own cards do before the first turn is known from the list: the six Essences, ten copies of the card chosen with
        // JAIL_397, and the cards that leave the deck by themselves.
        string DeclaredArrival(ResidenceChangedFact move) => move.Turn <= 1 && game.IdEntityDic.TryGetValue(move.EntityId, out var card)
            && game.IdEntityDic.TryGetValue(card[GameTag.CREATOR], out var maker) && maker.Controller == player
            && (maker.Card.Id == "JAIL_397" || maker.Card.Id == "CATA_EVENT_110" && card.Card.Id.StartsWith("CATA_EVENT_110t", StringComparison.Ordinal)) ? card.Card.Id : null;
        // BE_143 copies every Holy spell of the deck into it: the player knows which ones those are.
        CardPlayedFact[] ownPlays = null;
        string CopiedArrival(ResidenceChangedFact move)
        {
            if (!player.DeckCards.Any(c => c.Id == "BE_143")) return null;
            ownPlays ??= facts.Plays.Values.SelectMany(list => list).OrderBy(f => f.Sequence).ToArray();
            var play = ownPlays.LastOrDefault(f => f.Sequence < move.Sequence);
            return play is { DefinitionKnown: true } && play.Turn == move.Turn && Cards.FromAssetId(play.DbfId).Id == "BE_143"
                && game.IdEntityDic.TryGetValue(move.EntityId, out var card) && card.Card[GameTag.SPELL_SCHOOL] == 5 ? card.Card.Id : null;
        }
        string DeclaredDeparture(ResidenceChangedFact move) => move.Turn <= 1 && game.IdEntityDic.TryGetValue(move.EntityId, out var card)
            && card.Card.Id is "TIME_020" or "TIME_875t" or "CATA_EVENT_110" ? card.Card.Id : null;
        foreach (var operation in operations)
        {
            if (operation is CardPlayedFact)
            {
                // Envoy's public battlecry changes neutral slots, but never reveals their replacement identities.
                prepared.Add(new DeckOperation(DeckOperationKind.Transform, default, false));
                continue;
            }
            var move = (ResidenceChangedFact)operation;
            if (move.Entered)
            {
                Slot slot;
                if (startCopies?.Contains(move.Sequence) == true) slot = new Slot(copies[copy++], Original(move.EntityId));
                else
                {
                    var previousResidence = FactIndex.Before(facts.Residences, move.EntityId, move.Sequence);
                    var previousAppearance = FactIndex.Before(facts.Appearances, move.EntityId, move.Sequence);
                    bool hiddenSource = previousResidence != null && previousResidence.ControllerId != player.Id
                        && (previousAppearance == null || previousAppearance.Sequence < previousResidence.Sequence);
                    string definition = moveDefinitions.TryGetValue(move.Sequence, out string addition) ? addition
                        : !hiddenSource && previousAppearance != null ? Cards.FromAssetId(previousAppearance.DbfId).Id : DeclaredArrival(move) ?? CopiedArrival(move);
                    slot = new Slot(definition, definition != null && Original(move.EntityId));
                    // Looked at and put back (a Discover from the deck, a replaced card): seen only outside, so its way out was unknown.
                    // It is the same card. Else a random other card would leave the deck and this one be there twice.
                    if (definition != null && previousResidence is { Entered: false, Zone: EngineZone.DECK } && unknownDepartures.TryGetValue(move.EntityId, out var left)
                        && left.Sequence == previousResidence.Sequence)
                        prepared[left.Index] = new DeckOperation(DeckOperationKind.Remove, slot, false);
                }
                prepared.Add(new DeckOperation(DeckOperationKind.Add, slot, false));
                continue;
            }
            var destination = FactIndex.After(facts.Residences, move.EntityId, move.Sequence);
            var appearance = FactIndex.After(facts.Appearances, move.EntityId, move.Sequence);
            // A later return from an opponent's private zone cannot identify an earlier secret removal.
            bool observed = destination != null && destination.Entered && destination.Zone == EngineZone.HAND && destination.ControllerId == player.Id
                || appearance != null && (destination == null || appearance.Sequence < destination.Sequence)
                || destination == null && player.GraveyardZone.Any(c => c.Id == move.EntityId);
            string departure = moveDefinitions.TryGetValue(move.Sequence, out string frozenDeparture) ? frozenDeparture
                : appearance != null && (destination == null || appearance.Sequence < destination.Sequence) ? Cards.FromAssetId(appearance.DbfId).Id : null;
            bool departed = departure != null && Original(move.EntityId);
            bool known = (observed || moveDefinitions.ContainsKey(move.Sequence)) && departure != null;
            if (!known && DeclaredDeparture(move) is { } own) (departure, departed, known) = (own, Original(move.EntityId), true);
            bool retained = game.IdEntityDic.TryGetValue(move.EntityId, out var actor)
                && actor.Zone == player.SetasideZone && SabberStoneCore.Actions.PayloadRules.IsStored(actor);
            if (!known) unknownDepartures[move.EntityId] = (move.Sequence, prepared.Count);
            prepared.Add(new DeckOperation(DeckOperationKind.Remove, new Slot(known ? departure : null, departed), retained));
        }
        var druidPool = neutralTransforms.Count == 0 ? null : OfflineCardPools.Candidates(game, player.BaseClass,
            new OfflinePoolFilter(classMode: PoolClassMode.Exact, exactClass: CardClass.DRUID), 116495);
        return new PreparedDeckSample(initialBag, prepared.ToArray(), player.DeckZone.Count, druidPool);
    }

    internal enum DeckOperationKind { Add, Remove, Transform }
    internal readonly struct DeckOperation
    {
        internal readonly DeckOperationKind Kind;
        internal readonly Slot Slot;
        internal readonly bool Retained;
        internal DeckOperation(DeckOperationKind kind, Slot slot, bool retained)
        { Kind = kind; Slot = slot; Retained = retained; }
    }

    internal sealed class PreparedDeckSample
    {
        private const string DruidSlot = "?druid";
        private readonly Slot[] initialBag;
        private readonly DeckOperation[] operations;
        private readonly int deckCount;
        private readonly IReadOnlyList<SabberStoneCore.Model.Card> druidPool;

        internal PreparedDeckSample(Slot[] initialBag, DeckOperation[] operations, int deckCount,
            IReadOnlyList<SabberStoneCore.Model.Card> druidPool)
        {
            this.initialBag = initialBag;
            this.operations = operations;
            this.deckCount = deckCount;
            this.druidPool = druidPool;
        }

        internal bool SameAs(PreparedDeckSample other) => deckCount == other.deckCount
            && initialBag.Select(s => (s.Definition, s.Original)).SequenceEqual(other.initialBag.Select(s => (s.Definition, s.Original)))
            && operations.Select(o => (o.Kind, o.Slot.Definition, o.Slot.Original, o.Retained))
                .SequenceEqual(other.operations.Select(o => (o.Kind, o.Slot.Definition, o.Slot.Original, o.Retained)))
            && (druidPool ?? Array.Empty<Card>()).SequenceEqual(other.druidPool ?? Array.Empty<Card>());

        internal Dictionary<string, int> Replay(int seed, List<string> retained, Dictionary<string, int> originals, out bool randomized)
        {
            var bag = new List<Slot>(initialBag);
            Random random = null;
            string SampleDruid() => druidPool == null || druidPool.Count == 0 ? null
                : druidPool[(random ??= new Random(seed)).Next(druidPool.Count)].Id;
            bool Remove(string definition, bool original)
            {
                int fallback = -1;
                for (int i = 0; i < bag.Count; i++)
                {
                    if (bag[i].Definition != definition) continue;
                    if (fallback < 0) fallback = i;
                    if (bag[i].Original != original) continue;
                    fallback = i;
                    break;
                }
                if (fallback < 0) return false;
                bag.RemoveAt(fallback);
                return true;
            }
            string RemoveUnknown()
            {
                if (bag.Count == 0) return null;
                bag.Sort(Slot.Order);
                int index = (random ??= new Random(seed)).Next(bag.Count);
                string definition = bag[index].Definition;
                bag.RemoveAt(index);
                return definition == DruidSlot ? SampleDruid() : definition;
            }
            foreach (var operation in operations)
            {
                switch (operation.Kind)
                {
                    case DeckOperationKind.Transform:
                        for (int i = 0; i < bag.Count; i++)
                            if (bag[i].Definition != null && bag[i].Definition != DruidSlot && Cards.FromId(bag[i].Definition).Class == CardClass.NEUTRAL)
                                bag[i] = new Slot(DruidSlot, bag[i].Original);
                        break;
                    case DeckOperationKind.Add:
                        bag.Add(operation.Slot);
                        break;
                    case DeckOperationKind.Remove:
                        string definition = operation.Slot.Definition;
                        bool original = operation.Slot.Original;
                        if (definition != null && (Remove(definition, original)
                            || druidPool != null && druidPool.Any(c => c.Id == definition) && Remove(DruidSlot, original)
                            || Remove(null, original))) break;
                        var removed = RemoveUnknown();
                        if (operation.Retained) retained?.Add(removed);
                        break;
                }
            }
            // Counts remain observable even when a restored snapshot has no definition witness.
            while (bag.Count > deckCount) RemoveUnknown();
            var sampled = new Dictionary<string, int>(StringComparer.Ordinal);
            foreach (var slot in bag)
            {
                string definition = slot.Definition == DruidSlot ? SampleDruid() : slot.Definition;
                if (definition == null) continue;
                sampled.TryGetValue(definition, out int count);
                sampled[definition] = count + 1;
                if (slot.Original && originals != null)
                {
                    originals.TryGetValue(definition, out int originalCount);
                    originals[definition] = originalCount + 1;
                }
            }
            randomized = random != null;
            return sampled;
        }
    }
    internal readonly struct Slot
    {
        internal readonly string Definition; internal readonly bool Original;
        internal Slot(string definition, bool original) { Definition = definition; Original = original; }
        // Definitions keep the former ordinal order; the origin flag only orders equal definitions.
        internal static readonly Comparison<Slot> Order = (a, b) => {
            int order = StringComparer.Ordinal.Compare(a.Definition, b.Definition);
            return order != 0 ? order : a.Original.CompareTo(b.Original);
        };
    }
}
#endif
