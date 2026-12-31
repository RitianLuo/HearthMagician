using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Model.HistoryIndex;

internal static partial class TurnValueExperiment
{
    private sealed class OpeningSlots
    {
        private readonly int[][] before = new int[3][];
        public readonly Dictionary<int, (int Kind, long Sequence)> Origin = new();

        public void Observe(Game game)
        {
            for (int seat = 1; seat <= 2; seat++)
            {
                var player = Seat(game, seat);
                if (before[seat] == null)
                {
                    if (game.Step == Step.BEGIN_MULLIGAN && player.Choice?.Choices is { } offers)
                        before[seat] = player.HandZone.Select(c => offers.Contains(c.Id) ? c.Id : 0).ToArray();
                    continue;
                }
                if (player.Choice?.ChoiceAction == ChoiceAction.HAND) continue;
                for (int i = 0; i < Math.Min(before[seat].Length, player.HandZone.Count); i++)
                    if (before[seat][i] != 0)
                    {
                        int id = player.HandZone.ReadSlot(i).Id;
                        // A later bounce or redraw of the same entity supersedes its opening history.
                        long seq = game.HistoryFacts.Query.HandEntries().LastOrDefault(f => f.EntityId == id)?.Sequence ?? 0;
                        // Game.Deal puts the non-replaceable Coin in the fifth slot.
                        bool coin = player != game.FirstPlayer && before[seat].Length == 5 &&
                                    i == 4 && id == before[seat][i];
                        Origin[id] = (coin ? 4 : id == before[seat][i] ? 7 : 8, seq);
                    }
                before[seat] = Array.Empty<int>();
            }
        }
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<string, int> GeneratedKinds = new(StringComparer.Ordinal);
    private static int GeneratedKind(string source) => source == null ? 4 : GeneratedKinds.GetOrAdd(source, ReadGeneratedKind);
    private static int ReadGeneratedKind(string source)
    {
        // Hints from the visible generator only. Never inspect hidden Discover selections.
        var text = Cards.FromId(source)?.Text ?? "";
        bool discover = text.Contains("Discover", StringComparison.OrdinalIgnoreCase);
        bool copy = text.Contains("copy", StringComparison.OrdinalIgnoreCase);
        bool random = text.Contains("random", StringComparison.OrdinalIgnoreCase);
        if (discover && !copy && !random) return 10;
        if (copy && !discover && !random) return 11;
        if (random && !copy && !discover) return 12;
        return 4;
    }

    private static readonly ulong HandTokenKinds = HistoryKinds<ResidenceChangedFact>.Mask | HistoryKinds<CardPlayedFact>.Mask
        | HistoryKinds<MinionSummonedFact>.Mask | HistoryKinds<MinionDiedFact>.Mask | HistoryKinds<HandEnteredFact>.Mask;

    private sealed class HandTokenScratch
    {
        internal readonly Dictionary<int, HandEnteredFact> Latest = [];
        internal readonly Dictionary<int, string> Faces = [], Sources = [];
    }
    [ThreadStatic] private static HandTokenScratch handTokenScratch;

    // AUTOSTONE_HAND_INDEX=scan: scan the whole history for every state. =check: read both ways and compare.
    private static readonly string HandIndexMode = Environment.GetEnvironmentVariable("AUTOSTONE_HAND_INDEX") ?? "";
    internal static long HandIndexChecks;

    // hidden: the ids ReadableAutoHistory hides from this player, when the caller already has them.
    private static IEnumerable<AutoToken> PublicHandTokens(Game game, Controller controller, OpeningSlots opening,
        HashSet<int> hidden = null, List<(int Entity, string Card)> bindings = null)
    {
        if (controller.Opponent.HandZone.Count == 0) return [];
        var visible = AutoFairView(game, controller, hidden);
        var index = HandIndexMode == "scan" ? null : HandHistory.For(game.HistoryFacts);
        var tokens = HandTokens(game, controller, opening, visible, index, bindings);
        if (HandIndexMode != "check" || index == null) return tokens;
        var indexed = tokens.ToArray();
        if (JsonSerializer.Serialize(indexed, AutoJson) !=
            JsonSerializer.Serialize(HandTokens(game, controller, opening, visible, null, bindings).ToArray(), AutoJson))
            throw new InvalidOperationException($"Hand tokens: the index differs from a scan (player {controller.PlayerId}, turn {game.Turn}).");
        Interlocked.Increment(ref HandIndexChecks);
        return indexed;
    }

    private static IEnumerable<AutoToken> HandTokens(Game game, Controller controller, OpeningSlots opening,
        FairFactView visible, HandHistory index, List<(int Entity, string Card)> bindings)
    {
        var opponent = controller.Opponent;
        var history = game.HistoryFacts;
        var revealed = PublicHandKnowledge.Read(game, opponent, visible, history: index);
        // Taken for this enumeration only; one that is not finished simply leaves the next to make its own.
        var scratch = handTokenScratch ?? new HandTokenScratch();
        handTokenScratch = null;
        var (latest, faces, sources) = (scratch.Latest, scratch.Faces, scratch.Sources);
        HandEnteredFact firstEntry = null;
        bool coinReplaced = false;
        if (index != null)
        {
            firstEntry = index.FirstEntry(opponent.Id);
            coinReplaced = index.CoinReplaced(opponent.Id, visible);
            foreach (var card in opponent.HandZone)
                if (card.Id > 0 && index.LastEntry(card.Id, opponent.Id) is { } entry)
                {
                    latest[card.Id] = entry;
                    if (visible.SourceId(entry) is > 0 and var origin && index.Appearance(origin, entry.Sequence, visible, forms: false) is { } creator)
                        sources[card.Id] = creator;
                }
        }
        else foreach (var fact in history.Scan(HandTokenKinds))
        {
            if (fact is ResidenceChangedFact move && move.Entered && move.Zone is Zone.DECK or Zone.SECRET)
                faces.Remove(move.EntityId);
            if (fact is CardPlayedFact or MinionSummonedFact or MinionDiedFact && fact is HistoryCardFact { EntityId: > 0 } actor &&
                visible.Knows(actor) && Cards.FromAssetId(actor.DbfId) is { IsSecret: false } face)
            {
                faces[actor.EntityId] = face.Id;
                if (actor is CardPlayedFact && actor.ControllerId == opponent.Id && face.Id == HandHistory.CoinReplacement)
                    coinReplaced = true;
            }
            if (fact is not HandEnteredFact entry || entry.ControllerId != opponent.Id || entry.EntityId <= 0)
                continue;
            firstEntry ??= entry;
            latest[entry.EntityId] = entry;
            sources.Remove(entry.EntityId);
            if (visible.SourceId(entry) is > 0 and var origin && faces.TryGetValue(origin, out var creator))
                sources[entry.EntityId] = creator;
        }
        // Both players mulligan at once, but the engine asks one after the other. Until this player is done too, the hand
        // of an opponent who already answered looks as it was dealt: no kept / replaced marks (autostone-mulligan-verify).
        var dealt = opponent.Choice == null && controller.Choice?.ChoiceType == ChoiceType.MULLIGAN
            ? firstEntry : null;
        for (int slot = 0; slot < opponent.HandZone.Count; slot++)
        {
            // A raw entity ID is only a local join key. Never read the face-down definition or cost.
            int id = opponent.HandZone.ReadSlot(slot).Id;
            var attrs = new float[AutoAttrWidth];
            latest.TryGetValue(id, out var entry);
            sources.TryGetValue(id, out var source);
            // The Coin stays public: Game.Deal puts it in the fifth slot of the player who goes second.
            bool masked = dealt != null && !(slot == 4 && opponent != game.FirstPlayer);
            if (masked) (entry, source) = (dealt, null);
            int kind = 6;
            if (entry != null)
            {
                attrs[0] = 1;
                attrs[1] = entry.Turn / 64f;
                attrs[2] = Math.Max(0, game.Turn - entry.Turn) / 64f;
                if (entry.FromZone == Zone.PLAY) kind = 5;
                else if (entry.EntryKind == HistoryHandEntryKind.TurnStartDraw) kind = 9;
                else if (entry.EntryKind == HistoryHandEntryKind.Draw || entry.FromZone == Zone.DECK) kind = 3;
                else if (entry.EntryKind == HistoryHandEntryKind.Generated) kind = GeneratedKind(source);
            }
            string publicId = null;
            if (!masked && opening != null && opening.Origin.TryGetValue(id, out var initial) &&
                initial.Sequence == (entry?.Sequence ?? 0))
            {
                kind = initial.Kind;
                if (kind == 4 && !coinReplaced) publicId = "GAME_005";
                attrs[0] = 1;
                attrs[1] = 0;
                attrs[2] = game.Turn / 64f;
            }
            attrs[kind] = 1;
            if (!masked && revealed.TryGetValue(id, out var reveal) && reveal.OpaqueQuest == null &&
                !string.IsNullOrEmpty(reveal.Id) && Cards.FromId(reveal.Id) is { } printed)
            {
                publicId = reveal.Id;
                attrs[14] = (reveal.Cost - printed.Cost) / 10f;
            }
            attrs[13] = publicId == null ? 0 : 1;
            AutoHandSourceStats.Count(kind, source != null, publicId != null);
            var (ids, roles) = WithBindings((new[] { publicId ?? "", source ?? "" }, new int[] { 0, CompCreator }), bindings, id);
            yield return new AutoToken("__PUBLIC_OPP_HAND__", 0, slot, attrs, ids, roles);
        }
        latest.Clear();
        faces.Clear();
        sources.Clear();
        handTokenScratch = scratch;
    }
}
