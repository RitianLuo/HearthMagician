#if ENGINE_SOURCE
using System;
using EngineZone = SabberStoneCore.Enums.Zone;
using System.Collections.Generic;
using System.Linq;
using System.Reflection;
using System.Text.RegularExpressions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Model.HistoryIndex;
using SabberStoneCore.Kettle;
using SabberStoneCore.Tasks.SimpleTasks;

// What the fair view of one player (HistoryFacts.ProjectForFairView) shows of the authoritative facts, answered per fact:
// building the whole view copies every fact of the match. Viewer and hidden ids (CollectHiddenForFairView) decide it, or a
// view that was already built.
internal readonly struct FairFactView
{
    private readonly HistoryFacts projected;
    private readonly Controller viewer;
    private readonly HashSet<int> hidden;
    internal FairFactView(HistoryFacts projected) { this.projected = projected; viewer = null; hidden = null; }
    internal FairFactView(Controller viewer, HashSet<int> hidden) { projected = null; this.viewer = viewer; this.hidden = hidden; }
    internal HistoryFacts Projected => projected;
    // Plays, summons and deaths only: transferred cards follow rules of their own.
    internal bool Knows(HistoryCardFact fact) => projected == null ? !HistoryFacts.IsPrivateDefinition(fact, viewer, hidden)
        : fact.Sequence <= projected.Count && projected.RecordAt(fact.Sequence) is HistoryCardFact { DefinitionKnown: true };
    internal int SourceId(HandEnteredFact fact) => projected == null ? hidden.Contains(fact.SourceId) ? 0 : fact.SourceId
        : projected.RecordAt(fact.Sequence) is HandEnteredFact shown ? shown.SourceId : 0;
}

// The facts that decide what a hand card's public past is, by entity. It serves both players: what one of them may know is
// asked of each fact (FairFactView). The store only grows, so each reading adds the new facts.
internal sealed class HandHistory
{
    private static readonly ulong kinds = HistoryKinds<ResidenceChangedFact>.Mask | HistoryKinds<CardPlayedFact>.Mask
        | HistoryKinds<MinionSummonedFact>.Mask | HistoryKinds<MinionDiedFact>.Mask | HistoryKinds<MinionFormChangedFact>.Mask
        | HistoryKinds<HandEnteredFact>.Mask;
    // The live game of this thread. A history seen once (a search branch) is scanned; its index would serve nobody else.
    [ThreadStatic] private static HandHistory current;
    [ThreadStatic] private static WeakReference<HistoryFacts> last;
    private readonly HistoryFacts store;
    private int count;
    private HistoryFact newest;
    private readonly Dictionary<int, List<HistoryFact>> appearances = new Dictionary<int, List<HistoryFact>>();
    private readonly Dictionary<int, List<HandEnteredFact>> entries = new Dictionary<int, List<HandEnteredFact>>();
    // Each controller's first entry, and the plays of the card that replaces The Coin.
    private readonly Dictionary<int, HandEnteredFact> firstEntries = new Dictionary<int, HandEnteredFact>();
    private readonly List<CardPlayedFact> coinReplacements = new List<CardPlayedFact>();
    internal const string CoinReplacement = "JAIL_504";
    private HandHistory(HistoryFacts store) { this.store = store; }

    // Null: read the history itself.
    internal static HandHistory For(HistoryFacts store)
    {
        if (current != null && current.store == store && !current.Continues()) current = new HandHistory(store);
        if (current?.store != store)
        {
            if (last == null) last = new WeakReference<HistoryFacts>(store);
            else if (!last.TryGetTarget(out var seen) || seen != store) last.SetTarget(store);
            else current = new HandHistory(store);
            if (current?.store != store) return null;
        }
        current.Extend();
        return current;
    }

    private bool Continues() => count == 0 || store.Count >= count && store.RecordAt(count) == newest;

    private void Extend()
    {
        if (count == 0) foreach (var fact in store.Scan(kinds)) Add(fact);
        else for (long sequence = count + 1; sequence <= store.Count; sequence++) Add(store.RecordAt(sequence));
        count = store.Count;
        newest = count == 0 ? null : store.RecordAt(count);
    }

    private void Add(HistoryFact fact)
    {
        if (fact is ResidenceChangedFact residence)
        {
            if (residence.Entered && (residence.Zone == EngineZone.DECK || residence.Zone == EngineZone.SECRET))
                Append(appearances, residence.EntityId, fact);
        }
        else if (fact is CardPlayedFact || fact is MinionSummonedFact || fact is MinionDiedFact)
        {
            Append(appearances, ((HistoryCardFact)fact).EntityId, fact);
            if (fact is CardPlayedFact play && play.EntityId > 0 && Cards.FromAssetId(play.DbfId)?.Id == CoinReplacement) coinReplacements.Add(play);
        }
        else if (fact is MinionFormChangedFact form) Append(appearances, form.NewEntityId, fact);
        else if (fact is HandEnteredFact entry)
        {
            Append(entries, entry.EntityId, entry);
            if (entry.EntityId > 0) firstEntries.TryAdd(entry.ControllerId, entry);
        }
    }

    private static void Append<T>(Dictionary<int, List<T>> lists, int entity, T fact)
    {
        if (!lists.TryGetValue(entity, out var list)) lists.Add(entity, list = new List<T>(2));
        list.Add(fact);
    }

    internal HandEnteredFact FirstEntry(int controller) => firstEntries.TryGetValue(controller, out var entry) ? entry : null;

    internal HandEnteredFact LastEntry(int entity, int controller)
    {
        if (entries.TryGetValue(entity, out var list))
            for (int i = list.Count - 1; i >= 0; i--)
                if (list[i].ControllerId == controller) return list[i];
        return null;
    }

    internal bool LeftHandAfter(int entity, long sequence)
    {
        if (appearances.TryGetValue(entity, out var list))
            for (int i = list.Count - 1; i >= 0 && list[i].Sequence > sequence; i--)
                if (list[i] is ResidenceChangedFact) return true;
        return false;
    }

    // The card the viewer last saw this entity as, before the given fact. forms: also count transformations of a minion.
    internal string Appearance(int entity, long before, FairFactView view, bool forms)
    {
        if (appearances.TryGetValue(entity, out var list))
            for (int i = list.Count - 1; i >= 0; i--)
            {
                var fact = list[i];
                if (fact.Sequence >= before) continue;
                if (fact is ResidenceChangedFact) return null;
                if (fact is MinionFormChangedFact form)
                {
                    if (forms) return Cards.FromAssetId(form.NewDefinition.DbfId).Id;
                    continue;
                }
                var actor = (HistoryCardFact)fact;
                if (!view.Knows(actor)) continue;
                var definition = Cards.FromAssetId(actor.DbfId);
                // Casting/playing a Secret is face down. Summons and non-Secret plays are public.
                if (!definition.IsSecret) return definition.Id;
            }
        return null;
    }

    internal bool CoinReplaced(int controller, FairFactView view)
    {
        foreach (var play in coinReplacements)
            if (play.ControllerId == controller && view.Knows(play) && !Cards.FromAssetId(play.DbfId).IsSecret) return true;
        return false;
    }
}

// Reconstruct only public observations, never the definition/cost/enchantments of a face-down hand actor.
internal static class PublicHandKnowledge
{
    internal sealed class Card
    {
        internal string Id;
        internal int Cost;
        internal string OpaqueQuest;
        // Publicly known minions this card holds, and the enchantment that holds them (death-held).
        internal string[] Captured;
        internal string CaptureEffect;
    }
    private static readonly FieldInfo generatedCard = typeof(AddCardTo).GetField("_card", BindingFlags.Instance | BindingFlags.NonPublic);
    private static readonly Regex discount = new Regex(@"costs?\s*\((\d+)\)\s*(less|more)", RegexOptions.IgnoreCase);
    [ThreadStatic] private static Dictionary<int, string> appearanceScratch;
    private static readonly ulong handKinds = HistoryKinds<ResidenceChangedFact>.Mask | HistoryKinds<CardPlayedFact>.Mask
        | HistoryKinds<MinionSummonedFact>.Mask | HistoryKinds<MinionDiedFact>.Mask | HistoryKinds<MinionFormChangedFact>.Mask
        | HistoryKinds<HandEnteredFact>.Mask;
    internal static Dictionary<int, Card> Read(SabberStoneCore.Model.Game game, Controller enemy, HistoryFacts publicHistory, bool captures = false) =>
        Read(game, enemy, new FairFactView(publicHistory), captures);
    // history: the index of these facts, if there is one. It gives the same cards (in another order) without a scan.
    internal static Dictionary<int, Card> Read(SabberStoneCore.Model.Game game, Controller enemy, FairFactView view, bool captures = false,
        HandHistory history = null)
    {
        if (captures && view.Projected == null) throw new ArgumentException("Captured cards need a built fair view.");
        var known = new Dictionary<int, Card>();
        var appearances = appearanceScratch ?? new Dictionary<int, string>();
        appearanceScratch = null;
        // Quest components and completed quests are public even when they were installed rather than played.
        var quests = enemy.SecretZone.Cast<IPlayable>().Concat(enemy.GraveyardZone)
            .Where(c => c.Card.IsQuest).ToDictionary(c => c.Id, c => c.Card.Id);
        if (history != null)
            foreach (var held in enemy.HandZone)
            {
                var entry = history.LastEntry(held.Id, enemy.Id);
                if (entry != null && !history.LeftHandAfter(held.Id, entry.Sequence)
                    && Entered(entry, id => history.Appearance(id, entry.Sequence, view, forms: true)) is Card card) known[held.Id] = card;
            }
        else foreach (var fact in game.HistoryFacts.Scan(handKinds)) {
            if (fact is ResidenceChangedFact residence && residence.Entered
                && (residence.Zone == EngineZone.DECK || residence.Zone == EngineZone.SECRET)) {
                known.Remove(residence.EntityId); appearances.Remove(residence.EntityId);
            }
            if ((fact is CardPlayedFact || fact is MinionSummonedFact || fact is MinionDiedFact) && view.Knows((HistoryCardFact)fact)) {
                var actor = (HistoryCardFact)fact;
                var definition = Cards.FromAssetId(actor.DbfId);
                // Casting/playing a Secret is face down. Summons and non-Secret plays are public.
                if (!definition.IsSecret) appearances[actor.EntityId] = definition.Id;
            }
            if (fact is MinionFormChangedFact form) appearances[form.NewEntityId] = Cards.FromAssetId(form.NewDefinition.DbfId).Id;
            if (!(fact is HandEnteredFact hand) || hand.ControllerId != enemy.Id) continue;
            known.Remove(hand.EntityId);
            if (Entered(hand, id => appearances.TryGetValue(id, out string seen) ? seen : null) is Card card) known[hand.EntityId] = card;
        }
        // What this entry tells about the card, given what each entity was last seen as.
        Card Entered(HandEnteredFact hand, Func<int, string> appearance) {
            string id = null, opaqueQuest = null;
            if (hand.EntryKind == HistoryHandEntryKind.Generated && quests.TryGetValue(hand.SourceId, out string quest)) {
                var recipe = QuestValue.For(quest);
                if (recipe != null && recipe.Reward != "TLC_426e") {
                    id = recipe.Reward;
                    if (id == "ICC_828t") opaqueQuest = quest;
                }
            }
            if (hand.FromZone == EngineZone.PLAY || hand.FromZone == EngineZone.GRAVEYARD) id = appearance(hand.EntityId);
            if (id == null && hand.EntryKind == HistoryHandEntryKind.Generated && appearance(hand.SourceId) is string creator) {
                // A fixed public generator (Mukla, etc.) reveals the product by its rules, unlike Discover/random draws.
                // shortcut: custom generator recipes need explicit public observations before their products become known.
                var task = Cards.FromId(creator).Power?.PowerTask as AddCardTo;
                if (task != null) id = ((SabberStoneCore.Model.Card)generatedCard.GetValue(task)).Id;
            }
            if (id == null) return null;
            int cost = Cards.FromId(id).Cost;
            if (hand.FromZone == EngineZone.PLAY && appearance(hand.SourceId) is string source) {
                var match = discount.Match((Cards.FromId(source).Text ?? "").Replace('_', ' '));
                if (match.Success) cost = Math.Max(0, cost + int.Parse(match.Groups[1].Value)
                    * (match.Groups[2].Value.Equals("less", StringComparison.OrdinalIgnoreCase) ? -1 : 1));
            }
            return new Card { Id = id, Cost = cost, OpaqueQuest = opaqueQuest };
        }
        appearances.Clear();
        appearanceScratch = appearances;
        // Incremental, branch-local observations survive cold forks without rescanning packet history.
        foreach (var actor in enemy.HandZone)
            if (game.PowerHistory != null && game.PowerHistory.TryGetPublicHandReveal(actor.Id, enemy.PlayerId, out string id, out int cost))
                known[actor.Id] = new Card { Id = id, Cost = cost };
        foreach (var reward in QuestRewards(game, enemy)) known[reward.Key] = reward.Value;
        var handIds = new HashSet<int>(enemy.HandZone.Select(c => c.Id));
        foreach (int id in known.Keys.Where(id => !handIds.Contains(id)).ToArray()) known.Remove(id);
        foreach (var card in enemy.HandZone)
            if (card[GameTag.REVEALED] != 0) known[card.Id] = new Card { Id = card.Card.Id, Cost = card[GameTag.COST] };
        if (captures)
        {
            var publicCards = view.Projected.Query.Events<HistoryCardFact>().Where(f => f.DefinitionKnown).ToArray();
            foreach (var card in enemy.HandZone) {
                // A holder's rules name its product (Slime 'em: "Each player gets a 3-Cost spell that resummons theirs"), so it
                // is public once its generator was seen played and every captured minion was seen. Anything less stays hidden.
                if (!DeathMeasures.Holds(card.Card.Id)) continue;
                var held = card.AppliedEnchantments?.Where(e => e.CapturedCard != null && e.CapturedCard.Type == CardType.MINION).ToArray();
                if (held == null || held.Length == 0) continue;
                // Live snapshots attach the public board reconstruction to the revealed spell
                // itself. Simulated spells have a separate creator and need history proof.
                bool liveSpell = card.Card.Id == "CAP_805t" && card[GameTag.REVEALED] != 0
                    && held.All(e => e.Card.Id == "CAP_805e" && e.Creator?.Id == card.Id);
                if (!liveSpell && (!publicCards.Any(f => f is CardPlayedFact && f.EntityId == held[0].Creator?.Id)
                    || !held.All(e => publicCards.Any(f => f.DbfId == e.CapturedCard.AssetId)))) continue;
                known[card.Id] = new Card { Id = card.Card.Id, Cost = card[GameTag.COST],
                    Captured = held.Select(e => e.CapturedCard.Id).ToArray(), CaptureEffect = held[0].Card.Id };
            }
        }
        return known;
    }

    private static Dictionary<int, Card> QuestRewards(SabberStoneCore.Model.Game game, Controller enemy)
    {
        var quests = enemy.SecretZone.Cast<IPlayable>().Concat(enemy.GraveyardZone).Where(c => c.Card.IsQuest)
            .ToDictionary(c => c.Id, c => new { Recipe = QuestValue.For(c.Card.Id), Total = c[GameTag.QUEST_PROGRESS_TOTAL] });
        var result = new Dictionary<int, Card>();
        if (quests.Count == 0) return result;
        var completed = new HashSet<int>(); var pending = new Queue<(string Reward, string Quest)>();
        foreach (var packet in game.PowerHistory?.Full ?? Enumerable.Empty<IPowerHistoryEntry>()) {
            if (packet is PowerHistoryChangeEntity changed) result.Remove(changed.Entity.Id);
            if (packet is PowerHistoryTagChange tag) {
                if (tag.Tag == GameTag.QUEST_PROGRESS && quests.TryGetValue(tag.EntityId, out var quest)
                    && quest.Recipe != null && quest.Total > 0 && tag.Value >= quest.Total
                    && quest.Recipe.Reward != "TLC_426e"
                    && completed.Add(tag.EntityId)) pending.Enqueue((quest.Recipe.Reward, quest.Recipe.Id));
                if (tag.Tag == GameTag.CONTROLLER || tag.Tag == GameTag.ZONE && tag.Value != (int)EngineZone.HAND) result.Remove(tag.EntityId);
            }
            // Completion publicly promises a fixed card. The engine delivers queued quest rewards before
            // later hand-entry effects. Read only public identity/controller/zone, never the hidden Name or tags.
            if (!(packet is PowerHistoryFullEntity full) || pending.Count == 0
                || !full.Entity.Tags.TryGetValue(GameTag.CONTROLLER, out int controller) || controller != enemy.PlayerId
                || !full.Entity.Tags.TryGetValue(GameTag.ZONE, out int zone) || zone != (int)EngineZone.HAND) continue;
            var promise = pending.Dequeue(); string id = promise.Reward;
            result[full.Entity.Id] = new Card { Id = id, Cost = Cards.FromId(id).Cost, OpaqueQuest = id == "ICC_828t" ? promise.Quest : null };
            // The public halves automatically combine when both are held; no Discover selection is inspected.
            string other = id == "TLC_817t3" ? "TLC_817t4" : id == "TLC_817t4" ? "TLC_817t3" : null;
            if (other != null && result.Values.Any(c => c.Id == other)) pending.Enqueue(("TLC_817t5", promise.Quest));
        }
        return result;
    }
}
#endif
