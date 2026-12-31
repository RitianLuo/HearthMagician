using SabberStoneCore.Enums;
using SabberStoneCore.Actions;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

// Fair world sampling for the opponent's hidden cards.
//
// World() used to fill the opponent's unknown hand and deck from the opponent's real deck list ("list"), which a real
// player never has. The fair priors sample a plausible 30-card list for the opponent's class instead, drop the cards
// already seen, and fill the unknown slots from what remains:
//   class: the shipping GoldenPilot reply prior (CardFrequencies: SoloStone's built-in decks of that class, plus every
//          class-legal Standard card at a tiny weight);
//   meta:  the imported deck pool of that class ("I know the meta decks, not which one I am facing");
//   pool:  the same pool through SoloStone's own Bayesian deck inference (DeckInference.Table, the GoldenPilot
//          "Inferred" reply prior): pool lists of the class reweighted by the opponent's public plays (default).
// The pilot's own deck is still sampled from its own list: you know your own cards.
internal static partial class TurnValueExperiment
{
    internal static string WorldPrior = "pool";
    // Starter loaners are excluded so the pool is exactly the imported decks; a small floor keeps off-list cards possible.
    internal static readonly BrainOptions PoolBrain = new BrainOptions(replyPrior: ReplyPrior.Inferred, inferenceFloor: .02,
        excludedDecks: LocalDecks.PlayerCoreStarterDecks.Select(deck => deck.Id));

    // Installs the imported decks as the public deck population for DeckInference (both the harness and GoldenPilot).
    internal static void InstallPool(IEnumerable<ImportedDeck> decks)
    {
        var population = decks.Select(deck => new PopulationDeck("lab:" + deck.Label, deck.Hero.Class,
            deck.Main.Select(card => card?.Id).Where(id => !string.IsNullOrEmpty(id)))).ToArray();
        NpcWorldHooks.Population = () => population;
        lock (FairStatsLock) poolLists = population.ToDictionary(deck => deck.Id, deck => deck.Cards, StringComparer.Ordinal);
    }

    // Pool lists by candidate id (InstallPool), for drawing one whole opponent list per world.
    private static Dictionary<string, IReadOnlyList<string>> poolLists;
    private static readonly object FairStatsLock = new();
    private static long fairJoint, fairOverflowWorlds, fairOverflowSlots;
    private static readonly SortedDictionary<string, long> FairFallbacks = new(StringComparer.Ordinal);
    private static readonly bool FairStatsLog = Environment.GetEnvironmentVariable("HP_FAIR_STATS") == "1";

    // Pool-world counts since start: whole-list worlds and fallbacks by reason (pool_fallback_* run the legacy mixed path).
    internal static string FairWorldStats()
    {
        lock (FairStatsLock)
            return $"joint={fairJoint} overflow_worlds={fairOverflowWorlds} overflow_slots={fairOverflowSlots} " + string.Join(" ", FairFallbacks.Select(pair => $"{pair.Key}={pair.Value}"));
    }

    private static void CountFairWorld(string fallback, int overflow = 0)
    {
        lock (FairStatsLock)
        {
            if (overflow > 0) { fairOverflowWorlds++; fairOverflowSlots += overflow; }
            if (fallback == null) fairJoint++;
            else FairFallbacks[fallback] = FairFallbacks.GetValueOrDefault(fallback) + 1;
            long total = fairJoint + FairFallbacks.Values.Sum();
            if (FairStatsLog && total % 1000 == 0) Console.Error.WriteLine($"fair-world {FairWorldStats()}");
        }
    }

    private const string HoggerId = "JAIL_384";

    // The sampled list is pre-game. Account for the start effect before removing
    // known hand/play evidence, including when Hogger is already on the board.
    private static void AddHoggerCopies(List<string> deck)
    {
        if (!deck.Contains(HoggerId)) return;
        int originalSize = deck.Count;
        for (int i = 0; i < originalSize; i++)
            if (deck[i] != HoggerId && TryCard(deck[i])?[GameTag.ELITE] == 1)
                deck.Add(deck[i]);
    }

    // One world's opponent list: a pool candidate drawn by its posterior (stable id order, one draw), minus the copies
    // public evidence already accounts for, trimmed at random to the hidden slot count. Unmatched evidence (off-list,
    // transformed) takes no copy; its slot is absorbed by the trim. The fair view masks generated hidden cards (the coin,
    // cards shuffled into the deck) without their origin, so hidden slots can outnumber the copies left: the overflow
    // slots are filled from the same list with replacement (a stand-in for an unseen generated card), never from a
    // second list. Returns null and a reason only when no list can be drawn (the caller then falls back whole).
    internal static List<string> DrawJointList(IReadOnlyList<KeyValuePair<string, double>> posterior,
        IReadOnlyDictionary<string, IReadOnlyList<string>> lists, IEnumerable<string> originals, int slots, Random random,
        out string fallback) => DrawJointList(posterior, lists, originals, slots, random, out fallback, out _);

    internal static List<string> DrawJointList(IReadOnlyList<KeyValuePair<string, double>> posterior,
        IReadOnlyDictionary<string, IReadOnlyList<string>> lists, IEnumerable<string> originals, int slots, Random random,
        out string fallback, out int overflow)
    {
        fallback = null;
        overflow = 0;
        var ordered = posterior.Where(pair => pair.Value > 0).OrderBy(pair => pair.Key, StringComparer.Ordinal).ToArray();
        if (ordered.Length == 0) { fallback = "no_candidate"; return null; }
        double u = random.NextDouble() * ordered.Sum(pair => pair.Value), sum = 0;
        string pick = ordered[^1].Key;
        foreach (var pair in ordered)
        {
            sum += pair.Value;
            if (u < sum) { pick = pair.Key; break; }
        }
        if (lists == null || !lists.TryGetValue(pick, out var list) || list.Count == 0) { fallback = "unknown_candidate"; return null; }
        var remaining = list.ToList();
        AddHoggerCopies(remaining);
        foreach (string id in originals) remaining.Remove(id);
        overflow = Math.Max(0, slots - remaining.Count);
        if (overflow > 0)
        {
            // An excess slot can represent a generated card. Do not invent another Hogger.
            var extras = list.Contains(HoggerId) ? list.Where(id => id != HoggerId).ToArray() : list;
            if (extras.Count == 0) { fallback = "no_overflow_candidate"; return null; }
            for (int i = 0; i < overflow; i++) remaining.Add(extras[random.Next(extras.Count)]);
        }
        while (remaining.Count > slots) remaining.RemoveAt(random.Next(remaining.Count));
        return remaining;
    }

    // Hogger's generated copies belong to the expanded list. Only follow a creator
    // that is itself public. Fair projections can also clear private creator links.
    private static bool CountsAgainstList(IPlayable card)
    {
        if (card.Controller == card.Game.Player2 && card.Game.HistoryFacts.Live is { } live &&
            live.EnemyHand.TryGetValue(card.Id, out var slot) && !slot.Original) return false;
        int creator = card[GameTag.CREATOR];
        return creator == 0 || (card.Game.IdEntityDic.TryGetValue(creator, out var source)
            && source is IPlayable visible && visible is not Unknown
            && visible.Zone?.Type is Zone.PLAY or Zone.GRAVEYARD && visible.Card.Id == HoggerId);
    }

    // Only spells missing from the imported graveyard. A second copy still
    // held in hand must count independently. Do not add the same play twice.
    private static IEnumerable<string> MissingLiveSpells(Controller actor)
    {
        if (actor != actor.Game.Player2 || actor.Game.HistoryFacts.Live?.PlayedSpells is not { Length: > 0 } spells)
            yield break;
        var grave = actor.GraveyardZone.Where(c => c.Card.Type == CardType.SPELL && CountsAgainstList(c))
            .GroupBy(c => c.Card.Id).ToDictionary(g => g.Key, g => g.Count());
        foreach (var id in spells)
            if (grave.GetValueOrDefault(id) > 0) grave[id]--;
            else yield return id;
    }

    // Public copies accounted for by the starting list plus the start effect.
    // Skip secrets (a search may assume identities) and count each entity once.
    internal static IEnumerable<string> PublicOriginals(Controller actor)
    {
        var seen = new HashSet<int>();
        var cards = actor.HandZone.Cast<IPlayable>().Concat(actor.BoardZone.Cast<IPlayable>()).Concat(actor.GraveyardZone)
            .Concat(actor.SecretZone.Cast<IPlayable>()).Concat(actor.DeckZone)
            .Concat(actor.Hero.Weapon == null ? Enumerable.Empty<IPlayable>() : new IPlayable[] { actor.Hero.Weapon });
        foreach (var card in cards)
            if (card is not Unknown && seen.Add(card.Id) && CountsAgainstList(card) && card.Card.Collectible
                && !card.Card.IsSecret && !string.IsNullOrEmpty(card.Card.Id))
                yield return card.Card.Id;
        foreach (var id in MissingLiveSpells(actor)) yield return id;
    }

    // Cards the opponent has publicly played from its original deck (generated cards excluded): the inference evidence.
    internal static string[] PublicPlayed(Controller foe) =>
        foe.GraveyardZone.Cast<IPlayable>().Concat(foe.BoardZone.Cast<IPlayable>())
            .Concat(foe.Hero.Weapon == null ? Enumerable.Empty<IPlayable>() : new IPlayable[] { foe.Hero.Weapon })
            .Where(card => card[GameTag.CREATOR] == 0 && card.Card.Collectible && !string.IsNullOrEmpty(card.Card.Id))
            .Select(card => card.Card.Id).Concat(MissingLiveSpells(foe))
            .OrderBy(id => id, StringComparer.Ordinal).ToArray();
    private static Dictionary<CardClass, (string Id, double Weight)[]> metaTables;
    private static readonly Dictionary<CardClass, (string Id, double Weight)[]> classTables = new();

    internal static void SetMetaPopulation(IEnumerable<ImportedDeck> decks)
    {
        metaTables = decks.GroupBy(deck => deck.Hero.Class).ToDictionary(group => group.Key, group =>
        {
            int count = group.Count();
            return group.SelectMany(deck => deck.Main.Where(card => !LocalDecks.IsFabledCompanion(card.Id)))
                .GroupBy(card => card.Id).OrderBy(card => card.Key, StringComparer.Ordinal)
                .Select(card => (card.Key, card.Count() / (double)count)).ToArray();
        });
    }

    private static (string Id, double Weight)[] PriorTable(CardClass heroClass, string prior)
    {
        if (prior == "meta" && metaTables != null && metaTables.TryGetValue(heroClass, out var meta)) return meta;
        lock (classTables)
        {
            if (!classTables.TryGetValue(heroClass, out var table))
                classTables[heroClass] = table = CardFrequencies.ForOrEmpty(heroClass).Select(f => (f.CardId, f.Weight)).ToArray();
            return table;
        }
    }

    // A 30-card list drawn from expected-copy weights: each card offers a first copy (weight min(w, 1)) and, unless
    // Legendary, a second (weight w - 1); 30 copies are drawn without replacement (Efraimidis-Spirakis keys).
    private static List<string> SampleList(IReadOnlyList<(string Id, double Weight)> table, Random random, int size = 30)
    {
        var keyed = new List<(double Key, string Id)>();
        foreach (var (id, weight) in table)
        {
            var card = TryCard(id);
            if (card == null || card.Type == CardType.INVALID) continue;
            bool legendary = card.Rarity == Rarity.LEGENDARY;
            double first = Math.Min(1, weight), second = legendary ? 0 : Math.Max(0, Math.Min(1, weight - 1));
            if (first > 0) keyed.Add((Math.Pow(random.NextDouble(), 1 / first), id));
            if (second > 0) keyed.Add((Math.Pow(random.NextDouble(), 1 / second), id));
        }
        var sampled = keyed.OrderByDescending(entry => entry.Key).Take(size).Select(entry => entry.Id).ToList();
        AddHoggerCopies(sampled);
        return sampled;
    }

    private static void MaterializeFair(Game game, Controller actor, Random random, string prior = null,
        IReadOnlyDictionary<int, string> hand = null)
    {
        var live = actor == game.Player2 ? game.HistoryFacts.Live : null;
        if (live?.ImpCount > 0)
        {
            var deck = actor.DeckZone.Where(c => c is Unknown).ToList();
            for (int i = 0; i < live.ImpCount && deck.Count > 0; i++)
            {
                int pos = random.Next(deck.Count);
                ReplaceUnknown(null, game, actor, deck[pos], "CAP_400t2t");
                deck.RemoveAt(pos);
            }
        }
        void FillHand(IPlayable slot, string id)
        {
            ReplaceUnknown(null, game, actor, slot, id);
            if (live == null || !live.EnemyHand.TryGetValue(slot.Id, out var info)) return;
            var card = game.IdEntityDic[slot.Id];
            live.ApplySpellBuff(card);
            if (info.Discount > 0) SabberStoneCore.Enchants.Effects.ReduceCost(info.Discount).ApplyTo(card);
        }
        // Assumed cards by entity (AutoStoneReplyHands.cs); the drawn list below then no longer offers these copies.
        if (hand != null)
            foreach (var slot in actor.HandZone.Where(card => card is Unknown).ToArray())
                if (hand.TryGetValue(slot.Id, out string assumed)) FillHand(slot, assumed);
        // Draw all hidden slots without replacement from the same hypothesis.
        // Released cards must be real playables before the start-of-turn triggers.
        var hidden = actor.DeckZone.Where(card => card is Unknown)
            .Concat(actor.HandZone.Where(card => card is Unknown))
            .Concat(actor.SetasideZone.Where(c => c is Unknown && PayloadRules.IsStored(c)
                && game.IdEntityDic.TryGetValue(c[PayloadRules.Owner], out var host)
                && host.Card.Id is "JAIL_719e2" or "JAIL_509e")).ToArray();
        void Fill(IPlayable slot, string id)
        {
            if (live != null && slot.Zone == actor.HandZone) { FillHand(slot, id); return; }
            int owner = slot[PayloadRules.Owner], key = slot[PayloadRules.Key];
            ReplaceUnknown(null, game, actor, slot, id);
            if (owner == 0 || key == 0) return;
            var sampled = game.IdEntityDic[slot.Id];
            sampled[PayloadRules.Owner] = owner;
            sampled[PayloadRules.Key] = key;
            sampled[PayloadRules.Stored] = 1;
        }
        prior ??= WorldPrior;
        if (prior == "pool")
        {
            Dictionary<string, IReadOnlyList<string>> lists;
            lock (FairStatsLock) lists = poolLists;
            var posterior = DeckInference.Posterior(actor.BaseClass, PublicPlayed(actor), PoolBrain.ExcludedDecks);
            var cards = DrawJointList(posterior, lists, PublicOriginals(actor), hidden.Length, random, out string fallback,
                out int overflow);
            CountFairWorld(fallback == null ? null : "pool_fallback_" + fallback, overflow);
            if (overflow > 0 && Environment.GetEnvironmentVariable("HP_FAIR_DEBUG") == "1")
                Console.Error.WriteLine($"fair-overflow n={overflow} turn={game.Turn} deck_unknown={actor.DeckZone.Count(c => c is Unknown)} "
                    + $"deck_known={actor.DeckZone.Count(c => c is not Unknown)} hand_unknown={actor.HandZone.Count(c => c is Unknown)} "
                    + $"hand_known={actor.HandZone.Count(c => c is not Unknown)} originals={PublicOriginals(actor).Count()} "
                    + $"board={actor.BoardZone.Count} grave={actor.GraveyardZone.Count} top={posterior.OrderByDescending(p => p.Value).First().Key}:{posterior.Max(p => p.Value):0.00}");
            if (cards != null)
            {
                foreach (var slot in hidden)
                {
                    int index = random.Next(cards.Count);
                    string id = cards[index];
                    cards.RemoveAt(index);
                    Fill(slot, id);
                }
                return;
            }
        }
        var table = prior == "pool"
            ? DeckInference.Table(actor.BaseClass, PublicPlayed(actor), PoolBrain).Select(f => (f.CardId, f.Weight)).ToArray()
            : PriorTable(actor.BaseClass, prior);
        var pool = SampleList(table, random);
        if (pool.Count == 0) throw new InvalidOperationException($"No fair prior for {actor.BaseClass}.");
        var observed = actor.HandZone.Where(card => card is not Unknown).Concat(actor.BoardZone.Cast<IPlayable>())
            .Concat(actor.GraveyardZone).Concat(actor.SecretZone).Select(card => card.Card.Id);
        foreach (string card in observed) pool.Remove(card);
        if (live != null)
            foreach (string card in MissingLiveSpells(actor)) pool.Remove(card);
        foreach (var slot in hidden)
        {
            if (pool.Count == 0) pool = SampleList(table, random);
            int index = random.Next(pool.Count);
            string id = pool[index];
            pool.RemoveAt(index);
            Fill(slot, id);
        }
    }
}
