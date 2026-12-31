using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

internal static partial class TurnValueExperiment
{
    // Feature layout 9: which card did something to this card that its own attributes do not show, or only as an enchantment
    // without a row in the effect table. Each hint names the card that did it; its text and effect row say what will happen.

    // Enchantments on the card itself.
    private static readonly Dictionary<string, string> AutoAttachedBy = new(StringComparer.Ordinal)
    {
        ["CATA_496e"] = "CATA_496",   // Cursed Chains: the minion goes back
        ["JAIL_987e"] = "JAIL_987",   // Low Security Wing: locked until another card is played
        ["CATA_215e"] = "CATA_215", ["EDR_234e2"] = "EDR_234", ["EDR_526e"] = "EDR_526", // locked for a time
    };

    // Temporary: discarded at the end of the turn, whichever card made it so. Named after the most common one.
    private const string AutoTemporaryCard = "TLC_451";

    /// <summary>(card, who did it) for all cards of both players this player may know about; null if there are none.</summary>
    private static List<(int Entity, string Card)> AutoBindings(Game game, Controller viewer)
    {
        List<(int Entity, string Card)> found = null;
        foreach (var player in new[] { viewer, viewer.Opponent })
        {
            if (player.AppliedEnchantments is { Count: > 0 } effects)
                foreach (var effect in effects)
                    switch (effect.Card.Id)
                    {
                        case "BE_EVENT_103e": // Treasure Fiend: play one, the other is discarded
                            int first = effect[GameTag.TAG_SCRIPT_DATA_NUM_1], second = effect[GameTag.TAG_SCRIPT_DATA_NUM_2];
                            if (InHand(player, first) && InHand(player, second)) { Add(first, "BE_EVENT_103"); Add(second, "BE_EVENT_103"); }
                            break;
                        case "TLC_464e" or "TLC_515e": // maps: played this turn, it brings another of the offers
                            if (effect[DiscoverRealRules.WatchedTurn] == game.Turn && effect[DiscoverRealRules.Pending] == 0)
                                AddInHand(player, effect[DiscoverRealRules.WatchedEntity], effect.Card.Id[..^1]);
                            break;
                        case "TLC_435e" or "TLC_442e" or "TLC_900e":
                            AddInHand(player, effect[GameTag.TAG_SCRIPT_DATA_NUM_1], effect.Card.Id[..^1]);
                            break;
                    }
            for (int i = 0; i < player.BoardZone.Count; i++)
            {
                var minion = player.BoardZone[i];
                if (minion.AppliedEnchantments is not { Count: > 0 } attached) continue;
                foreach (var effect in attached)
                    if (effect.Card.Id == "TLC_603e") // Platysaur: its death discards the card it drew
                        AddInHand(player, effect[GameTag.TAG_SCRIPT_DATA_NUM_1], "TLC_603");
                    else if (effect.Card.Id == "JAIL_303e") // Ancient Augur: its death discards the chosen card; its owner does not know which
                    {
                        if (effect[DiscoverRealRules.WatchedController] == viewer.Opponent.Id)
                            AddInHand(viewer.Opponent, effect[DiscoverRealRules.BoundEntity], "JAIL_303");
                    }
                    else if (AutoAttachedBy.TryGetValue(effect.Card.Id, out string by)) Add(minion.Id, by);
            }
        }
        for (int i = 0; i < viewer.HandZone.Count; i++)
        {
            var card = viewer.HandZone.ReadSlot(i);
            if (TemporaryRules.IsTemporary(card)) Add(card.Id, AutoTemporaryCard);
            if (card.AppliedEnchantments is { Count: > 0 } attached)
                foreach (var effect in attached)
                    if (AutoAttachedBy.TryGetValue(effect.Card.Id, out string by)) Add(card.Id, by);
        }
        return found;

        bool InHand(Controller player, int id)
        {
            if (id <= 0) return false;
            for (int i = 0; i < player.HandZone.Count; i++)
                if (player.HandZone.ReadSlot(i).Id == id) return true;
            return false;
        }

        void AddInHand(Controller player, int id, string card)
        {
            if (InHand(player, id)) Add(id, card);
        }

        void Add(int entity, string card) => (found ??= []).Add((entity, card));
    }

    private static bool AutoIsBound(List<(int Entity, string Card)> bindings, int entity)
    {
        if (bindings != null)
            foreach (var binding in bindings)
                if (binding.Entity == entity) return true;
        return false;
    }

    /// <summary>Adds the hints for this card. They come last; a full list gives up its last other part for each.</summary>
    private static (string[] CompIds, int[] CompRoles) WithBindings((string[] CompIds, int[] CompRoles) components,
        List<(int Entity, string Card)> bindings, int entity)
    {
        if (!AutoIsBound(bindings, entity)) return components;
        var hints = bindings.Where(b => b.Entity == entity).Select(b => b.Card).Distinct().Take(AutoMaxComp).ToArray();
        int kept = Math.Min(components.CompIds?.Length ?? 0, AutoMaxComp - hints.Length);
        return ([.. (components.CompIds ?? []).Take(kept), .. hints],
            [.. (components.CompRoles ?? []).Take(kept), .. Enumerable.Repeat((int)CompBound, hints.Length)]);
    }
}
