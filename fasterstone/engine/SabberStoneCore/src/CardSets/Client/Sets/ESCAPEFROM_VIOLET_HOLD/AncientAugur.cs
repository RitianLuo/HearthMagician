using System.Linq;
using SabberStoneCore.Actions;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.SimpleTasks;

namespace SabberStoneCore.CardSets.Client.Sets
{
    internal static class AncientAugur
    {
        internal const int DbfId = 125878;
        // How often the card has been in this hand. 0 = unknown: a fair view may not ask since when the opponent holds a card.
        private static int Stays(Game g, IPlayable card) => g.HistoryFacts.ProjectedAwayFrom(card.Controller.Id) ? 0
            : g.HistoryFacts.Query.Residences(card.Id, Zone.HAND).Count();
        internal static void Configure(Card card)
        {
            card.Implemented = true; card.ExcludeFromLegacyRandomPools = true;
            card.Power = new Power { PowerTask = new DecisionBattlecryTask("client/JAIL_303/v1",
                new DiscoverThenContinueTask(DiscoverEntitySource.EnemyHand),
                new CustomTask((g, c, s, t, stack) => {
                    var chosen = stack.Playables?.LastOrDefault();
                    if (chosen == null) return;
                    var actor = Enchantment.GetInstance(c, (IPlayable)s, s, Cards.FromId("JAIL_303e"));
                    actor[DiscoverRealRules.BoundEntity] = chosen.Id;
                    actor[DiscoverRealRules.WatchedController] = chosen.Controller.Id;
                    actor[DiscoverRealRules.WatchedTurn] = Stays(g, chosen);
                })) };
        }
        internal static void ConfigureDeathrattle(Card card)
        {
            card.Implemented = true;
            card.Power = new Power { DeathrattleTask = new CustomTask((g, c, s, t, stack) => {
                var actor = t as Enchantment ?? s as Enchantment;
                if (actor == null || !g.IdEntityDic.TryGetValue(actor[DiscoverRealRules.BoundEntity], out var chosen)) return;
                var owner = g.ControllerById(actor[DiscoverRealRules.WatchedController]);
                if (chosen.Zone != owner.HandZone) return;
                int stays = Stays(g, chosen), watched = actor[DiscoverRealRules.WatchedTurn];
                if (stays == 0 || watched == 0 || stays == watched) Generic.DiscardBlock(owner, chosen);
            }) };
        }
    }
}
