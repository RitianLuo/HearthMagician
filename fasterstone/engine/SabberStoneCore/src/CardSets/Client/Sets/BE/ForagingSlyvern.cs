using SabberStoneCore.Actions;
using SabberStoneCore.Enchants;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.SimpleTasks;
using System;

namespace SabberStoneCore.CardSets.Client.Sets
{
    internal static class ForagingSlyvern
    {
        internal const int DbfId = 134936;
        internal static void Configure(Card card)
        {
            card.Implemented = true;
            card.ExcludeFromLegacyRandomPools = true;
            card.Power = new Power { DeathrattleTask = new CustomTask((g, c, s, t, stack) => {
                // Hand of Infinity gives 2147483647 Attack. 1000 draws already empty any deck and kill by fatigue.
                int count = Math.Clamp(((Minion)s).AttackDamage, 0, 1000);
                for (int i = 0; i < count; i++) Generic.Draw(c);
            }) };
        }

    }
}
