using System;
using System.Collections.Generic;
using System.Linq;
using SabberStoneCore.Actions;
using SabberStoneCore.CardSets.Client.Sets;
using SabberStoneCore.Enums;
using SabberStoneCore.Model.Entities;

namespace SabberStoneCore.Model
{
    // Only the live importer creates these public observations. Never store a hidden
    // definition or a deck position. Forks share the observations, not sampled cards.
    public sealed class LiveSnapshotFacts
    {
        public int Owner, Turn, DragonCount, ImpCount;
        public int[] Damaged = Array.Empty<int>();
        public string[] PlayedSpells = Array.Empty<string>();
        public Dictionary<int, (bool Original, int Kalec, int Discount)> EnemyHand = new();

        public static Card SampleDragon(Controller player, Random random)
        {
            var pool = OfflineCardPools.Candidates(player.Game, player.BaseClass,
                DeathwingWorldbreaker.Filter(), DeathwingWorldbreaker.DbfId, PoolDestination.Deck);
            return pool[random.Next(pool.Count)];
        }

        public void ApplySpellBuff(IPlayable card)
        {
            if (!(card is Spell) || !EnemyHand.TryGetValue(card.Id, out var info)) return;
            for (int i = 0; i < info.Kalec; i++)
                Generic.AddEnchantmentBlock(card.Game, Cards.FromId("CATA_458e"), card.Controller.Hero, card);
        }

        internal LiveSnapshotFacts Remap(IReadOnlyDictionary<int, int> ids)
        {
            if (ids == null || EnemyHand.Count == 0) return this;
            var copy = (LiveSnapshotFacts)MemberwiseClone();
            copy.EnemyHand = EnemyHand.ToDictionary(p => ids.TryGetValue(p.Key, out int id) ? id : p.Key, p => p.Value);
            return copy;
        }
    }

    public sealed partial class HistoryFacts
    {
        [NonSerialized] public LiveSnapshotFacts Live;

        public void ImportLiveFacts(LiveSnapshotFacts live, IEnumerable<int> ownOriginals)
        {
            Live = live;
            _damageEpoch++;
            _initial = new Dictionary<int, int>(_initial);
            foreach (var id in ownOriginals) _initial[id] = live.Owner;
        }

        // Called after the fair projection has anonymized private entity ids.
        public void RestoreLiveHand(Controller enemy, IReadOnlyDictionary<int, int> ids)
        {
            Live = Live.Remap(ids);
            _initial = new Dictionary<int, int>(_initial);
            _unavailableOrigins = new HashSet<int>(_unavailableOrigins);
            foreach (var card in enemy.HandZone)
            {
                if (!Live.EnemyHand.TryGetValue(card.Id, out var info)) continue;
                _unavailableOrigins.Remove(card.Id);
                if (info.Original) _initial[card.Id] = enemy.Id;
                else _initial.Remove(card.Id);
                Live.ApplySpellBuff(card);
            }
        }
    }
}