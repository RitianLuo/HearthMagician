using System;
using System.Collections.Generic;
using System.Linq;
using SabberStoneCore.Actions;
using SabberStoneCore.CardSets.Client.Sets;
using SabberStoneCore.Enums;
using SabberStoneCore.Model.Entities;

namespace SabberStoneCore.Model
{
    public partial class Game
    {
        // Private offsets live on the player for shared progress and on the card for individual progress.
        // The normal history queries still count every new event in each search branch.
        internal const GameTag PriorSouls = (GameTag)33904, PriorShuffles = (GameTag)33905,
            PriorTwoMana = (GameTag)33906, PriorTurns = (GameTag)33907, PriorShots = (GameTag)33908,
            InitialHandEntry = (GameTag)33909, InitialMagnitude = (GameTag)33910;

        public void SyncLiveGrowth(Controller player,
            IEnumerable<(IPlayable Card, int Value, int Second, bool Ready)> hand,
            int soulsPlayed, int tendrilsPlayed, int turnsTaken)
        {
            var q = HistoryFacts.Query;
            int souls = q.Casts().Count(f => f.ControllerId == player.Id && f.DefinitionKnown &&
                f.DbfId == VoidSoul.DbfId && f.Outcome == HistoryCastOutcome.Completed);
            int turns = q.TurnsTaken(player.Id);
            player[PriorSouls] = Math.Max(0, soulsPlayed - souls);
            player[ChaoticTendril.Progress] = Math.Min(9, tendrilsPlayed);
            player[PriorTurns] = Math.Max(0, turnsTaken - turns);
            // The imported lump sum of minion mana is not an individual two-mana play.
            int syntheticPayments = JadeGuardians.Discount(q, player.Id);
            player[PriorTwoMana] = -syntheticPayments;
            foreach (var (card, value, second, ready) in hand)
            {
                switch (card.Card.Id)
                {
                    case "JAIL_732" when value > 0:
                        player[PriorSouls] = Math.Min(10, value) - 1 - souls;
                        break;
                    case "YOG_514" when value > 0:
                        player[ChaoticTendril.Progress] = Math.Min(10, value) - 1;
                        break;
                    case "TIME_048" when value > 0:
                        player[PriorTurns] = value - turns;
                        break;
                    case "TLC_517" when value > 0:
                        player[PriorShuffles] = value - 1;
                        break;
                    case "JAIL_474":
                        player[PriorTwoMana] = value - syntheticPayments;
                        break;
                    case "JAIL_470":
                        card[PriorShots] = Math.Max(0, value - 1) - q.TwoManaPlaysWhileInHandOrDeck(card.Id, player.Id);
                        break;
                    case "MEND_100t" when value > 1:
                        PayloadRules.StoreValue(card, CultivatingSprite.BulbDbfId, value, PayloadPolicy.Copy);
                        break;
                    case "BE_012":
                    case "FIR_911":
                    case "FIR_914":
                    case "FIR_916":
                        // Start a real hand window after synthetic turns and casts. A return to hand
                        // opens a different window and must not inherit the initial age or readiness.
                        if (q.LatestResidence(card.Id, Enums.Zone.HAND)?.Entered == true)
                            Facts.Residence(card, Enums.Zone.HAND, entered: false);
                        Facts.Residence(card, Enums.Zone.HAND, entered: true);
                        if (card.Card.Id != "BE_012" || ready)
                            card[InitialHandEntry] = checked((int)q.LatestResidence(card.Id, Enums.Zone.HAND).Sequence);
                        if (card.Card.Id != "BE_012")
                            card[InitialMagnitude] = Math.Max(1, Math.Min(3, value > 0 ? value : second > 0 ? 4 - second : 1));
                        break;
                }
            }
        }
    }
}
