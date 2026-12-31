using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

// Plays every card that discovers with a Dark Gift, picks one offer and looks at the whole game: only the picked card
// (and Shadowflame Stalker's copy of it) may have a gift. The offers that were not picked keep the DARK_GIFT_ENTITY link
// but must have the attack, health, cost and keywords of a new copy, wherever they are (deck for Xavius and Jumpscare!).
internal static class DarkGiftUnpickedProof
{
    private static readonly (string Id, CardClass Hero)[] Discovers =
    [
        ("EDR_102", CardClass.MAGE), ("EDR_105", CardClass.WARLOCK), ("EDR_456", CardClass.WARRIOR), ("EDR_488", CardClass.HUNTER),
        ("EDR_528", CardClass.ROGUE), ("EDR_811", CardClass.DEATHKNIGHT), ("EDR_856", CardClass.MAGE), ("EDR_882", CardClass.DEMONHUNTER),
        ("END_013", CardClass.HUNTER), ("END_027", CardClass.HUNTER), ("FIR_900", CardClass.PRIEST), ("FIR_920", CardClass.ROGUE),
        ("FIR_924", CardClass.DEMONHUNTER), ("FIR_939", CardClass.WARRIOR), ("CORE_EDR_004", CardClass.HUNTER)
    ];
    private static readonly GameTag[] Keywords = { GameTag.LIFESTEAL, GameTag.TAUNT, GameTag.CHARGE, GameTag.REBORN,
        GameTag.DIVINE_SHIELD, GameTag.WINDFURY, GameTag.CANT_BE_TARGETED_BY_SPELLS };

    internal static void Run()
    {
        foreach (var (id, hero) in Discovers)
        {
            int games = 0, shuffled = 0;
            var gifts = new SortedSet<string>(StringComparer.Ordinal);
            for (int seed = 1; seed <= 12; seed++)
            for (int index = 0; index < 3; index++)
            {
                var g = DeathKnightC1Proof.NewGame(seed, hero);
                var p = g.CurrentPlayer;
                foreach (var owner in new[] { p, p.Opponent })
                    foreach (string minion in new[] { "CS2_231", "EX1_028", "EX1_319", "CS2_182" })
                        Entity.FromCard(owner, Cards.FromId(minion), zone: owner.DeckZone);
                if (id == "EDR_456") Core2026Proof.Add(p, "TIME_056");
                if (id == "EDR_811") CorpseRules.Gain(p, 2);
                if (id == "EDR_528") Core2026Proof.Play(g, p, "GAME_005");
                Core2026Proof.Play(g, p, id, id == "FIR_939" ? p.Opponent.Hero : null);
                Core2026Proof.Check(DarkGifts.IsGiftChoice(p.Choice) && p.Choice.Choices.Count == 3, id + " offers three gifted minions");
                var offers = p.Choice.Choices.ToArray();
                var gift = DarkGifts.Registry.Single(x => x.SpellId == Link(g, offers[index]).Card.Id);
                gifts.Add(gift.SpellId);
                var decision = g.GetPendingDecisions().Single();
                Core2026Proof.Check(g.TryAnswer(new(decision.Id, decision.ControllerId, new[] { offers[index] }), out var error), id + ": " + error);
                RewindTestHelpers.KeepIfOffered(g);
                Core2026Proof.Check(p.Choice == null, id + " finished");

                var gifted = Enumerable.Range(1, g.IdEntityDic.Capacity - 1).Where(i => g.IdEntityDic.TryGetValue(i, out var e) && e is Minion m && DarkGifts.Has(m))
                    .Select(i => g.IdEntityDic[i]).ToArray();
                Core2026Proof.Check(gifted.Length == (id == "FIR_924" ? 2 : 1) && gifted.Any(e => e.Id == offers[index]) &&
                    gifted.All(e => e.Card.Id == g.IdEntityDic[offers[index]].Card.Id && DarkGifts.GiftsOf(e).Single().Card.Id == gift.EnchantmentId),
                    $"{id} seed {seed}: only the picked card {offers[index]} has the gift it was offered with, not "
                    + string.Join(", ", gifted.Select(e => $"{e.Id} {e.Card.Id} in {e.Zone?.Type} with {string.Join("+", DarkGifts.GiftsOf(e).Select(x => x.Card.Id))}")));
                if (id == "FIR_924")
                    Core2026Proof.Check(gifted.All(e => e.Zone == p.HandZone || gift.SpellId == "EDR_100t8" && e.Id == offers[index]), "Stalker's copy is in the hand");
                foreach (int other in offers.Where(o => o != offers[index]))
                {
                    var m = (Minion)g.IdEntityDic[other];
                    var fresh = (Minion)Entity.FromCard(p, m.Card, zone: p.SetasideZone);
                    Core2026Proof.Check(m[GameTag.DARK_GIFT_ENTITY] != 0 && m.AttackDamage == fresh.AttackDamage && m.Health == fresh.Health &&
                        m.Cost == fresh.Cost && Keywords.All(k => (m[k] != 0) == (fresh[k] != 0)),
                        $"{id} seed {seed}: {m.Card.Id} was not picked and equals a new copy, not {m.AttackDamage}/{m.Health} for {m.Cost} (new "
                        + $"{fresh.AttackDamage}/{fresh.Health} for {fresh.Cost}), keywords " + string.Join(",", Keywords.Where(k => (m[k] != 0) != (fresh[k] != 0))));
                    Core2026Proof.Check((m.Zone == p.DeckZone) == (id is "EDR_856" or "EDR_882"), id + " leaves the others in the right zone");
                    if (m.Zone == p.DeckZone) shuffled++;
                }
                games++;
            }
            Console.WriteLine($"PASS {id} {Cards.FromId(id).Name}: {games} picks, {gifts.Count} different gifts, {shuffled} unpicked cards in the deck");
        }
    }

    private static IPlayable Link(Game g, int id) => g.IdEntityDic[g.IdEntityDic[id][GameTag.DARK_GIFT_ENTITY]];
}
