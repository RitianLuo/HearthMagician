using SabberStoneCore.Tasks.PlayerTasks;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

internal static partial class TurnValueExperiment
{
    // Checks WithOfferedDarkGift: a discover offer linked to a Dark Gift spell (DARK_GIFT_ENTITY) gets the gift's
    // enchantment as a CompEnchantment component; unlinked offers, duplicates and full component lists are unchanged.
    // Then plays Nightmare Lord Xavius and checks that the offers that were not picked do not keep their gift.
    public static int AutoStoneDarkGiftVerify()
    {
        var mage = Cards.FromId("HERO_08");
        var deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 12).ToList();
        var game = new Game(new GameConfig
        {
            Player1HeroClass = CardClass.MAGE, Player2HeroClass = CardClass.MAGE,
            Player1HeroCard = mage, Player2HeroCard = mage, Player1Deck = [.. deck], Player2Deck = [.. deck],
            FormatType = FormatType.FT_WILD, RandomSeed = 1, StartPlayer = 1, Shuffle = false, DrawWithRandom = false,
            SkipMulligan = true, History = true, Logging = false
        });
        game.StartGame();
        var p = game.Player1;
        int failures = 0;
        void Check(bool ok, string what) { if (!ok) failures++; Console.WriteLine($"{(ok ? "ok  " : "FAIL")} {what}"); }

        var offer = p.DeckZone[0];
        // An open Dark Gift choice on that card: the executor EDR_102t is its source and creates the gift spells.
        var executor = Entity.FromCard(p, Cards.FromId("EDR_102t"), zone: p.SetasideZone);
        var choice = new Choice(p) { SourceId = executor.Id, ChoiceType = ChoiceType.GENERAL, ChoiceAction = ChoiceAction.HAND,
            Choices = [offer.Id] };
        var plain = ExtractComponents(game, offer, null, true, false);
        Check(WithOfferedDarkGift(game, choice, offer, plain) == plain, "no link: components unchanged");
        foreach (var gift in DarkGifts.Registry)
        {
            var spell = GiftSpell(gift.SpellId);
            offer[GameTag.DARK_GIFT_ENTITY] = spell.Id;
            var (ids, roles) = WithOfferedDarkGift(game, choice, offer, plain);
            int n = plain.CompIds?.Length ?? 0;
            Check(ids?.Length == n + 1 && ids[n] == gift.EnchantmentId && roles[n] == CompEnchantment,
                $"{gift.SpellId} -> {gift.EnchantmentId}");
            var again = WithOfferedDarkGift(game, choice, offer, (ids, roles));
            Check(again.CompIds.Length == n + 1, $"{gift.SpellId} not added twice");
        }
        // The offer's stats, cost and keywords as they will be once picked, from the engine's enchantment definitions.
        (string Gift, GameTag Tag, int Before, int After)[] expected =
        [
            ("EDR_100t", GameTag.ATK, 4, 7), ("EDR_100t", GameTag.LIFESTEAL, 0, 1),
            ("EDR_100t1", GameTag.ATK, 4, 6), ("EDR_100t1", GameTag.HEALTH, 5, 7),
            ("EDR_100t2", GameTag.COST, 5, 3), ("EDR_100t2", GameTag.ATK, 4, 2),
            ("EDR_100t3", GameTag.HEALTH, 5, 9), ("EDR_100t3", GameTag.TAUNT, 0, 1),
            ("EDR_100t6", GameTag.CHARGE, 0, 1), ("EDR_100t8", GameTag.ATK, 4, 8), ("EDR_100t8", GameTag.HEALTH, 5, 10),
            ("EDR_100t9", GameTag.REBORN, 0, 1), ("EDR_100t13", GameTag.DIVINE_SHIELD, 0, 1),
            ("EDR_100t13", GameTag.WINDFURY, 0, 1), ("EDR_100t7", GameTag.ATK, 4, 4), ("EDR_100t5", GameTag.COST, 5, 5),
        ];
        foreach (var (giftId, tag, before, after) in expected)
        {
            var spell = GiftSpell(giftId);
            offer[GameTag.DARK_GIFT_ENTITY] = spell.Id;
            int got = AfterEffects(OfferedDarkGiftEffects(game, choice, offer), tag, before);
            Check(got == after, $"{giftId} {tag}: {before} -> {got} (want {after})");
        }
        offer[GameTag.DARK_GIFT_ENTITY] = 0;
        Check(OfferedDarkGiftEffects(game, choice, offer).Length == 0, "no link: no gift effects");
        var full = (Enumerable.Range(0, AutoMaxComp).Select(i => $"X{i}").ToArray(), new int[AutoMaxComp]);
        Check(WithOfferedDarkGift(game, choice, offer, full).Item1.Length == AutoMaxComp, "full component list unchanged");
        UnpickedOffers();
        Console.WriteLine(failures == 0 ? $"dark gift verify passed ({DarkGifts.Registry.Count} gifts)" : $"{failures} failures");
        return failures == 0 ? 0 : 1;

        IPlayable GiftSpell(string id) =>
            Entity.FromCard(p, Cards.FromId(id), new EntityData { [GameTag.CREATOR] = executor.Id }, p.SetasideZone);

        // Nightmare Lord Xavius: the offers that were not picked stay in the deck with their link. The encoder must show
        // each gift in Xavius's own choice and none when another discover offers the same cards later.
        void UnpickedOffers()
        {
            foreach (string id in new[] { "CS2_231", "EX1_028", "EX1_319", "CS2_182" })
                Entity.FromCard(p, Cards.FromId(id), zone: p.DeckZone);
            p.BaseMana = 10;
            p.UsedMana = 0;
            var xavius = Entity.FromCard(p, Cards.FromId("EDR_856"), zone: p.HandZone);
            Apply(game, p.Options().First(t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD && t.Source?.Id == xavius.Id));
            var ids = p.Choice?.Choices.ToArray() ?? [];
            Check(ids.Length == 3 && ids.All(id => Shown(id) == 1), $"Xavius: {ids.Length} offers, each token shows its one gift");
            int link = game.IdEntityDic[ids[1]][GameTag.DARK_GIFT_ENTITY];
            Apply(game, ChooseTask.Pick(p, ids[0]));
            Check(p.Choice == null && DarkGifts.Has(game.IdEntityDic[ids[0]]), "Xavius: the picked card has its gift");
            Check(ids[1..].All(id => !DarkGifts.Has(game.IdEntityDic[id]) && game.IdEntityDic[id].Zone == p.DeckZone) &&
                game.IdEntityDic[ids[1]][GameTag.DARK_GIFT_ENTITY] == link, "Xavius: the others stay in the deck without a gift, link left");
            p.Choice = new Choice(p) { SourceId = xavius.Id, ChoiceType = ChoiceType.GENERAL, ChoiceAction = ChoiceAction.HAND,
                Choices = [.. ids[1..]] };
            Check(ids[1..].All(id => Shown(id) == 0), "another discover of the unpicked cards shows no gift");
            var minion = (Minion)game.IdEntityDic[ids[1]];
            var token = Offered(ids[1]);
            Check(token.Attrs[10] == AutoStat(minion.Card.ATK) && token.Attrs[11] == AutoStat(minion.Card.Health) &&
                token.Attrs[0] == AutoScaled(minion.Card.Cost), "and its printed attack, health and cost");
            p.Choice = null;
        }

        AutoToken Offered(int id)
        {
            var facts = new V7Observation(1, p.PlayerId, null, null).Observe(game, p, 0);
            var state = EncodeAutoState(game, p, facts, [], new double[12], 0, out var pointers);
            return state.Tokens[pointers[id] - 1];
        }

        int Shown(int id)
        {
            var ids = Offered(id).CompIds ?? [];
            return ids.Count(c => DarkGifts.Registry.Any(g => g.EnchantmentId == c));
        }
    }
}
