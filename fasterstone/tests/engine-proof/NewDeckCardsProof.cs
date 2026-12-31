using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

/// <summary>The cards of the 2026-12-26 ladder lists our earlier pools did not have, played together as those lists play them.</summary>
internal static class NewDeckCardsProof
{
    [GroupProof("new-deck-cards", ProofKind.Cards)]
    internal static void Run()
    {
        BladeOfTheBlackEmpireProof.Run(); RubySanctumProof.Run(); MendProof.Run(); CoreLegacy.FlashHealProof.Run();
        SecretIngredientProof.Run(); GladesongSirenProof.Run(); Batch14K2NeutralBProof.Run();
        foreach (bool history in new[] { false, true })
        {
            Sanctum(history); Mend(history); Blade(history); Siren(history); Ingredient(history); Whelp(history);
        }
        Console.WriteLine("PASS new deck cards: Ruby Sanctum, Mend, Blade of the Black Empire, Gladesong Siren, Secret Ingredient, Whelp of the Infinite");
    }

    /// <summary>Cards of the 2026-12-28 top 1000 lists that our pool does not have.</summary>
    [GroupProof("new-deck-cards-1228", ProofKind.Cards)]
    internal static void RunTop1000()
    {
        B15DrawReplacementCardsProof.Run(); CharredChameleonProof.Run(); CoreLegacy.CoreMarkOfTheWildProof.Run(); CrystalTenderProof.Run();
        Console.WriteLine("PASS Discs of Norgannon, Charred Chameleon, Mark of the Wild, Crystal Tender");
    }

    private static void Is(int got, int want, string what) => Core2026Proof.Check(got == want, $"{what}: want {want}, got {got}");
    private static bool Granted(Controller p) => p.AppliedEnchantments?.Any(e => e.Card.Id == "CATA_301e") == true;

    // Sanctum: next heal only, any own heal, this turn only, three uses, one per own turn.
    private static void Sanctum(bool history)
    {
        var g = HeroDivineShieldProof.NewGame(history); var p = g.Player1; var o = p.Opponent;
        p.BaseMana = 10; var sanctum = LocationProofs.Play(p, "CATA_301");
        Is(p.UsedMana, 1, "Sanctum costs 1"); Is(sanctum.Durability, 3, "Sanctum starts with 3");
        LocationProofs.Use(sanctum); Is(sanctum.Durability, 2, "first use");
        var view = new FairFacts(g, p, 0, new Dictionary<string, int>()); Core2026Proof.Check(view.HealingDoesDamage, "view shows converted healing");
        Core2026Proof.Check(view.Own.PlayerEffects.Any(c => c.CardId == "CATA_301e"), "view lists the Sanctum effect");
        Play(g, p, "CORE_AT_055", o.Hero); Is(o.Hero.Health, 25, "Flash Heal hits the enemy hero for 5");
        Core2026Proof.Check(!Granted(p), "used up by one heal");
        Play(g, p, "CORE_AT_055", o.Hero); Is(o.Hero.Health, 30, "the next Flash Heal heals again");
        Core2026Proof.Check(!p.Options().Any(t => t.Source?.Id == sanctum.Id), "no second use in the same turn");
        End(g); End(g);
        while (!p.Options().Any(t => t.Source?.Id == sanctum.Id)) { End(g); End(g); Core2026Proof.Check(g.Turn < 12, "Sanctum opens again"); }
        LocationProofs.Use(sanctum); End(g); Core2026Proof.Check(!Granted(p), "unused effect ends with the turn");
        End(g); o.Hero.Damage = 10; Play(g, p, "CORE_AT_055", o.Hero); Is(o.Hero.Damage, 5, "heals normally on the next turn");
        while (!p.Options().Any(t => t.Source?.Id == sanctum.Id)) { End(g); End(g); Core2026Proof.Check(g.Turn < 20, "Sanctum opens a third time"); }
        LocationProofs.Use(sanctum); g.DeathProcessingAndAuraUpdate();
        Core2026Proof.Check(sanctum.Zone?.Type != Zone.PLAY, "gone after three uses");
        int before = o.Hero.Damage; Play(g, p, "JAIL_941", o.Hero);
        Is(o.Hero.Damage, before + 4, "Holy Embrace hits for 4 with the last use");
        Core2026Proof.Check(p.HandZone.Any(c => c.Card.Id == "JAIL_941t"), "Holy Embrace still gives Dark Embrace");
    }

    // Mend after Sanctum deals the minion's maximum Health, damaged or not.
    private static void Mend(bool history)
    {
        foreach (int hurt in new[] { 0, 3 })
        {
            var g = HeroDivineShieldProof.NewGame(history); var p = g.Player1;
            var target = Summon(p.Opponent, "CS2_186"); Is(target.Health, 7, "7/7 target"); target.Damage = hurt;
            LocationProofs.Use(LocationProofs.Play(p, "CATA_301")); int deck = p.DeckZone.Count;
            Play(g, p, "CATA_302", target);
            Core2026Proof.Check(target.Zone.Type == Zone.GRAVEYARD, "Sanctum and Mend kill a minion with " + hurt + " damage");
            Is(p.DeckZone.Count, deck - 1, "Mend draws");
        }
    }

    private static void Blade(bool history)
    {
        var g = HeroDivineShieldProof.NewGame(history); var p = g.Player1; var o = p.Opponent;
        Play(g, p, "BE_227"); Is(p.Hero.Weapon.AttackDamage, 0, "Blade attack"); Is(p.Hero.Weapon.Durability, 3, "Blade durability");
        End(g); Is(p.Hero.Damage, 1, "no Shadow spell: own hero takes 1"); Is(o.Hero.Damage, 0, "enemy untouched");
        End(g); Play(g, p, "JAIL_941", p.Hero); End(g); // Holy only
        Is(p.Hero.Damage, 2, "4 healed of 1, then 2 fatigue");
        for (int turn = 1, total = 0; turn <= 3; turn++)
        {
            End(g); int own = p.Hero.Damage; var dark = Play(g, p, "JAIL_941t", o.Hero);
            Is(dark.Card.Tags.TryGetValue(GameTag.SPELL_SCHOOL, out int school) ? school : 0, 6, "Dark Embrace is a Shadow spell");
            total += 4 + turn; End(g); Is(o.Hero.Damage, total, "Dark Embrace 4 and growing fatigue " + turn);
            Is(p.Hero.Damage, own, "own hero spared");
        }
        Is(p.Hero.Weapon.Durability, 3, "Blade loses no durability");
    }

    private static void Siren(bool history)
    {
        var g = HeroDivineShieldProof.NewGame(history); var p = g.Player1; var o = p.Opponent;
        var siren = (Minion)Add(p, "TLC_819"); g.AuraUpdate(); Is(siren.Cost, 6, "Siren base cost");
        Play(g, p, "JAIL_941", o.Hero); g.AuraUpdate(); Is(siren.Cost, 6, "Holy alone");
        Play(g, p, "JAIL_941t", o.Hero); g.AuraUpdate(); Is(siren.Cost, 1, "Holy and Shadow");
        p.UsedMana = 9; Core2026Proof.Check(p.Options().Any(t => t.Source?.Id == siren.Id), "playable with 1 mana left");
        PlayEntity(g, p, siren); Is(p.UsedMana, 1, "1 mana paid"); Is(siren.AttackDamage, 4, "attack"); Is(siren.Health, 7, "health");
        p.Hero.Damage = 10; Attack(g, siren, Summon(o, "CS2_182")); Is(p.Hero.Damage, 6, "Lifesteal heals 4");
        siren.NumAttacksThisTurn = 0; LocationProofs.Use(LocationProofs.Play(p, "CATA_301"));
        Attack(g, siren, Summon(o, "CS2_182")); Is(p.Hero.Damage, 10, "with Sanctum the Lifesteal heal hurts");
    }

    // Standard dual-class cards Druid shares, from the official card data (37.2).
    private static readonly HashSet<string> Hybrid = new() { "END_007", "END_008", "END_010", "END_011" };

    private static void Ingredient(bool history)
    {
        for (int seed = 0; seed < 20; seed++)
        {
            var g = HeroDivineShieldProof.NewGame(history); var p = g.Player1;
            for (int i = 0; i < seed; i++) g.Random.Next(100);
            var card = Add(p, "JAIL_201"); Is(card.Cost, 0, "Secret Ingredient cost"); int hand = p.HandZone.Count;
            var task = p.Options().Single(t => t.Source?.Id == card.Id && t.ChooseOne == 2);
            Core2026Proof.Check(g.Process(task), "random card branch"); var got = p.HandZone[p.HandZone.Count - 1];
            // CATA_134 has Shatter: it enters the hand as two halves, one at each end.
            Is(p.HandZone.Count, got.Card.Id == "CATA_134t2" ? hand + 1 : hand, "one card for one card (" + got.Card.Id + ")");
            Core2026Proof.Check(p.Hero.AttackDamage == 0, "no Attack from that branch");
            card = Add(p, "JAIL_201"); task = p.Options().Single(t => t.Source?.Id == card.Id && t.ChooseOne == 1);
            Core2026Proof.Check(g.Process(task), "attack branch"); Is(p.Hero.AttackDamage, 2, "+2 Attack");
            End(g); Is(p.Hero.AttackDamage, 0, "Attack ends with the turn");
        }
    }

    private static void Whelp(bool history)
    {
        var g = HeroDivineShieldProof.NewGame(history); var p = g.Player1;
        var whelp = (Minion)Play(g, p, "TIME_045"); Is(p.UsedMana, 3, "Whelp cost");
        var big = Summon(p.Opponent, "CS2_186"); Attack(g, whelp, big);
        Core2026Proof.Check(big.Zone.Type == Zone.GRAVEYARD, "Poisonous kills a 7/7");
        var back = p.BoardZone.Single(m => m.Card.Id == "TIME_045"); Is(back.Health, 1, "reborn with 1 Health");
        Core2026Proof.Check(back.Poisonous && back[GameTag.REBORN] == 0, "still Poisonous, Reborn used");
    }
}
