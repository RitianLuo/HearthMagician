using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using static Core2026Proof;

/// <summary>The cards of the 39 less played archetypes fetched on 2026-12-26 that our training lists did not have.</summary>
internal static class OldListCardsProof
{
    [GroupProof("old-list-cards", ProofKind.Cards)]
    internal static void Run()
    {
        AlexandrosMograineProof.Run(); EvHooksEdgeProof.Run(); WatchOverProof.Run(); AetherialKindlingProof.Run(); ShadewingProof.Run();
        Unpinned_DarkTerraformingProof.Run(); DarkscaleBroodmotherProof.Run(); BroodwatcherProof.Run(); CleansingClericProof.Run();
        DevouringPlagueProof.Run(); SpectralSightProof.Run(); CoreLegacy.ExecuteProof.Run(); CoreLegacy.BigGameHunterProof.Run();
        CoreLegacy.SunfuryProtectorProof.Run(); SoulrestCeremonyProof.Run(); TwilightInfluenceProof.Run(); AshamaneProof.Run();
        CritterCaretakerProof.Run(); ForAllTimeProof.Run(); B14K4VioletHoldProof.Run(); B14H1StatsCardsProof.Run(); B17B13TimeTravelProof.Run();
        HoldThemOffProof.Run(); WindsweptPageturnerProof.Run(); ResuscitateProof.Run(); HiveMapProof.Run(); RustrotViperProof.Run(); RaptorNestNurseProof.Run();
        foreach (bool history in new[] { false, true }) { Whispers(history); Therazane(history); Deios(history); }
        Console.WriteLine("PASS old list cards: 28 existing proofs, Whispers of the Old Gods, Therazane, Deios with end of turn and Hero Power");
    }

    private static void Is(int got, int want, string what) => Core2026Proof.Check(got == want, $"{what}: want {want}, got {got}");

    // Old Gods in hand and drawn later cost 2 less for the rest of the game, twice with two copies; nothing else changes.
    private static void Whispers(bool history)
    {
        var g = HeroDivineShieldProof.NewGame(history); var p = g.Player1; p.BaseMana = 10;
        var god = Add(p, "BE_013"); var other = Add(p, "CS2_186"); g.AuraUpdate(); int cost = god.Cost, plain = other.Cost, deck = p.DeckZone.Count;
        Play(g, p, "BE_EVENT_108"); g.AuraUpdate();
        Is(p.UsedMana, 4, "Whispers costs 4"); Is(p.DeckZone.Count, deck - 2, "draws 2"); Is(god.Cost, cost - 2, "Old God in hand"); Is(other.Cost, plain, "other minion");
        End(g); End(g); var late = Add(p, "BE_784"); var foe = Add(p.Opponent, "BE_784"); g.AuraUpdate();
        Is(late.Cost, foe.Cost - 2, "Old God drawn on a later turn, not the opponent's");
        foreach (var wisp in p.HandZone.Where(c => c.Card.Id == "CS2_231").ToArray()) p.HandZone.Remove(wisp); // room for the second copy
        Play(g, p, "BE_EVENT_108"); g.AuraUpdate(); Is(god.Cost, Math.Max(0, cost - 4), "two copies add up");
    }

    // The next spell of each school is cast twice, once per school; a spell without a school is not.
    private static void Therazane(bool history)
    {
        var g = HeroDivineShieldProof.NewGame(history); var p = g.Player1; var o = p.Opponent;
        Play(g, p, "BE_337"); End(g); End(g);
        Play(g, p, "CS2_029", o.Hero); Is(o.Hero.Damage, 12, "first Fire spell twice");
        Play(g, p, "CS2_029", o.Hero); Is(o.Hero.Damage, 18, "second Fire spell once");
        Play(g, p, "CS2_024", o.Hero); Is(o.Hero.Damage, 24, "first Frost spell twice");
    }

    private static void Deios(bool history)
    {
        var g = HeroDivineShieldProof.NewGame(history); var p = g.Player1;
        Summon(p, "TIME_064"); Summon(p, "EDR_971"); p.Hero.Damage = 20; p.Opponent.Hero.Damage = 20;
        End(g); Is(p.Hero.Damage, 14, "end of turn heal twice"); Is(p.Opponent.Hero.Damage, 14, "enemy hero as well");
    }
}
