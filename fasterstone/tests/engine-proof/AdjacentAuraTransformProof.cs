using HsSim;
using SabberStoneCore.Actions;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

// A same-type transform (Generic.ChangeEntity, e.g. Ascendance) keeps the entity, removes its adjacent aura (deferred to
// the next aura update) and activates the new card's aura in between. The deferred removal used to clear the owner's
// OngoingEffect, which by then was the new aura: it was never removed, outlived its owner and indexed the board with
// the owner's graveyard position (IndexOutOfRangeException, PPO seed 7100113 seat 2).
internal static class AdjacentAuraTransformProof
{
    internal static void Run()
    {
        var game = Simulation.Create(new GameRecord { Player = "mage", Opponent = "warrior", Seed = 37 });
        foreach (var player in new[] { game.Player2, game.Player1 })
            Check(Simulation.Process(game, ChooseTask.Mulligan(player, new List<int>())), "keep opening hand");
        var p = game.CurrentPlayer;
        var left = Core2026Proof.Summon(p, "CS2_182");
        var wolf = Core2026Proof.Summon(p, "CORE_EX1_162");
        var right = Core2026Proof.Summon(p, "CS2_182");
        Check(left.AttackDamage == 5 && right.AttackDamage == 5, "Dire Wolf Alpha buffs both neighbours");

        var again = (Minion)Generic.ChangeEntityBlock(p, wolf, wolf.Card, true);
        game.DeathProcessingAndAuraUpdate();
        Check(again.Id == wolf.Id && p.BoardZone.AdjacentAuras.Count == 1 && again.OngoingEffect != null,
            "same-card transform leaves exactly the new aura, owned by the entity");
        Check(left.AttackDamage == 5 && right.AttackDamage == 5, "neighbours keep a single +1");

        Core2026Proof.Kill(game, again);
        Check(p.BoardZone.AdjacentAuras.Count == 0 && game.Auras.All(aura => aura.Owner != again),
            "the transformed wolf's death removes its aura");
        Check(left.AttackDamage == 4 && right.AttackDamage == 4, "neighbours lose the buff");
        var later = Core2026Proof.Summon(p, "CS2_182");
        Check(later.AttackDamage == 4, "a later neighbour is not buffed by the dead wolf");
        Console.WriteLine("PASS adjacent aura transform: the new aura survives the old one's removal and dies with its owner");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition)
            throw new InvalidOperationException(message);
    }
}
