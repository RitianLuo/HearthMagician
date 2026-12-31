using HsSim;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

// Hearthstone draws every mulligan replacement before the replaced cards go back into the deck, so no replaced card can
// come back in the same mulligan. The engine used to shuffle each replaced card back right after its own replacement,
// letting the next replacement draw it (about 11% of full mulligans going first, 23% going second).
internal static class MulliganReplacementProof
{
    internal static void Run()
    {
        int games = 0;
        for (int seed = 1; seed <= 300; seed++)
        {
            var game = Simulation.Create(new GameRecord { Player = "mage", Opponent = "warrior", Seed = seed });
            foreach (var player in new[] { game.Player1, game.Player2 })
            {
                var offered = player.HandZone.Where(c => c.Card.Id != "GAME_005").Select(c => c.Id).ToHashSet();
                int hand = player.HandZone.Count, deck = player.DeckZone.Count;
                Check(Simulation.Process(game, ChooseTask.Mulligan(player, new List<int>())), "replace every card");
                Check(player.HandZone.Count == hand && player.DeckZone.Count == deck, $"seed {seed}: hand and deck sizes kept");
                Check(!player.HandZone.Any(c => offered.Contains(c.Id)), $"seed {seed}: a replaced card came back");
                Check(offered.All(id => player.DeckZone.Any(c => c.Id == id)), $"seed {seed}: replaced cards are in the deck");
            }
            games++;
        }
        Console.WriteLine($"PASS mulligan replacement: {games} full mulligans per seat never redraw a replaced card");
    }

    private static void Check(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException(message);
    }
}
