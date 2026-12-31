using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;

/// <summary>"You always go second" (JAIL_504) in either seat; two Aya decks, or none, keep the configured start.</summary>
internal static class FirstPlayerProof
{
    internal static void Run()
    {
        foreach (var (first, second) in new[] { (true, false), (false, true), (true, true), (false, false) })
        {
            var starts = new HashSet<int>();
            foreach (int start in new[] { -1, 1, 2 })
                for (int seed = 0; seed < 24; seed++)
                {
                    var a = Enumerable.Repeat(Cards.FromId("CS2_182"), 30).ToList();
                    var b = a.ToList();
                    if (first) a[0] = Cards.FromId("JAIL_504");
                    if (second) b[0] = Cards.FromId("JAIL_504");
                    var game = new Game(new GameConfig
                    {
                        RandomSeed = seed, StartPlayer = start, Shuffle = false, SkipMulligan = true, History = true,
                        Player1HeroClass = CardClass.ROGUE, Player2HeroClass = CardClass.ROGUE, Player1Deck = a, Player2Deck = b,
                    });
                    game.StartGame();
                    var opener = game.FirstPlayer;
                    int coins = opener.Opponent.HandZone.Count(c => c.Card.Id == "GAME_005");
                    Core2026Proof.Check(game.CurrentPlayer == opener && opener[GameTag.FIRST_PLAYER] == 1
                        && opener.Opponent[GameTag.FIRST_PLAYER] == 0, "exactly one first player, who has the first turn");
                    Core2026Proof.Check(coins == 1 && opener.HandZone.All(c => c.Card.Id != "GAME_005"), "only the second player has the Coin");
                    if (first != second)
                        Core2026Proof.Check(opener == (first ? game.Player2 : game.Player1), "a single Aya goes second");
                    else if (start > 0)
                        Core2026Proof.Check(opener == (start == 1 ? game.Player1 : game.Player2), "otherwise the configured seat starts");
                    else starts.Add(opener.PlayerId);
                }
            if (first == second) Core2026Proof.Check(starts.Count == 2, "a random start reaches both seats");
        }
        Console.WriteLine("PASS first player: a single Aya always goes second, a mirror keeps the ordinary start");
    }
}
