using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

internal static partial class TurnValueExperiment
{
    // Checks FillAutoBoardDamage (Dense64 slots 29-32 of the V2 encoding) on hand-built boards.
    public static int AutoStoneBoardDamageVerify()
    {
        var mage = Cards.FromId("HERO_08");
        var deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 12).ToList();

        Game Fixture()
        {
            var game = new Game(new GameConfig
            {
                Player1HeroClass = CardClass.MAGE, Player2HeroClass = CardClass.MAGE,
                Player1HeroCard = mage, Player2HeroCard = mage, Player1Deck = [.. deck], Player2Deck = [.. deck],
                FormatType = FormatType.FT_WILD, RandomSeed = 1, StartPlayer = 1, Shuffle = false, DrawWithRandom = false,
                SkipMulligan = true, History = true, Logging = false
            });
            game.StartGame();
            foreach (var player in new[] { game.Player1, game.Player2 })
                foreach (var card in player.HandZone.ToArray()) player.SetasideZone.Add(player.HandZone.Remove(card));
            return game;
        }

        static Minion Put(Controller player, int attack, int health = 5, bool exhausted = false)
        {
            var minion = (Minion)Add(player, "CS2_182", Zone.PLAY);
            minion[GameTag.ATK] = attack;
            minion[GameTag.HEALTH] = health;
            minion.IsExhausted = exhausted;
            return minion;
        }

        static void Arm(Controller player) =>
            player.Hero.Weapon = (Weapon)Entity.FromCard(player, Cards.FromId("CS2_106"), zone: player.SetasideZone);

        static float[] Dense(Game game)
        {
            var dense = new float[128];
            var ctrl = game.CurrentPlayer;
            FillAutoBoardDamage(game, new FairPlayer(ctrl, own: true), new FairPlayer(ctrl.Opponent), true, dense);
            return dense[29..33];
        }

        static void Expect(string name, float[] actual, params float[] expected)
        {
            for (int i = 0; i < expected.Length; i++)
                if (Math.Abs(actual[i] - expected[i]) > 1e-5)
                    throw new InvalidDataException($"{name}: slots 29-32 = [{string.Join(", ", actual)}], expected [{string.Join(", ", expected)}]");
            Console.WriteLine($"ok {name}: [{string.Join(", ", actual)}]");
        }

        // Own turn: ready 4 (1 hit), exhausted 3 (no), frozen 2 (no), Windfury 5 with one attack left (1 hit),
        // Rush-only 1 (minion-only, 1 hit), can't-attack-heroes 6 (minion-only, 1 hit), hero with a 3-attack weapon
        // (1 hit): face 12, minion-only 7, 5 attacks.
        // Enemy next turn: exhausted 2 (yes), frozen 3 (no), Windfury 2 (4), 0-attack taunt (no), weapon 3: face 9.
        var game = Fixture();
        var own = game.CurrentPlayer;
        var enemy = own.Opponent;
        Put(own, 4);
        Put(own, 3, exhausted: true);
        Put(own, 2).IsFrozen = true;
        var windfury = Put(own, 5);
        windfury.HasWindfury = true;
        windfury.NumAttacksThisTurn = 1;
        Put(own, 1).AttackableByRush = true;
        Put(own, 6)[GameTag.CANNOT_ATTACK_HEROES] = 1;
        Arm(own);
        Put(enemy, 2, exhausted: true);
        Put(enemy, 3).IsFrozen = true;
        Put(enemy, 2).HasWindfury = true;
        Put(enemy, 0).HasTaunt = true;
        Arm(enemy);
        Expect("mixed board", Dense(game), 7 / 5f, 5 / 5f, 12 / 5f, 9 / 5f);

        // A Windfury minion that has used both attacks is exhausted.
        var spent = Fixture();
        var w = Put(spent.CurrentPlayer, 3);
        w.HasWindfury = true;
        w.NumAttacksThisTurn = 2;
        w.IsExhausted = true;
        Put(spent.CurrentPlayer, 2);
        Expect("spent windfury", Dense(spent), 0, 1 / 5f, 2 / 5f, 0);

        // An Old God cannot attack until all four abilities are used, on either side; then it attacks normally.
        var gods = Fixture();
        var god = (Minion)Add(gods.CurrentPlayer, "BE_013", Zone.PLAY);
        god.IsExhausted = false;
        var enemyGod = (Minion)Add(gods.CurrentPlayer.Opponent, "BE_784", Zone.PLAY);
        Require(OldGodRules.BlocksAttack(god) && OldGodRules.BlocksAttack(enemyGod), "Old God fixture should start gated.");
        Expect("old gods gated", Dense(gods), 0, 0, 0, 0);
        god[(GameTag)32700] = 15;
        enemyGod[(GameTag)32700] = 15;
        Require(!OldGodRules.BlocksAttack(god), "Old God with every ability used should attack.");
        Expect("old gods free", Dense(gods), 0, 1 / 5f, god.AttackDamage / 5f, enemyGod.AttackDamage / 5f);
        return 0;
    }
}
