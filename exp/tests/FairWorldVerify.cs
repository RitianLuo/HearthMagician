using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;

// fair-world-verify: whole-list opponent worlds (MaterializeFair, pool prior). Exits 0 on success.
internal static partial class TurnValueExperiment
{
    public static int FairWorldVerify()
    {
        static void Check(bool condition, string message)
        {
            if (!condition) throw new InvalidDataException(message);
        }

        static List<string> List(string prefix, int size, int legendaries = 0)
        {
            // Pairs of copies, then single legendaries: P0 P0 P1 P1 ... L0 L1.
            var cards = new List<string>();
            for (int i = 0; cards.Count < size - legendaries; i++) { cards.Add($"{prefix}{i}"); if (cards.Count < size - legendaries) cards.Add($"{prefix}{i}"); }
            for (int i = 0; i < legendaries; i++) cards.Add($"{prefix}L{i}");
            return cards;
        }

        // 1. Two lists with disjoint cores at 60/40: each world is one whole list, at the posterior's rate.
        var lists = new Dictionary<string, IReadOnlyList<string>>(StringComparer.Ordinal)
        {
            ["lab:A"] = List("A", 30, 2), ["lab:B"] = List("B", 30, 2),
        };
        var posterior = new[] { new KeyValuePair<string, double>("lab:B", .4), new KeyValuePair<string, double>("lab:A", .6) };
        int a = 0, mixed = 0;
        const int draws = 20000;
        var random = new Random(7);
        for (int i = 0; i < draws; i++)
        {
            var cards = DrawJointList(posterior, lists, Array.Empty<string>(), 25, random, out string fallback);
            Check(fallback == null && cards.Count == 25, "Draw failed.");
            bool fromA = cards.All(id => id.StartsWith('A')), fromB = cards.All(id => id.StartsWith('B'));
            if (fromA) a++;
            if (!fromA && !fromB) mixed++;
        }
        Check(mixed == 0, $"{mixed} worlds mixed two lists.");
        Check(Math.Abs(a / (double)draws - .6) < .015, $"List A drawn {a / (double)draws:0.000}, expected 0.6.");

        // 2. Reproducible for a fixed seed; independent of the posterior's input order.
        var first = DrawJointList(posterior, lists, ["A0"], 20, new Random(11), out _);
        var again = DrawJointList(posterior.Reverse().ToArray(), lists, ["A0"], 20, new Random(11), out _);
        Check(first.SequenceEqual(again), "Same seed gave different worlds.");

        // 3. 20/30/40-card lists: a played pair card leaves at most one copy, a played legendary none; sizes match slots.
        foreach (int size in new[] { 20, 30, 40 })
        {
            var one = new Dictionary<string, IReadOnlyList<string>> { ["lab:X"] = List("X", size, 1) };
            var only = new[] { new KeyValuePair<string, double>("lab:X", 1) };
            string[] originals = ["X0", "XL0", "X1", "X1"];
            int slots = size - originals.Length;
            for (int seed = 0; seed < 50; seed++)
            {
                var cards = DrawJointList(only, one, originals, slots, new Random(seed), out string fallback);
                Check(fallback == null && cards.Count == slots, $"{size}: wrong slot count.");
                Check(cards.Count(id => id == "X0") == 1 && !cards.Contains("XL0") && !cards.Contains("X1"),
                    $"{size}: public copies were not deducted.");
            }
            // Fewer slots than copies left (cards that left unseen): trimmed at random, still one list.
            var trimmed = DrawJointList(only, one, originals, slots - 3, new Random(3), out _);
            Check(trimmed.Count == slots - 3 && trimmed.All(id => id.StartsWith('X')), $"{size}: trim failed.");
        }

        // 4. Off-list public cards take no copy; the trim absorbs their slots. Empty posteriors fall back whole.
        var x30 = new Dictionary<string, IReadOnlyList<string>> { ["lab:X"] = List("X", 30) };
        var x = new[] { new KeyValuePair<string, double>("lab:X", 1) };
        var offList = DrawJointList(x, x30, ["OFF1", "OFF2", "X0"], 27, new Random(5), out string reason);
        Check(reason == null && offList.Count == 27 && offList.Count(id => id == "X0") == 1, "Off-list evidence mishandled.");
        // More hidden slots than copies left (masked generated cards): the overflow comes from the same list.
        var over = DrawJointList(x, x30, ["X0"], 33, new Random(5), out reason, out int overflow);
        Check(reason == null && overflow == 4 && over.Count == 33 && over.All(id => id.StartsWith('X')), "Overflow mishandled.");
        Check(DrawJointList([], x30, [], 10, new Random(5), out reason) == null && reason == "no_candidate", "Empty posterior must fall back.");
        Check(DrawJointList([new("lab:Missing", 1)], x30, [], 10, new Random(5), out reason) == null && reason == "unknown_candidate",
            "Unknown candidate must fall back.");

        // Hogger copies other legendaries exactly once, before public cards are removed.
        const string legend = "JAIL_421", common = "CS2_182";
        var hogger = new Dictionary<string, IReadOnlyList<string>> { ["lab:H"] = [HoggerId, legend, common] };
        List<string> Deal(string[] known, int count) =>
            DrawJointList([new("lab:H", 1)], hogger, known, count, new Random(7), out _);
        Check(Deal([], 4).SequenceEqual([HoggerId, legend, common, legend]), "Hogger start copies");
        Check(Deal([legend, HoggerId], 2).SequenceEqual([common, legend]), "Second legendary after first is spent");
        Check(Deal([legend, legend], 2).SequenceEqual([HoggerId, common]), "Both copies spent");
        Check(Deal([], 10).Count(id => id == HoggerId) == 1, "Hogger never copies himself");
        int Picks(string id, int seen, CardClass hero, bool drawn = true) =>
            DrawHand([(1, drawn, [(id, 1f)]), (2, drawn, [(id, 1f)])],
                Enumerable.Repeat(id, seen), new Random(7), hero).Count;
        Check(Picks(legend, 0, CardClass.WARRIOR) == 2 && Picks(legend, 1, CardClass.WARRIOR) == 1
            && Picks(legend, 2, CardClass.WARRIOR) == 0, "Warrior legendary copies");
        Check(Picks(HoggerId, 0, CardClass.WARRIOR) == 1 && Picks(HoggerId, 1, CardClass.WARRIOR) == 0
            && Picks(legend, 1, CardClass.MAGE) == 0 && Picks(common, 1, CardClass.WARRIOR) == 1
            && Picks(legend, 2, CardClass.WARRIOR, false) == 2, "Hogger exceptions");

        // 5. Public evidence: originals count once; generated copies, secrets, the coin and hidden cards do not.
        var mage = Cards.FromId("HERO_08");
        var deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 10).ToList();
        var game = new Game(new GameConfig
        {
            Player1HeroClass = CardClass.MAGE, Player2HeroClass = CardClass.MAGE, Player1HeroCard = mage, Player2HeroCard = mage,
            Player1Deck = [.. deck], Player2Deck = [.. deck], FormatType = FormatType.FT_WILD, RandomSeed = 1, StartPlayer = 1,
            Shuffle = false, DrawWithRandom = false, SkipMulligan = true, History = true, Logging = false
        });
        game.StartGame();
        var foe = game.Player2;
        foreach (var card in foe.HandZone.ToArray()) foe.SetasideZone.Add(foe.HandZone.Remove(card));
        foreach (var card in foe.DeckZone.ToArray()) foe.SetasideZone.Add(foe.DeckZone.Remove(card));
        Entity.FromCard(foe, Cards.FromId("CS2_182"), zone: foe.HandZone);                  // original, in hand
        var copy = Entity.FromCard(foe, Cards.FromId("CS2_182"), zone: foe.HandZone);       // generated copy
        copy[GameTag.CREATOR] = foe.Hero.Id;
        Entity.FromCard(foe, Cards.FromId("CS2_231"), zone: foe.GraveyardZone);             // original, played
        Entity.FromCard(foe, Cards.FromId("EX1_130"), zone: foe.SecretZone);                // secret: not evidence
        Entity.FromCard(foe, Cards.FromId("GAME_005"), zone: foe.HandZone);                 // coin: not collectible
        foe.Hero.Weapon = (Weapon)Entity.FromCard(foe, Cards.FromId("CS2_106"), zone: foe.SetasideZone);
        var originalsSeen = PublicOriginals(foe).OrderBy(id => id, StringComparer.Ordinal).ToArray();
        Check(originalsSeen.SequenceEqual(new[] { "CS2_106", "CS2_182", "CS2_231" }),
            $"Public originals: {string.Join(",", originalsSeen)}.");

        var source = Entity.FromCard(foe, Cards.FromId(HoggerId), zone: foe.GraveyardZone);
        var extra = Entity.FromCard(foe, Cards.FromId(legend), zone: foe.GraveyardZone);
        extra[GameTag.CREATOR] = source.Id;
        Check(PublicOriginals(foe).Count(id => id == legend) == 1, "Spent visible Hogger copy counts");
        Check(!PublicPlayed(foe).Contains(legend), "Generated copy is not a second deckbuilding clue");

        Console.WriteLine($"fair-world-verify ok: list A {a / (double)draws:0.000} of {draws}, mixed 0");
        return 0;
    }
}
