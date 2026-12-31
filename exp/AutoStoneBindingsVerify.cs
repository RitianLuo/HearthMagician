using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    // autostone-bindings-verify: plays each card of feature layout 9 in the engine and checks which cards carry a hint, for both
    // players, in the game itself and in the view the search uses (with and without its token cache). Without the hints the
    // input has to be that of layout 8.
    public static int AutoStoneBindingsVerify()
    {
        int failures = 0, states = 0;
        void Check(bool ok, string what) { if (!ok) failures++; Console.WriteLine($"{(ok ? "ok  " : "FAIL")} {what}"); }

        Game Fixture(CardClass cls, params string[] hand)
        {
            var hero = Cards.HeroCard(cls);
            var deck = Enumerable.Range(0, 20).Select(i => Cards.FromId(i % 2 == 0 ? "CS2_182" : "CORE_CS2_029")).ToList();
            var game = new Game(new GameConfig
            {
                Player1HeroClass = cls, Player2HeroClass = cls, Player1HeroCard = hero, Player2HeroCard = hero,
                Player1Deck = [.. deck], Player2Deck = [.. deck], FormatType = FormatType.FT_STANDARD, RandomSeed = 1, StartPlayer = 1,
                Shuffle = false, DrawWithRandom = false, SkipMulligan = true, History = true, Logging = false
            });
            game.RestoreOfflinePools(ExperimentMeta.Load("black-empire").Manifest);
            game.StartGame();
            foreach (var p in new[] { game.Player1, game.Player2 }) p.BaseMana = 10;
            foreach (string id in hand) Entity.FromCard(game.CurrentPlayer, Cards.FromId(id), zone: game.CurrentPlayer.HandZone);
            return game;
        }
        static void End(Game game) => Apply(game, EndTurnTask.Any(game.CurrentPlayer));
        void Play(Game game, string id, IPlayable target = null)
        {
            var p = game.CurrentPlayer;
            p.UsedMana = 0;
            var task = p.Options().OfType<PlayCardTask>().FirstOrDefault(t => t.Source.Card.Id == id && (target == null || t.Target?.Id == target.Id));
            if (task == null) { Check(false, $"{id} cannot be played"); return; }
            Apply(game, task);
            for (int i = 0; i < 10 && p.Choice != null; i++) Apply(game, p.Options().OfType<ChooseTask>().First());
        }

        // Hints as "zone:entity=card", from the tokens; an enemy hand card is found by its slot.
        SortedSet<string> Hints(AutoState state, Dictionary<int, int> pointers, Controller viewer)
        {
            var found = new SortedSet<string>(StringComparer.Ordinal);
            for (int i = 0; i < state.Tokens.Length; i++)
            {
                var token = state.Tokens[i];
                for (int k = 0; k < (token.CompIds?.Length ?? 0); k++)
                    if (token.CompRoles[k] == CompBound)
                        found.Add($"{token.Zone}:{(token.Zone == 0 ? viewer.Opponent.HandZone[token.Slot].Id : pointers.First(p => p.Value == i + 1).Key)}={token.CompIds[k]}");
            }
            return found;
        }
        AutoState Encode(Game game, Controller p, FairFacts facts, int layout, out Dictionary<int, int> pointers, TurnEvalCache cache = null)
        {
            var (history, hidden) = ReadableAutoHistory(game, p);
            return EncodeAutoState(game, p, facts, CollectOpponentPlays(history, p, hidden), new double[12], 0, out pointers,
                handTokens: true, layout: layout, cache: cache);
        }
        static AutoState Without(AutoState state) => state with { Tokens = [.. state.Tokens.Select(t =>
        {
            if (t.CompRoles == null || !t.CompRoles.Contains(CompBound)) return t;
            var kept = Enumerable.Range(0, t.CompRoles.Length).Where(k => t.CompRoles[k] != CompBound).ToArray();
            return t with { CompIds = kept.Length == 0 ? null : [.. kept.Select(k => t.CompIds[k])], CompRoles = kept.Length == 0 ? null : [.. kept.Select(k => t.CompRoles[k])] };
        })] };
        void Expect(Game game, string what, Controller viewer, params (int Zone, int Entity, string Card)[] want)
        {
            states++;
            var facts = new V7Observation(1, viewer.PlayerId, null, null).Observe(game, viewer, viewer.Opponent.SecretZone.Count(c => c.IsSecret));
            var state = Encode(game, viewer, facts, 9, out var pointers);
            var got = Hints(state, pointers, viewer);
            var expected = new SortedSet<string>(want.Select(w => $"{w.Zone}:{w.Entity}={w.Card}"), StringComparer.Ordinal);
            Check(got.SetEquals(expected), $"{what}, player {viewer.PlayerId}: [{string.Join(" ", got)}]" + (got.SetEquals(expected) ? "" : $" expected [{string.Join(" ", expected)}]"));
            string old = JsonSerializer.Serialize(Encode(game, viewer, facts, 8, out _), AutoJson);
            if (JsonSerializer.Serialize(Without(state), AutoJson) != old) Check(false, $"{what}, player {viewer.PlayerId}: differs from layout 8 beyond the hints");
            if (game.CurrentPlayer != viewer) return;
            var fair = FairBotState.Create(game, viewer.PlayerId, 17, DeckStyle.Control);
            var owner = Seat(fair.FingerprintGame, viewer.PlayerId);
            var cache = new TurnEvalCache(fair, owner, new BrainOptions());
            foreach (var used in new[] { null, cache, cache })
            {
                var seen = Hints(Encode(fair.FingerprintGame, owner, fair.Facts, 9, out var at, used), at, owner);
                if (!seen.SetEquals(expected)) Check(false, $"{what}, search view{(used == null ? "" : " with cache")}: [{string.Join(" ", seen)}]");
            }
            cache.ReleaseTokens();
        }
        void Both(Game game, string what, Controller p, params (int Zone, int Entity, string Card)[] own)
        {
            Expect(game, what, p, own);
            Expect(game, what, p.Opponent, [.. own.Where(h => h.Card != "TLC_451" && !(h.Zone == 3 && h.Card == "JAIL_987") && h.Card != "JAIL_303")
                .Select(h => (h.Zone switch { 3 => 0, 0 => 3, 4 => 5, _ => 4 }, h.Entity, h.Card))]);
        }

        {
            var game = Fixture(CardClass.WARLOCK, "BE_EVENT_103", "BE_EVENT_103", "GAME_005");
            var p = game.CurrentPlayer;
            Both(game, "nothing yet", p);
            Play(game, "BE_EVENT_103");
            var (a, b) = (p.HandZone[^2], p.HandZone[^1]);
            Both(game, "Treasure Fiend: both drawn cards", p, (3, a.Id, "BE_EVENT_103"), (3, b.Id, "BE_EVENT_103"));
            Play(game, "GAME_005");
            Both(game, "after another card", p, (3, a.Id, "BE_EVENT_103"), (3, b.Id, "BE_EVENT_103"));
            Play(game, "BE_EVENT_103");
            var (c, d) = (p.HandZone[^2], p.HandZone[^1]);
            Both(game, "a second one", p, new[] { a, b, c, d }.Select(x => (3, x.Id, "BE_EVENT_103")).ToArray());
            End(game); 
            Both(game, "in the enemy's turn", p, new[] { a, b, c, d }.Select(x => (3, x.Id, "BE_EVENT_103")).ToArray());
            End(game);
            p.UsedMana = 0;
            Apply(game, p.Options().OfType<PlayCardTask>().First(t => t.Source.Id == a.Id));
            Check(b.Zone != p.HandZone, "playing one discards the other");
            Both(game, "after playing one", p, (3, c.Id, "BE_EVENT_103"), (3, d.Id, "BE_EVENT_103"));
        }
        {
            var game = Fixture(CardClass.WARLOCK, "TLC_603", "TLC_603");
            var p = game.CurrentPlayer;
            Play(game, "TLC_603");
            var drawn = p.HandZone[^1];
            Both(game, "Platysaur", p, (3, drawn.Id, "TLC_603"));
            End(game);
            Both(game, "Platysaur, enemy's turn", p, (3, drawn.Id, "TLC_603"));
            End(game);
            ((Minion)p.BoardZone[0]).Silence();
            Both(game, "Platysaur silenced", p);
            Play(game, "TLC_603");
            drawn = p.HandZone[^1];
            Both(game, "second Platysaur", p, (3, drawn.Id, "TLC_603"));
            p.BoardZone.First(m => m.AppliedEnchantments is { Count: > 0 }).ToBeDestroyed = true;
            game.DeathProcessingAndAuraUpdate();
            Check(drawn.Zone != p.HandZone, "its death discards the card");
            Both(game, "after its death", p);
        }
        {
            var game = Fixture(CardClass.WARLOCK, "JAIL_303");
            var p = game.CurrentPlayer;
            Play(game, "JAIL_303");
            int chosen = p.BoardZone[0].AppliedEnchantments[0][DiscoverRealRules.BoundEntity];
            Check(p.Opponent.HandZone.Any(x => x.Id == chosen), "Ancient Augur chose a card in the enemy's hand");
            Both(game, "Ancient Augur, seen by its owner only", p, (0, chosen, "JAIL_303"));
            End(game);
            Both(game, "Ancient Augur, enemy's turn", p, (0, chosen, "JAIL_303"));
        }
        {
            var game = Fixture(CardClass.WARLOCK, "CATA_496");
            var p = game.CurrentPlayer;
            var enemy = (Minion)Entity.FromCard(p.Opponent, Cards.FromId("CS2_182"), zone: p.Opponent.BoardZone);
            Play(game, "CATA_496", enemy);
            Check(enemy.Zone == p.BoardZone, "Cursed Chains took the minion");
            Both(game, "Cursed Chains", p, (4, enemy.Id, "CATA_496"));
            End(game);
            Both(game, "Cursed Chains, enemy's turn", p, (4, enemy.Id, "CATA_496"));
            End(game);
            Check(enemy.Zone == p.Opponent.BoardZone, "and it went back");
            Both(game, "back again", p);
        }
        {
            var game = Fixture(CardClass.WARLOCK, "TLC_451");
            var p = game.CurrentPlayer;
            Play(game, "TLC_451");
            var card = p.HandZone[^1];
            Check(TemporaryRules.IsTemporary(card), "Cursed Catacombs made a card Temporary");
            Both(game, "Temporary", p, (3, card.Id, "TLC_451"));
            End(game);
            Both(game, "Temporary card gone", p);
        }
        {
            var game = Fixture(CardClass.SHAMAN, "JAIL_987", "GAME_005");
            var p = game.CurrentPlayer;
            Play(game, "JAIL_987");
            p.UsedMana = 0;
            var use = p.Options().FirstOrDefault(t => t.Source?.Card.Id == "JAIL_987");
            Check(use != null, "Low Security Wing can be used");
            if (use != null)
            {
                Apply(game, use);
                var card = p.HandZone[^1];
                Check(!p.Options().OfType<PlayCardTask>().Any(t => t.Source.Id == card.Id), "the new card is locked");
                Both(game, "Low Security Wing", p, (3, card.Id, "JAIL_987"));
                Play(game, "GAME_005");
                Both(game, "unlocked", p);
            }
        }
        foreach (string map in new[] { "TLC_515", "TLC_464" })
        {
            var game = Fixture(map == "TLC_515" ? CardClass.ROGUE : CardClass.SHAMAN, map, map);
            var p = game.CurrentPlayer;
            Play(game, map);
            var card = p.HandZone[^1];
            Both(game, map, p, (3, card.Id, map));
            End(game);
            Both(game, $"{map} in the next turn", p);
            End(game);
            Play(game, map);
            card = p.HandZone[^1];
            Both(game, $"{map} again", p, (3, card.Id, map));
        }
        Console.WriteLine($"{states} positions; " + (failures == 0 ? "all ok" : $"{failures} FAILED"));
        return failures == 0 ? 0 : 1;
    }
}
