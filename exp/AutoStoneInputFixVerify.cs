using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Config;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    // autostone-input-fix-verify [keywords=OUT.jsonl]: hand-built games for the facts of feature layouts 4, 6 and 7.
    // Fatigue: 1, 2, 3, ..., never starting again (shuffled cards, hero swaps, copies). Keywords: what the card has now.
    // Rituals, objectives and Sigils: a token with the right countdown for both players until they go off.
    // keywords=: also writes attributes 48-54 of every catalog card in hand and on the board, to compare with the card data.
    public static int AutoStoneInputFixVerify(string[] args)
    {
        var options = V7Options(args);
        int failures = 0;
        void Check(bool ok, string what) { if (!ok) failures++; Console.WriteLine($"{(ok ? "ok  " : "FAIL")} {what}"); }

        Game Fixture(CardClass cls = CardClass.MAGE, string filler = "CS2_182", int cards = 20, bool standard = false)
        {
            var hero = Cards.HeroCard(cls);
            var deck = Enumerable.Repeat(Cards.FromId(filler), cards).ToList();
            var game = new Game(new GameConfig
            {
                Player1HeroClass = cls, Player2HeroClass = cls, Player1HeroCard = hero, Player2HeroCard = hero,
                Player1Deck = [.. deck], Player2Deck = [.. deck], FormatType = standard ? FormatType.FT_STANDARD : FormatType.FT_WILD, RandomSeed = 1, StartPlayer = 1,
                Shuffle = false, DrawWithRandom = false, SkipMulligan = true, History = true, Logging = false
            });
            game.StartGame();
            foreach (var p in new[] { game.Player1, game.Player2 }) p.BaseMana = 10;
            return game;
        }
        static void Empty(Controller p) { foreach (var card in p.DeckZone.ToArray()) p.SetasideZone.Add(p.DeckZone.Remove(card)); }
        static void ClearHand(Controller p) { foreach (var card in p.HandZone.ToArray()) p.SetasideZone.Add(p.HandZone.Remove(card)); }
        static void Shuffle(Controller p, int n)
        {
            for (int i = 0; i < n; i++)
                Generic.ShuffleIntoDeck(p, p.Hero, Entity.FromCard(p, Cards.FromId("CS2_182"), zone: p.SetasideZone) is var card
                    ? p.SetasideZone.Remove(card) : null);
        }
        static void End(Game game) => Apply(game, EndTurnTask.Any(game.CurrentPlayer));
        AutoState Encode(Game game, int viewer, int layout, out Dictionary<int, int> pointers)
        {
            var p = Seat(game, viewer);
            var facts = new V7Observation(1, viewer, null, null).Observe(game, p, p.Opponent.SecretZone.Count(c => c.IsSecret));
            var (history, hidden) = ReadableAutoHistory(game, p);
            return EncodeAutoState(game, p, facts, CollectOpponentPlays(history, p, hidden), new double[12], 0, out pointers, layout: layout);
        }

        // ---- fatigue
        void Shown(Game game, string what)
        {
            foreach (int viewer in new[] { 1, 2 })
            {
                var own = Seat(game, viewer);
                float want = own.Hero.Fatigue / 10f, enemy = own.Opponent.Hero.Fatigue / 10f;
                var now = Encode(game, viewer, 4, out _);
                var old = Encode(game, viewer, 3, out _);
                var first = Encode(game, viewer, 1, out _);
                float At(AutoState s, int zone, int i) => s.Tokens.First(t => t.Zone == zone).Attrs[i];
                Check(At(now, 1, 55) == want && At(now, 2, 55) == enemy && now.Tokens.All(t => t.Zone is 1 or 2 || t.Attrs.Length < 56 || t.Attrs[55] == 0),
                    $"{what}: player {viewer} sees own {want * 10:0} enemy {enemy * 10:0}");
                Check(now.Tokens.All(t => t.CardId == "__PUBLIC_OPP_HAND__" || t.Attrs.Length == 56) && old.Tokens.All(t => t.CardId == "__PUBLIC_OPP_HAND__" || t.Attrs.Length == 48) &&
                    old.Tokens.All(t => t.Zone is not (1 or 2) || t.Attrs[15] == 0) && first.Dense128[68] == 0 && first.Dense128[69] == 0,
                    $"{what}: older layouts as before");
            }
        }
        int Drawn(Controller p) { int before = p.Hero.Health + p.Hero.Armor; Generic.Draw(p); return before - p.Hero.Health - p.Hero.Armor; }
        {
            var game = Fixture();
            var p = game.CurrentPlayer;
            Shown(game, "before any fatigue");
            Empty(p); ClearHand(p);
            Check(Drawn(p) == 1 && Drawn(p) == 2 && Drawn(p) == 3 && p.Hero.Fatigue == 3, "empty deck: 1, 2, 3 damage");
            Shown(game, "after 3");
            Shuffle(p, 2);
            Check(p.DeckZone.Count == 2 && Drawn(p) == 0 && Drawn(p) == 0 && p.DeckZone.Count == 0 && p.HandZone.Count == 2, "two shuffled cards are drawn, no damage");
            Check(p.Hero.Fatigue == 3, "the counter stays 3");
            Shown(game, "after the shuffled cards");
            Check(Drawn(p) == 4 && p.Hero.Fatigue == 4, "the next empty draw deals 4");
            Check(p.Opponent.Hero.Fatigue == 0, "the opponent has their own counter");
            Empty(p.Opponent); End(game);
            Check(game.CurrentPlayer.Hero.Fatigue == 1, "turn draw from an empty deck: the opponent starts at 1");
            Shown(game, "both players");
            End(game);
            p = game.CurrentPlayer;
            Check(p.Hero.Fatigue == 5, "own turn draw: 5");
            foreach (var (name, copy) in new[] { ("clone", game.CloneExact(true)), ("simulation clone", game.CloneForSimulation(1, true)), ("snapshot", Game.LoadSnapshot(game.SaveSnapshot())) })
            {
                var q = copy.CurrentPlayer;
                Check(q.Hero.Fatigue == 5 && q.Opponent.Hero.Fatigue == 1 && Drawn(q) == 6, $"{name}: continues with 6");
            }
            // A replacing effect (Lord Jaraxxus) and a played hero card.
            p.AddHeroAndPower(Cards.HeroCard(CardClass.WARLOCK));
            Check(p.Hero.Fatigue == 5 && Drawn(p) == 6, "hero replaced: still continues, 6");
            Shown(game, "after a hero replacement");
            ClearHand(p);
            p.Hero.Damage = 0;
            var hero = Add(p, "CATA_190h", Zone.HAND);
            p.UsedMana = 0; p.TemporaryMana = 10;
            var play = p.Options().FirstOrDefault(t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD && t.Source?.Id == hero.Id);
            Check(play != null, "Deathwing, Worldbreaker can be played");
            if (play != null)
            {
                Apply(game, play);
                for (int i = 0; i < 20 && p.Choice != null; i++) Apply(game, p.Options()[0]);
                Check(p.Hero.Card.Id == "CATA_190h" && p.Hero.Fatigue == 6, $"played hero card keeps the counter ({p.Hero.Card.Id}, {p.Hero.Fatigue})");
                int next = p.Hero.Fatigue + 1, taken = Drawn(p);
                Check(taken == next || p.Hero.Fatigue == next, $"and the next empty draw is {next} (took {taken})");
                Shown(game, "after a hero card");
            }
        }

        // ---- keywords
        AutoToken Token(Game game, IPlayable card, int viewer, int layout = 4)
        {
            var state = Encode(game, viewer, layout, out var pointers);
            return pointers.TryGetValue(card.Id, out int at) ? state.Tokens[at - 1] : null;
        }
        string Words(AutoToken t) => t == null ? "no token" : string.Join(" ", AutoKeywordTags.Where((_, i) => t.Attrs[48 + i] == 1).Select(x => x == GameTag.CANT_BE_TARGETED_BY_SPELLS ? "ELUSIVE" : x.ToString()));
        {
            var game = Fixture();
            var (p, q) = (game.CurrentPlayer, game.CurrentPlayer.Opponent);
            ClearHand(p); ClearHand(q);
            void Same(IPlayable card, string want, string what)
            {
                foreach (int viewer in card.Zone.Type == Zone.HAND ? new[] { card.Controller.PlayerId } : [1, 2])
                {
                    string got = Words(Token(game, card, viewer));
                    Check(got == want, $"{what}, seen by player {viewer}: [{got}]" + (got == want ? "" : $" expected [{want}]"));
                }
            }
            foreach (var (id, want) in new[] { ("CORE_BT_187", "CHARGE"), ("CATA_469", "RUSH"), ("BE_285", "LIFESTEAL"), ("BE_193", "POISONOUS"),
                ("CORE_ULD_723", "REBORN"), ("MEND_506", "ELUSIVE"), ("CORE_EX1_002", "TRADEABLE"), ("CS2_182", "") })
            {
                var inHand = Add(p, id, Zone.HAND);
                Console.WriteLine($"     {id} {inHand.Card.Name}: hand [{Words(Token(game, inHand, p.PlayerId))}], expected at least [{want}]");
                Check(Words(Token(game, inHand, p.PlayerId)).Contains(want), $"{id} in hand");
                var old = Token(game, inHand, p.PlayerId, 3);
                var now = Token(game, inHand, p.PlayerId);
                Check(old.Attrs.SequenceEqual(now.Attrs[..48]), $"{id}: attributes 0-47 as in layout 3");
                ClearHand(p);
                foreach (var owner in new[] { p, q })
                {
                    var minion = (Minion)Add(owner, id, Zone.PLAY);
                    string shown = want == "TRADEABLE" ? "" : want;
                    foreach (int viewer in new[] { 1, 2 }) Check(Words(Token(game, minion, viewer)).Contains(shown) && !Words(Token(game, minion, viewer)).Contains("TRADEABLE"), $"{id} on player {owner.PlayerId}'s board, seen by {viewer}");
                    minion.Silence();
                    Same(minion, "", $"{id} silenced");
                    owner.BoardZone.Remove(minion);
                }
            }
            // A minion that becomes an assembled card after its keywords were read (the engine used to keep the old Elusive).
            var parts = (Minion)Add(p, "BE_861", Zone.HAND);
            Same(parts, "REBORN", "before assembling");
            Generic.ChangeEntityBlock(p, parts, Card.CreateAssembledCard(Cards.FromId("BE_861"), Cards.FromId("CATA_133"), Cards.FromId("BE_861")), false);
            Same(parts, "ELUSIVE", "assembled from an Elusive top half");
            ClearHand(p);
            var plain = (Minion)Add(p, "CS2_182", Zone.PLAY);
            plain.IsRush = true; plain.HasLifeSteal = true; plain[GameTag.REBORN] = 1;
            Same(plain, "RUSH LIFESTEAL REBORN", "granted on the board");
            var murmy = (Minion)Add(q, "CORE_ULD_723", Zone.PLAY);
            Same(murmy, "REBORN", "Reborn unused");
            murmy.ToBeDestroyed = true; game.DeathProcessingAndAuraUpdate();
            var back = q.BoardZone.FirstOrDefault(m => m.Card.Id == "CORE_ULD_723");
            Check(back != null && back.Id != murmy.Id, "Reborn brought it back");
            if (back != null) Same(back, "", "Reborn used");
        }

        // ---- rituals, objectives and Sigils
        foreach (string id in new[] { "BE_726", "BE_005", "BE_085", "BE_873", "CATA_528", "FIR_902" })
            foreach (int seat in new[] { 1, 2 })
            {
                var def = Cards.FromId(id);
                var game = Fixture(def.Class is CardClass.NEUTRAL or CardClass.INVALID ? CardClass.MAGE : def.Class, filler: id, cards: 20);
                if (seat == 2) End(game);
                var (p, q) = (game.CurrentPlayer, game.CurrentPlayer.Opponent);
                p.UsedMana = 0;
                var card = p.HandZone.First(c => c.Card.Id == id);
                Check(!Encode(game, q.PlayerId, 4, out _).OppPlayed.Any(c => c.Id == id), $"{id} by {seat}: not public in hand");
                var play = p.Options().FirstOrDefault(t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD && t.Source?.Id == card.Id);
                Check(play != null, $"{id} {def.Name} can be played");
                if (play == null) continue;
                Apply(game, play);
                for (int i = 0; i < 20 && p.Choice != null; i++) Apply(game, p.Options()[0]);
                bool ritual = ObjectiveRules.IsObjective(card);
                Check(ritual ? ObjectiveRules.IsActive(card) : SigilRules.IsActive(card), $"{id} waits in play as a {(ritual ? "ritual" : "Sigil")}");
                int left = ritual ? card[GameTag.QUEST_PROGRESS_TOTAL] : 1, total = left;
                for (int turn = 0; turn < 12; turn++)
                {
                    bool active = card.Zone == p.SecretZone;
                    foreach (int viewer in new[] { 1, 2 })
                    {
                        var state = Encode(game, viewer, 4, out var pointers);
                        int zone = viewer == p.PlayerId ? 6 : 7;
                        var shown = state.Tokens.Where(t => t.Zone is 6 or 7 && t.CardId == id && t.Attrs[1] == 1).ToArray();
                        bool ok = active ? shown.Length == 1 && shown[0].Zone == zone && shown[0].Attrs[11] == 1 && Math.Abs(shown[0].Attrs[10] - left / 5f) < 1e-6
                            : shown.Length == 0;
                        Check(ok, $"{id} by {seat}, half turn {turn}, seen by {viewer}: " + (active ? $"{left} of {total} left" : "gone") + (ok ? "" : $" but got {JsonSerializer.Serialize(shown, AutoJson)}"));
                        if (viewer == q.PlayerId) Check(state.OppPlayed.Any(c => c.Id == id), $"{id}: among the cards the opponent played");
                        if (turn == 0) Check(!Encode(game, viewer, 3, out _).Tokens.Any(t => t.Zone is 6 or 7 && t.CardId == id && t.Attrs[1] == 1), $"{id}: no token in layout 3");
                    }
                    if (!active) break;
                    End(game);
                    for (int i = 0; i < 20 && game.CurrentPlayer.Choice != null; i++) Apply(game, game.CurrentPlayer.Options()[0]);
                    if (game.CurrentPlayer == p) left--;
                }
                Check(card.Zone != p.SecretZone && left == 0, $"{id} went off when the countdown ended ({left})");
            }

        if (options.TryGetValue("keywords", out var output))
        {
            using var file = new StreamWriter(output);
            var game = Fixture();
            var p = game.CurrentPlayer;
            ClearHand(p);
            foreach (var card in Cards.All.Where(c => c.Type is CardType.MINION or CardType.SPELL or CardType.WEAPON).OrderBy(c => c.Id, StringComparer.Ordinal))
            {
                if (File.Exists("exp/decks/ladder-3722/effects.json") && !AutoEffectCards.Value.Contains(card.Id)) continue;
                var row = new Dictionary<string, object> { ["id"] = card.Id };
                var inHand = Add(p, card.Id, Zone.HAND);
                row["hand"] = Token(game, inHand, p.PlayerId)?.Attrs[48..55];
                ClearHand(p);
                if (card.Type == CardType.MINION)
                {
                    var minion = (Minion)Add(p, card.Id, Zone.PLAY);
                    row["board"] = Token(game, minion, p.PlayerId)?.Attrs[48..55];
                    p.BoardZone.Remove(minion);
                }
                file.WriteLine(JsonSerializer.Serialize(row));
            }
        }
        // ---- layout 6: the number in the text of both hero powers (plays toward the doubled Battlecry, damage of the upgraded power)
        void PowerNumber(Game game, string id, int player, int number, string what)
        {
            foreach (int viewer in new[] { 1, 2 })
            {
                AutoToken Power(int layout) => Encode(game, viewer, layout, out _).Tokens
                    .Single(t => t.Zone == (viewer == player ? 6 : 7) && t.Attrs[0] == 1);
                var five = Power(5);
                var six = Power(6);
                Check(six.CardId == id && six.Attrs[10] == AutoSignedLog(number) && five.Attrs[10] == 0 &&
                    six.Attrs.Where((_, k) => k != 10).SequenceEqual(five.Attrs.Where((_, k) => k != 10)),
                    $"{what}: player {viewer} sees {number} on {id} ({six.Attrs[10]:0.000})");
                var (a, b) = (Encode(game, viewer, 5, out _), Encode(game, viewer, 6, out _));
                Check(a.Dense128.SequenceEqual(b.Dense128) && a.Tokens.Length == b.Tokens.Length && a.Tokens.Zip(b.Tokens)
                    .All(x => x.First.CardId == x.Second.CardId && (x.First.Attrs.SequenceEqual(x.Second.Attrs) || x.First.Attrs[0] == 1 && x.First.Zone is 6 or 7)),
                    $"{what}: nothing else differs from layout 5");
            }
        }
        foreach (bool history in new[] { true, false }) // training games keep no presentation history
        {
            var deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 29).Append(Cards.FromId("JAIL_800")).ToList();
            var game = new Game(new GameConfig
            {
                Player1HeroClass = CardClass.SHAMAN, Player2HeroClass = CardClass.SHAMAN, Player1Deck = [.. deck], Player2Deck = [.. deck],
                FormatType = FormatType.FT_STANDARD, RandomSeed = 1, StartPlayer = 1, Shuffle = false, SkipMulligan = true, History = history, Logging = false
            });
            game.StartGame();
            var p = game.CurrentPlayer;
            ClearHand(p);
            for (int played = 0; played <= 11; played++)
            {
                PowerNumber(game, "JAIL_800hp2", p.PlayerId, played % 5, $"Zee, {played} minions played, history {history}");
                foreach (var m in p.BoardZone.ToArray()) p.SetasideZone.Add(p.BoardZone.Remove(m));
                ClearHand(p);
                p.UsedMana = 0; p.BaseMana = 10;
                int deckBefore = p.DeckZone.Count;
                var card = Entity.FromCard(p, Cards.FromId("EX1_015"), zone: p.HandZone);
                // ---- layout 7: the Battlecry minions in the own hand carry the hero power while the next one is doubled
                var others = new[] { "CS2_182", "CS2_022" }.Select(id => Entity.FromCard(p, Cards.FromId(id), zone: p.HandZone)).ToArray();
                bool ready = played % 5 == 4;
                foreach (int viewer in new[] { 1, 2 })
                {
                    var (six, seven) = (Encode(game, viewer, 6, out _), Encode(game, viewer, 7, out _));
                    string Parts(AutoToken t) => string.Join(",", (t.CompIds ?? []).Zip(t.CompRoles ?? []));
                    var differ = six.Tokens.Zip(seven.Tokens).Where(x => Parts(x.First) != Parts(x.Second)).Select(x => x.Second).ToArray();
                    bool expected = ready && viewer == p.PlayerId;
                    Check(differ.Length == (expected ? 1 : 0) && (!expected || differ[0].CardId == "EX1_015" && differ[0].Zone == 3
                        && Parts(differ[0]) == $"({AutoDoublingPower}, {CompEnchantment})"), $"Zee, {played} played, player {viewer}: {differ.Length} cards marked");
                    Check(six.Tokens.Length == seven.Tokens.Length && six.Dense128.SequenceEqual(seven.Dense128) && six.Tokens.Zip(seven.Tokens)
                        .All(x => x.First.CardId == x.Second.CardId && x.First.Attrs.SequenceEqual(x.Second.Attrs)), $"Zee, {played} played, player {viewer}: nothing else differs from layout 6");
                }
                foreach (var other in others) p.HandZone.Remove(other);
                Apply(game, p.Options().OfType<PlayCardTask>().First(t => t.Source.Id == card.Id));
                Check(deckBefore - p.DeckZone.Count == (played % 5 == 4 ? 2 : 1), $"Zee: play {played + 1} draws {deckBefore - p.DeckZone.Count}");
            }
            // The search keeps hand tokens of cards it did not touch: the mark has to follow the count there too.
            ClearHand(p);
            Entity.FromCard(p, Cards.FromId("EX1_015"), zone: p.HandZone);
            var fair = FairBotState.Create(game, p.PlayerId, 17, DeckStyle.Control);
            var owner = Seat(fair.FingerprintGame, p.PlayerId);
            var power = owner.HeroPowers.Single(h => h.Card.Id == AutoDoublingPower);
            var cache = new TurnEvalCache(fair, owner, new BrainOptions());
            AutoToken last = null;
            int kept = 0;
            foreach (int count in new[] { 3, 4, 4, 0, 0, 3, 4, 0 })
            {
                SabberStoneCore.CardSets.Client.Sets.MugZee.SetZeeProgress(power, count);
                AutoToken Card(TurnEvalCache used) => EncodeAutoState(fair.FingerprintGame, owner, fair.Facts, [], new double[12], 0, out _,
                    cache: used, layout: 7).Tokens.Single(t => t.Zone == 3 && t.CardId == "EX1_015");
                var (cached, fresh) = (Card(cache), Card(null));
                bool marked = cached.CompIds?.Contains(AutoDoublingPower) ?? false;
                if (ReferenceEquals(cached, last)) kept++;
                last = cached;
                Check(marked == (count == 4) && (cached.CompIds ?? []).SequenceEqual(fresh.CompIds ?? []) && (cached.CompRoles ?? []).SequenceEqual(fresh.CompRoles ?? [])
                    && cached.Attrs.SequenceEqual(fresh.Attrs), $"token cache at count {count}: {(marked ? "marked" : "not marked")}, history {history}");
            }
            cache.ReleaseTokens();
            Check(kept == 3, $"token cache: {kept} of 3 unchanged tokens reused, history {history}");
        }
        {
            var game = Fixture(CardClass.WARLOCK);
            var p = game.CurrentPlayer;
            foreach (int damage in new[] { 2, 3, 4 })
            {
                p.UsedMana = 0;
                var card = Entity.FromCard(p, Cards.FromId("JAIL_EVENT_101"), zone: p.HandZone);
                Apply(game, p.Options().OfType<PlayCardTask>().First(t => t.Source.Id == card.Id));
                PowerNumber(game, "JAIL_EVENT_101hp", p.PlayerId, damage, $"upgraded power, {damage} damage");
                var next = game.Clone();
                var own = next.CurrentPlayer;
                own.UsedMana = 0;
                int health = own.Opponent.Hero.Health + own.Opponent.Hero.Armor;
                Apply(next, own.Options().OfType<HeroPowerTask>().First());
                Check(health - own.Opponent.Hero.Health - own.Opponent.Hero.Armor == damage, $"upgraded power deals {damage}");
            }
        }
        // ---- a pending choice can be simulated from the chooser's view: both picks of an assembly, the card looked at by Ancient Augur
        foreach (var (id, cls, history) in new[] { "BE_553", "BE_851", "JAIL_303" }.SelectMany(id => new[] { 0, 3 }
            .Select(turns => (id, id == "JAIL_303" ? CardClass.WARLOCK : CardClass.HUNTER, turns))))
        {
            var game = Fixture(cls, standard: true);
            game.RestoreOfflinePools(ExperimentMeta.Load("black-empire").Manifest);
            for (int i = 0; i < history * 2; i++) End(game);
            var p = game.CurrentPlayer;
            p.UsedMana = 0;
            var card = Entity.FromCard(p, Cards.FromId(id), zone: p.HandZone);
            if (p.Opponent.HandZone.Count == 0) Entity.FromCard(p.Opponent, Cards.FromId("CS2_182"), zone: p.Opponent.HandZone);
            Apply(game, p.Options().OfType<PlayCardTask>().First(t => t.Source.Id == card.Id));
            int picks = 0;
            while (p.Choice != null && picks < 5)
            {
                var offers = p.Options().OfType<ChooseTask>().ToArray();
                int simulated = 0;
                string error = "";
                foreach (var option in offers)
                    try
                    {
                        var next = FairBotState.Create(game, p.PlayerId, 17, DeckStyle.Control).Apply(BotAction.From(option));
                        while (next.HasPendingChoice) next = next.Apply(next.Actions[0]);
                        simulated++;
                    }
                    catch (Exception e) { error = e.GetBaseException().Message; }
                Check(offers.Length > 0 && simulated == offers.Length, $"{id} pick {picks + 1}: {simulated} of {offers.Length} simulated {error}");
                Apply(game, offers[0]);
                picks++;
            }
            Check(picks == (id == "JAIL_303" ? 1 : 2), $"{id}: {picks} picks; hand {string.Join(",", p.HandZone.Select(c => c.Card.Id))}; pool {(id == "JAIL_303" ? 0 : SabberStoneCore.Actions.AssembleRules.Candidates(game, p, id, card.Card.AssetId).Count(c => c.IsRace(id == "BE_553" ? Race.MECHANICAL : Race.BEAST)))}");
            if (id != "JAIL_303") continue;
            // Its death discards the card, in the game and in the view of its owner.
            p.UsedMana = 0;
            var siphon = Entity.FromCard(p, Cards.FromId("CORE_EX1_309"), zone: p.HandZone);
            var kill = p.Options().OfType<PlayCardTask>().First(t => t.Source.Id == siphon.Id && t.HasTarget && t.Target.Id == card.Id);
            int held = p.Opponent.HandZone.Count;
            var view = FairBotState.Create(game, p.PlayerId, 17, DeckStyle.Control).Apply(BotAction.From(kill));
            Check(Seat(view.FingerprintGame, 3 - p.PlayerId).HandZone.Count == held - 1, $"{id}: death discards in the view");
            Apply(game, kill);
            Check(p.Opponent.HandZone.Count == held - 1, $"{id}: death discards in the game");
        }
        // ---- Elise's location: the Raptors (and the copy) get Snapping Plants' Attack whatever was picked first
        foreach (int tier in new[] { 1, 2, 3 })
            foreach (var (one, two) in new[] { (4, 5), (5, 4), (4, 7), (7, 4), (4, 6), (6, 5), (4, 3), (3, 4) })
            {
                if (tier == 1 && (one == 7 || two == 7)) continue;
                var game = Fixture(CardClass.DRUID);
                var p = game.CurrentPlayer;
                Card Component(int n) => Cards.FromId($"TLC_100t{tier}{n}");
                var old = (Minion)Entity.FromCard(p, Cards.FromId("CORE_AT_052"), zone: p.BoardZone);
                var place = Entity.FromCard(p, SabberStoneCore.Actions.CompositeLocationRules.Compose(
                    Cards.FromId("TLC_100t" + tier), Component(one), Component(two)), zone: p.BoardZone);
                int plus = one == 4 || two == 4 ? tier == 3 ? 4 : tier : 0;
                bool copies = one == 7 || two == 7;
                Apply(game, p.Options().First(t => t.Source?.Id == place.Id && (!copies || t.Target?.Id == old.Id)));
                if (one == 3 || two == 3)
                {
                    int hand = p.HandZone.Count;
                    Check(p.Choice != null && old.AttackDamage == old.Card.ATK, $"TLC_100t{tier} parts {one}+{two}: the spell is offered before the Attack");
                    if (p.Choice != null) Apply(game, p.Options().OfType<ChooseTask>().First());
                    Check(p.HandZone.Count == hand + 1 && p.Choice == null, $"TLC_100t{tier} parts {one}+{two}: one spell");
                }
                var fresh = p.BoardZone.Where(m => m.Id != old.Id && m is Minion).ToArray();
                int want = (one == 5 || two == 5 ? 2 : tier == 2 ? 3 : 5) + plus;
                Check(old.AttackDamage == old.Card.ATK + plus && p.Hero.AttackDamage == plus
                    && fresh.Length == (copies ? 1 : one == 5 || two == 5 ? tier == 3 ? 4 : tier : 0) && fresh.All(m => m.AttackDamage == want),
                    $"TLC_100t{tier} parts {one}+{two}: new minions {string.Join(",", fresh.Select(m => m.AttackDamage + "/" + m.Health))}, old +{old.AttackDamage - old.Card.ATK}");
                if (plus > 0) { End(game); Check(fresh.All(m => m.AttackDamage == want - plus), $"TLC_100t{tier} parts {one}+{two}: the Attack ends with the turn"); }
            }
        // ---- hidden cards that move in a simulated turn: stolen by a trial, by Rat Burglar, played by Ohn'ahra, kept by a map
        foreach (string id in new[] { "CAP_405tb1", "JAIL_205", "EDR_031", "TLC_515" })
        {
            var game = Fixture(CardClass.WARLOCK);
            End(game); End(game);
            var p = game.CurrentPlayer;
            p.UsedMana = 0;
            FairBotState View() => FairBotState.Create(game, p.PlayerId, 17, DeckStyle.Control);
            string error = "";
            int mine = 0, theirs = 0, decks = 0;
            void Simulate(BotAction action, Func<FairBotState, FairBotState> more = null)
            {
                var before = (p.HandZone.Count, p.Opponent.HandZone.Count, p.DeckZone.Count); error = "";
                try
                {
                    var next = View().Apply(action);
                    if (more != null) next = more(next);
                    var own = Seat(next.FingerprintGame, p.PlayerId);
                    (mine, theirs, decks) = (own.HandZone.Count - before.Item1, own.Opponent.HandZone.Count - before.Item2, own.DeckZone.Count - before.Item3);
                }
                catch (Exception e) { error = e.GetBaseException().Message + (e.GetBaseException() is NotSupportedException ? "" : e.GetBaseException().StackTrace); }
            }
            if (id is "JAIL_205" or "EDR_031")
            {
                Entity.FromCard(p, Cards.FromId(id), zone: p.BoardZone);
                Simulate(BotAction.From(EndTurnTask.Any(p)));
                Check(error == "" && (id == "JAIL_205" ? mine == 0 : decks == -3), $"{id}: the turn can be ended in the view {error} hand {mine}, theirs {theirs}, deck {decks}");
                continue;
            }
            ClearHand(p);
            var card = id == "TLC_515" ? Entity.FromCard(p, Cards.FromId(id), zone: p.HandZone) : Entity.FromCard(p, Cards.FromId(id), new EntityData {
                [GameTag.ZONE] = (int)Zone.HAND, [GameTag.MODULAR_ENTITY_PART_1] = 132843, [GameTag.MODULAR_ENTITY_PART_2] = 132843 }, zone: p.HandZone);
            var play = BotAction.From(p.Options().OfType<PlayCardTask>().First(t => t.Source.Id == card.Id));
            Simulate(play, next => { while (next.HasPendingChoice && next.Actions.Length > 0) next = next.Apply(next.Actions[0]); return next; });  // an offer from an unknown deck ends the line
            Check(error == "" && (id == "TLC_515" ? mine >= -1 : mine == 1 && theirs == -2), $"{id}: played in the view {error} hand {mine}, theirs {theirs}, deck {decks}");
            if (id != "TLC_515") continue;
            Apply(game, p.Options().OfType<PlayCardTask>().First(t => t.Source.Id == card.Id));
            if (p.Choice == null) { Check(false, "TLC_515: no offer (one kind of card in the deck?)"); continue; }
            foreach (var option in p.Options().OfType<ChooseTask>().ToArray()) { Simulate(BotAction.From(option)); Check(error == "", $"TLC_515: pick in the view {error}"); }
        }
        // ---- layout 7: a locked hand card is not affordable (attribute 2); it is affordable exactly when the engine lets it be played
        void Locks(Game game, string what, params (string Id, bool Locked)[] cards)
        {
            var p = game.CurrentPlayer;
            p.UsedMana = 0; p.BaseMana = 10;
            var fair = FairBotState.Create(game, p.PlayerId, 17, DeckStyle.Control);
            var owner = Seat(fair.FingerprintGame, p.PlayerId);
            var cache = new TurnEvalCache(fair, owner, new BrainOptions());
            var offered = p.Options().OfType<PlayCardTask>().Select(t => t.Source.Card.Id).ToHashSet();
            foreach (var used in new[] { null, cache, cache })
            {
                AutoState State(int layout) => EncodeAutoState(fair.FingerprintGame, owner, fair.Facts, [], new double[12], 0, out _,
                    cache: used, layout: layout);
                var seven = State(7);
                var six = used == null ? State(6) : null;
                foreach (var (id, locked) in cards)
                {
                    var token = seven.Tokens.Single(t => t.Zone == 3 && t.CardId == id);
                    Check(token.Attrs[2] == (locked ? 0 : 1) && offered.Contains(id) == !locked, $"{what}: {id} {(locked ? "locked" : "free")}, cache {used != null}");
                    if (six == null) continue;
                    var before = six.Tokens.Single(t => t.Zone == 3 && t.CardId == id);
                    Check(before.Attrs[2] == 1 && before.Attrs.Where((_, k) => k != 2).SequenceEqual(token.Attrs.Where((_, k) => k != 2)),
                        $"{what}: {id} differs from layout 6 only in that attribute");
                }
            }
            cache.ReleaseTokens();
        }
        void EndTurns(Game game, int count) { for (int i = 0; i < count; i++) End(game); }
        IPlayable InHand(Controller p, string id) => Entity.FromCard(p, Cards.FromId(id), zone: p.HandZone);
        {
            const string yeti = "CS2_182", spell = "CS2_022", prepared = "JAIL_435";
            foreach (var (id, minions) in new[] { ("BE_EVENT_100", true), ("BE_EVENT_101", false) })
            {
                var game = Fixture();
                var p = game.CurrentPlayer;
                p.UsedMana = 0; p.BaseMana = 10;
                ClearHand(p);
                Add(p.Opponent, yeti, Zone.PLAY); // a target for the spell
                InHand(p, "EX1_015"); InHand(p, spell);
                var card = InHand(p, id);
                Locks(game, $"before {id}", ("EX1_015", false), (spell, false));
                Apply(game, p.Options().OfType<PlayCardTask>().First(t => t.Source.Id == card.Id));
                Locks(game, $"after {id}", ("EX1_015", !minions), (spell, minions));
                EndTurns(game, 2);
                Locks(game, $"turn after {id}", ("EX1_015", false), (spell, false));
            }
            {
                var game = Fixture();
                var p = game.CurrentPlayer;
                p.UsedMana = 0; p.BaseMana = 10;
                ClearHand(p);
                InHand(p, prepared); InHand(p, "EX1_015");
                Locks(game, "before preparing", (prepared, false), ("EX1_015", false));
                Apply(game, p.Options().OfType<PrepareCardTask>().First());
                Locks(game, "prepared", (prepared, true), ("EX1_015", false));
                EndTurns(game, 2);
                Locks(game, "prepared last turn", (prepared, false), ("EX1_015", false));
            }
            foreach (var (what, enchantment, ends) in new[] { ("Low Security Wing", "JAIL_987e", 0), ("Emerald Bounty", "EDR_234e2", 2), ("Daze", "CATA_215e", 1), ("Renferal", "EDR_526e", 1) })
            {
                var game = Fixture();
                var p = game.CurrentPlayer;
                p.UsedMana = 0; p.BaseMana = 10;
                ClearHand(p);
                var card = InHand(p, yeti);
                InHand(p, "EX1_015"); InHand(p, "CS2_231");
                PlayLockRules.LockHand(card, p.Hero, enchantment, ends);
                Locks(game, what, (yeti, true), ("EX1_015", false));
                if (ends == 0) Apply(game, p.Options().OfType<PlayCardTask>().First(t => t.Source.Card.Id == "CS2_231"));
                else
                {
                    EndTurns(game, 2);
                    if (ends == 2)
                    {
                        Check(PlayLockRules.BlocksPlay(card), $"{what}: still locked after one turn");
                        EndTurns(game, 2);
                    }
                }
                Check(!PlayLockRules.BlocksPlay(card), $"{what}: free again");
                p.UsedMana = 0; p.BaseMana = 10;
                Check(Encode(game, p.PlayerId, 7, out _).Tokens.First(t => t.Zone == 3 && t.CardId == yeti).Attrs[2] == 1, $"{what}: affordable again");
            }
        }
        // ---- layout 7: a card paid with Corpses is affordable with enough Corpses, whatever the mana
        {
            var deck = Enumerable.Repeat(Cards.FromId("CS2_182"), 20).ToList();
            var game = new Game(new GameConfig
            {
                Player1HeroClass = CardClass.DEATHKNIGHT, Player2HeroClass = CardClass.DEATHKNIGHT, Player1Deck = [.. deck], Player2Deck = [.. deck],
                FormatType = FormatType.FT_STANDARD, RandomSeed = 1, StartPlayer = 1, Shuffle = false, SkipMulligan = true, EnableCorpses = true, Logging = false
            });
            game.StartGame();
            var p = game.CurrentPlayer;
            ClearHand(p);
            var card = InHand(p, "TLC_436");
            foreach (var (corpses, mana) in new[] { (0, 10), (4, 10), (5, 0), (9, 10) })
            {
                p[GameTag.CORPSES] = corpses;
                p.UsedMana = 0; p.BaseMana = mana;
                bool offered = p.Options().OfType<PlayCardTask>().Any(t => t.Source.Id == card.Id);
                float Flag(int layout) => Encode(game, p.PlayerId, layout, out _).Tokens.Single(t => t.Zone == 3 && t.CardId == "TLC_436").Attrs[2];
                Check(offered == corpses >= 5 && Flag(7) == (offered ? 1 : 0) && Flag(6) == (mana >= 5 ? 1 : 0),
                    $"{corpses} Corpses, {mana} mana: flag {Flag(7)}, layout 6 {Flag(6)}, offered {offered}");
            }
        }
        // ---- a silenced minion: a plain body with its own stats, and what it gains later counts
        foreach (string id in new[] { "CAP_106", "CAP_104", "END_022", "JAIL_912", "DINO_410" })
        {
            var game = Fixture(CardClass.PALADIN);
            var p = game.CurrentPlayer;
            ClearHand(p);
            var minion = (Minion)Entity.FromCard(p, Cards.FromId(id));
            Generic.SummonBlock(game, minion, 0, minion);
            AutoToken Body(int viewer, int layout = 9) => Encode(game, viewer, layout, out _).Tokens.Single(t => t.Zone == (viewer == p.PlayerId ? 4 : 5));
            Check(Body(1).CardId == id && Body(2).CardId == id, $"{id}: itself before the Silence");
            minion.Silence();
            game.AuraUpdate();
            foreach (int viewer in new[] { 1, 2 })
            {
                var t = Body(viewer);
                Check(t.CardId == AutoSilencedBody && t.Attrs[18] == 1 && t.Attrs[0] == AutoStat(minion.AttackDamage) && t.Attrs[1] == AutoStat(minion.Health) && t.CompIds == null
                    && t.Attrs[5] == 0, $"{id}: plain body for player {viewer}, {t.Attrs[0]}/{t.Attrs[1]}, parts {string.Join(",", t.CompIds ?? [])}, deathrattle {t.Attrs[5]}");
            }
            Check(Body(1, 6).CardId == id, $"{id}: layout 6 unchanged");
            int attack = minion.AttackDamage, health = minion.Health;
            foreach (string spell in new[] { "CS2_092", "EX1_371", "EX1_158", "CS2_039" })
            {
                p.UsedMana = 0;
                InHand(p, spell);
                var play = p.Options().OfType<PlayCardTask>().FirstOrDefault(t => t.Source.Card.Id == spell && (!t.HasTarget || t.Target == minion));
                Check(play != null, $"{id}: {spell} can be played on it");
                if (play != null) Apply(game, play);
            }
            var full = Body(1);
            Check(minion.AttackDamage == attack + 4 && minion.Health == health + 4 && minion.HasDivineShield && minion.HasDeathrattle && minion.HasWindfury,
                $"{id}: +4/+4, Divine Shield, a new Deathrattle and Windfury work in the engine");
            Check(full.CardId == AutoSilencedBody && full.Attrs[0] == AutoStat(attack + 4) && full.Attrs[1] == AutoStat(health + 4) && full.Attrs[3] == 1 && full.Attrs[5] == 1 && full.Attrs[10] > 0
                && full.CompRoles.Contains(CompEnchantment) && full.CompIds.Any(c => c.StartsWith("EX1_158")), $"{id}: and the model sees them: {string.Join(",", full.CompIds ?? [])}");
            minion.HasDivineShield = false;
            minion.Destroy();
            game.DeathProcessingAndAuraUpdate();
            Check(p.BoardZone.Count == 1 && p.BoardZone[0].Card.Id == "EX1_158t", $"{id}: dies and only the new Deathrattle goes off: {string.Join(",", p.BoardZone.Select(m => m.Card.Id))}");
        }
        Console.WriteLine(failures == 0 ? "all ok" : $"{failures} FAILED");
        return failures == 0 ? 0 : 1;
    }

    private static readonly Lazy<HashSet<string>> AutoEffectCards = new(() =>
    {
        using var json = JsonDocument.Parse(File.ReadAllText("exp/decks/ladder-3722/effects.json"));
        var root = json.RootElement;
        if (root.TryGetProperty("cards", out var cards)) root = cards;
        return root.EnumerateObject().Select(c => c.Name).ToHashSet();
    });
}
