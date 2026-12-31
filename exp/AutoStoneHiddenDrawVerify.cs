extern alias simulator;
using System.Diagnostics;
using System.Text.Json;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;
using Simulation = simulator::HsSim.Simulation;

// autostone-hidden-draw-verify decks=PATH [first=N] [seeds=N] [workers=N] [every=5] [out=REPORT.json]
// Does the acting side use hidden information when it searches?
// 1. Search: at sampled decisions it searches the live game and a copy with the own deck shuffled, the opposing hidden
//    cards replaced and the RNG reseeded. Choice, values and planned line must be identical. The control searches the
//    live game with another world seed: it must often differ, or the check could not see a leak.
// 2. Draw order: how often a card of the sampled own deck sits at its real position, against chance.
// With AUTOSTONE_SHARED_ENTITIES=check every simulated state is also encoded a second time after the copy got entities of its own.
// 3. Attack-lethal probe: it runs on an exact copy of the live game. A lethal that disappears when hidden cards and RNG
//    change used information the player does not have.
internal static partial class TurnValueExperiment
{
    /// <summary>Values and logits from a hash of the whole encoded state, so any visible difference changes the search.</summary>
    private sealed class StateHashEvaluator : IAutoStoneEvaluator
    {
        private readonly AutoMockEvaluator actions = new(AutoLatestFeatureLayout, true);
        public bool UsesHandTokens => true;
        public bool NeedsEventHistory => false;
        public int FeatureLayout => AutoLatestFeatureLayout;

        [ThreadStatic] public static List<string> Seen;

        private static float Value(AutoState state)
        {
            Seen?.Add(JsonSerializer.Serialize(state, AutoJson));
            uint hash = 2166136261;
            foreach (byte b in JsonSerializer.SerializeToUtf8Bytes(state, AutoJson)) hash = (hash ^ b) * 16777619;
            return hash % 100003 / 100003f * 4 - 2;
        }

        public (float ValueLogit, float[] PolicyLogits) EvaluateStep(AutoState state, AutoEvent[] events, AutoAction[] legal) =>
            (Value(state), actions.EvaluateStep(state, events, legal).PolicyLogits);
        public (float ValueLogit, float[] PolicyLogits)[] EvaluateSteps(AutoState[] states, AutoEvent[][] events, AutoAction[][] legal) =>
            legal.Select((set, i) => EvaluateStep(states[i], events[i], set)).ToArray();
        public float[] EvaluateValues(AutoState[] states, AutoEvent[][] histories) => states.Select(Value).ToArray();
        public IReadOnlyList<int> ChooseMulligan(MulliganCard[] offered, bool hasCoin, IReadOnlyList<string> deckCardIds,
            CardClass ownClass, CardClass oppClass, int seed, int drawsPerMask) => [];
    }

    public static int AutoStoneHiddenDrawVerify(string[] args)
    {
        var options = V7Options(args);
        options.TryAdd("first", "7980000");
        int every = Math.Max(1, V7Int(options, "every", 5));
        var run = new AutoRun(options, seeds: 4);
        string[] pool = run.Decks.SelectMany(d => d.Main).Select(c => c.Id).Distinct().Order(StringComparer.Ordinal).ToArray();
        var search = AutoSearch(new Dictionary<string, string>
        {
            ["rollout_k"] = "16", ["ev_rerank_top"] = "8", ["gumbel_scale"] = "0", ["ev_prior_lambda"] = "0.03", ["placement_rule"] = "1",
        }, duel: true);
        var gate = new object();
        var failures = new List<object>();
        var lucky = new List<object>();
        var unmarked = new SortedDictionary<string, int>(StringComparer.Ordinal);
        var forgotten = new SortedDictionary<string, int>(StringComparer.Ordinal);
        long shownCards = 0;
        long games = 0, searches = 0, mismatches = 0, controlDiffers = 0, slots = 0, hits = 0, topHits = 0, tops = 0, probes = 0, lethals = 0, uncertain = 0;
        double expected = 0, topExpected = 0;
        var timer = Stopwatch.StartNew();
        run.Play(1, (index, seed, seat, _, primary, opponent) =>
        {
            var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
            var trace = new AutoMatchTrace(seed, deck1, deck2, run.Brain, captureOpening: true, privileged: false) { UsesHandTokens = true };
            var random = new Random(Salt(seed, seat, 733));
            try
            {
                var model = new StateHashEvaluator();
                var live = CreateGame(primary, opponent, seat, seed, run.Meta);
                for (int step = 0; live.State != State.COMPLETE; step++)
                {
                    var legal = Legal(live, step);
                    trace.BeforeDecision(live);
                    var ctrl = legal[0].Controller;
                    int actor = ctrl.PlayerId;
                    if (live.Step != Step.BEGIN_MULLIGAN && ctrl.Choice == null && legal.Count > 1)
                    {
                        Probe(live, legal.ToArray(), actor, step);
                        if (step % every == 0) Audit(live, actor, step);
                    }
                    var task = live.Step == Step.BEGIN_MULLIGAN ? legal[random.Next(legal.Count)] : LocalBot.Choose(legal);
                    trace.BeforeEndTurn(live, legal, task);
                    trace.BeforeTask(live, legal, task, false);
                    Apply(live, task);
                    trace.AfterTask(live);
                }
                Interlocked.Increment(ref games);

                string Search(Game game, int actor, int policySeed) => Tried(() => Searched(game, actor, policySeed));

                static string Tried(Func<string> read)
                {
                    try { return read(); }
                    catch (Exception error) when (error is not OutOfMemoryException) { return "threw " + error.ToString()[..Math.Min(1500, error.ToString().Length)]; }
                }

                string Searched(Game game, int actor, int policySeed)
                {
                    var policy = new AutoStoneSeatPolicy(model, policySeed, actor, actor == 1 ? deck1 : deck2, 0, 0, search, trace, 0, 1);
                    var facts = trace.Facts(game, Seat(game, actor));
                    var tasks = AutoFilterActions(Legal(game, 0), facts, false, search.PlacementRule);
                    if (tasks.Length < 2) return null;
                    var result = policy.ChooseGumbelSearch(game, tasks, 0, new float[tasks.Length], false, false, capturePath: true);
                    return JsonSerializer.Serialize(new { result.Chosen, Best = result.BestQ.Select(q => q.ToString("R")), result.Visits,
                        Path = result.Path?.Select(move => move.ToString()) });
                }

                IEnumerable<AutoToken> OpposingHand(Game game, int actor) =>
                    trace.EncodePublic(game, Seat(game, actor)).Tokens.Where(t => t.CardId == "__PUBLIC_OPP_HAND__");

                // A copy starts a new packet log, which held the public promise of quest rewards: mark the cards it forgot.
                Game PublicCopy(Game game, int actor)
                {
                    var copy = game.CloneExact(history: true);
                    var forgotten = OpposingHand(copy, actor).Where(t => t.Attrs[13] == 0).Select(t => t.Slot).ToHashSet();
                    foreach (var token in OpposingHand(game, actor).Where(t => t.Attrs[13] == 1 && forgotten.Contains(t.Slot)))
                        Seat(copy, 3 - actor).HandZone[token.Slot][GameTag.REVEALED] = 1;
                    return copy;
                }

                Game Altered(Game game, int actor, int parts = 7)
                {
                    var copy = PublicCopy(game, actor);
                    if ((parts & 1) != 0) copy.SetRandomSeed(random.Next());
                    if ((parts & 2) != 0) Seat(copy, actor).DeckZone.Shuffle();
                    if ((parts & 4) == 0) return copy;
                    var viewer = Seat(game, actor);
                    var hidden = OpposingHand(game, actor).Where(t => t.Attrs[13] == 0).Select(t => t.Slot).ToArray();
                    // The encoder leaves some publicly known hand cards unmarked (Ectoplasm CAP_805t, given to both players in the open).
                    // The search world rightly keeps them, so they are not hidden information.
                    var known = Seat(FairBotState.Create(game, actor, 1, DeckStyle.Control, new FairOptions { TrackOwnDeck = true,
                        Observations = trace.Ledger(actor), RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                        ShowOwnCarriedCards = true, ShowPublicCaptures = true }).FingerprintGame, 3 - actor).HandZone;
                    var open = hidden.Where(slot => slot < known.Count && known[slot] is not Unknown).ToArray();
                    if (open.Length > 0)
                        lock (gate) foreach (int slot in open) unmarked[known[slot].Card.Id] = unmarked.GetValueOrDefault(known[slot].Card.Id) + 1;
                    hidden = hidden.Except(open).ToArray();
                    // A card set on fire by Destructive Phoenix shows its countdown to both players; replacing it would remove the fire.
                    var foe = Seat(game, 3 - actor).HandZone;
                    // Ido's spell (TLC_241t) is public by the rules: its creator is seen, and Ido makes another one when it is gone.
                    hidden = hidden.Where(slot => slot >= foe.Count || foe.ReadSlot(slot)[SabberStoneCore.Actions.Generic.RetainedSupplier] == 0 &&
                        foe.ReadSlot(slot).AppliedEnchantments?.Any(e => e.Card.Id == "CATA_EVENT_001e") != true).ToArray();
                    SwapHiddenCards(copy, Seat(copy, 3 - actor), hidden, pool, random);
                    return copy;
                }

                string Inputs(Game a, Game b, int actor)
                {
                    string x = JsonSerializer.Serialize(trace.EncodePublic(a, Seat(a, actor)), AutoJson), y = JsonSerializer.Serialize(trace.EncodePublic(b, Seat(b, actor)), AutoJson);
                    return x == y ? "same" : FirstDifference(x, y);
                }

                // The smallest set of opposing hidden cards whose replacement changes the search, with the first input that differs.
                string[] Cause(Game game, int actor)
                {
                    string baseline = Search(game, actor, seed);
                    var foe = Seat(game, 3 - actor);
                    Game Swapped(IEnumerable<(bool Hand, int Slot, string Id)> cards)
                    {
                        var copy = PublicCopy(game, actor);
                        var side = Seat(copy, 3 - actor);
                        foreach (var (hand, slot, id) in cards)
                        {
                            var card = hand ? side.HandZone.ReadSlot(slot) : side.DeckZone.ReadSlot(slot);
                            card.ActivatedTrigger?.Remove(); card.OngoingEffect?.Remove();
                            ReplaceUnknown(null, copy, side, card, id, hand ? -1 : slot);
                        }
                        return copy;
                    }
                    for (int trial = 0; trial < 60; trial++)
                    {
                        var cards = Enumerable.Range(0, foe.HandZone.Count).Select(i => (Hand: true, Slot: i)).Concat(Enumerable.Range(0, foe.DeckZone.Count).Select(i => (Hand: false, Slot: i)))
                            .Select(c => (c.Hand, c.Slot, Id: pool[random.Next(pool.Length)])).ToList();
                        if (Search(Swapped(cards), actor, seed) == baseline) continue;
                        foreach (var card in cards.ToArray())
                        {
                            var fewer = cards.Where(c => c != card).ToList();
                            if (Search(Swapped(fewer), actor, seed) != baseline) cards = fewer;
                        }
                        var changed = Swapped(cards);
                        return [$"trial {trial}, repeated {Enumerable.Range(0, 5).Count(_ => Search(Swapped(cards), actor, seed) != baseline)}/5", .. cards.Select(c =>
                        {
                            var old = c.Hand ? foe.HandZone.ReadSlot(c.Slot) : foe.DeckZone.ReadSlot(c.Slot);
                            return $"{(c.Hand ? "hand" : "deck")}{c.Slot} {old.Card.Id}#{old.Id} -> {c.Id}, trigger {old.ActivatedTrigger != null}";
                        }), "tags " + Tried(() => TagDiff(game, changed, actor))];
                    }
                    return [];
                }

                string[] SearchInputs(Game game, int actor)
                {
                    List<string> Record(Game source)
                    {
                        StateHashEvaluator.Seen = [];
                        Search(source, actor, seed);
                        var seen = StateHashEvaluator.Seen; StateHashEvaluator.Seen = null;
                        return seen;
                    }
                    var x = Record(game);
                    for (int trial = 0; trial < 20; trial++)
                    {
                        var y = Record(Altered(game, actor, 4));
                        int i = 0;
                        while (i < x.Count && i < y.Count && x[i] == y[i]) i++;
                        if (i < x.Count && i < y.Count) return [$"input {i} of {x.Count}/{y.Count}", FirstDifference(x[i], y[i]), x[i], y[i]];
                    }
                    return [];
                }

                string TagDiff(Game a, Game b, int actor)
                {
                    HashSet<string> Dump(Game source)
                    {
                        var game = FairBotState.CreateTemplate(source, actor, DeckStyle.Control, new FairOptions { TrackOwnDeck = true,
                            Observations = trace.Ledger(actor), RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                            ShowOwnCarriedCards = true, ShowPublicCaptures = true }).Instantiate(Salt(seed, actor, source.Turn)).FingerprintGame;
                        var set = new HashSet<string>();
                        void Tags(string name, Entity entity)
                        {
                            foreach (GameTag tag in Enum.GetValues<GameTag>()) { int v = entity[tag]; if (v != 0) set.Add($"{name}.{tag}={v}"); }
                        }
                        foreach (var player in new[] { game.Player1, game.Player2 })
                        {
                            Tags("player" + player.PlayerId, player);
                            Tags("hero" + player.PlayerId, player.Hero);
                            foreach (var card in player.HandZone.Concat<IPlayable>(player.BoardZone).Concat(player.DeckZone).Concat(player.GraveyardZone).Concat(player.SetasideZone).Concat(player.SecretZone))
                            {
                                if (card is Entity entity) Tags($"P{player.PlayerId}:{card.Zone?.Type}:{card.Card.Id}#{card.Id}", entity);
                                foreach (var e in card.AppliedEnchantments ?? []) set.Add($"P{player.PlayerId}:{card.Zone?.Type}#{card.Id}+{e.Card.Id}({e.CapturedCard?.Id})");
                            }
                        }
                        foreach (var trigger in game.Triggers) set.Add("trigger:" + trigger);
                        return set;
                    }
                    var x = Dump(a); var y = Dump(b);
                    var gone = x.Except(y).Take(6).ToArray(); var added = y.Except(x).Take(6).ToArray();
                    return gone.Length + added.Length == 0 ? "" : string.Join(" ", gone) + " => " + string.Join(" ", added);
                }

                string OwnDecks(Game a, Game b, int actor)
                {
                    string[] Sample(Game source) => Ids(Seat(FairBotState.CreateTemplate(source, actor, DeckStyle.Control, new FairOptions { TrackOwnDeck = true,
                        Observations = trace.Ledger(actor), RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                        ShowOwnCarriedCards = true, ShowPublicCaptures = true }).Instantiate(Salt(seed, actor, source.Turn)).FingerprintGame, actor)).Order(StringComparer.Ordinal).ToArray();
                    string Minus(string[] x, string[] y) { var left = x.ToList(); foreach (var id in y) left.Remove(id); return string.Join(",", left); }
                    var real = Ids(Seat(a, actor)); var x = Sample(a); var y = Sample(b);
                    return $"n={real.Length} live-real [{Minus(x, real)}] real-live [{Minus(real, x)}] swapped-real [{Minus(y, real)}] real-swapped [{Minus(real, y)}]";
                }

                // Hidden cards of the opponent that were made by, or came from, something other than their own deck list.
                string Foreign(Game game, int actor)
                {
                    var foe = Seat(game, 3 - actor);
                    var list = (foe.PlayerId == 1 ? deck1 : deck2).Main.Select(c => c.Id).ToHashSet();
                    return string.Join(" ", foe.HandZone.Concat<IPlayable>(foe.DeckZone).Where(c => !list.Contains(c.Card.Id))
                        .Select(c => $"{c.Zone.Type}:{c.Card.Id}<-{(game.IdEntityDic.TryGetValue(c[GameTag.CREATOR], out var by) ? by.Card.Id : "?")}"));
                }

                string Worlds(Game a, Game b, int actor)
                {
                    string Dump(Game source)
                    {
                        var game = FairBotState.CreateTemplate(source, actor, DeckStyle.Control, new FairOptions { TrackOwnDeck = true,
                            Observations = trace.Ledger(actor), RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                            ShowOwnCarriedCards = true, ShowPublicCaptures = true }).Instantiate(Salt(seed, actor, source.Turn)).FingerprintGame;
                        var text = new System.Text.StringBuilder();
                        foreach (var player in new[] { Seat(game, actor), Seat(game, 3 - actor) })
                        {
                            foreach (var (name, zone) in new (string, IEnumerable<IPlayable>)[] { ("hand", player.HandZone), ("board", player.BoardZone), ("deck", player.DeckZone), ("grave", player.GraveyardZone), ("secret", player.SecretZone) })
                                foreach (var card in zone)
                                    text.Append(player.PlayerId).Append(name).Append(':').Append(card.Card.Id).Append('#').Append(card.Id).Append('$').Append(card is Unknown ? -1 : card.Cost).Append(' ');
                        }
                        return text.ToString();
                    }
                    string x = Dump(a), y = Dump(b);
                    return x == y ? "same" : string.Join(" ", x.Split(' ').Except(y.Split(' '))) + " => " + string.Join(" ", y.Split(' ').Except(x.Split(' ')));
                }

                void Audit(Game game, int actor, int step)
                {
                    string baseline = Search(game, actor, seed);
                    if (baseline == null) return;
                    string other = Search(Altered(game, actor), actor, seed), control = Search(game, actor, seed + 1);
                    Interlocked.Increment(ref searches);
                    if (control != baseline) Interlocked.Increment(ref controlDiffers);
                    if (other != baseline)
                    {
                        Interlocked.Increment(ref mismatches);
                        lock (gate) if (failures.Count < 30) failures.Add(new { seed, seat, step, turn = game.Turn, diff = FirstDifference(baseline, other ?? "null"),
                            // Which change alone alters the search: nothing (repeat), RNG, own deck order, opposing hidden cards.
                            alone = new[] { 0, 1, 2, 4 }.Select(part => Search(Altered(game, actor, part), actor, seed) != baseline).ToArray(),
                            root = Tried(() => Inputs(game, Altered(game, actor, 4), actor)), world = Tried(() => Worlds(game, Altered(game, actor, 4), actor)),
                            actor, owndeck = Tried(() => OwnDecks(game, Altered(game, actor, 4), actor)), foreign = Foreign(game, actor), tags = Enumerable.Range(0, 12).Select(_ => Tried(() => TagDiff(game, Altered(game, actor, 4), actor))).Where(d => d != "").Distinct().Take(6).ToArray(), inputs = SearchInputs(game, actor), single = Cause(game, actor), primary = primary.Label, opponent = opponent.Label });
                    }
                    var world = FairBotState.CreateTemplate(game, actor, DeckStyle.Control, new FairOptions { TrackOwnDeck = true,
                        Observations = trace.Ledger(actor), RemoveOpponentSecrets = true, MaterializeOwnDeckTriggers = true,
                        ShowOwnCarriedCards = true, ShowPublicCaptures = true }).Instantiate(Salt(seed, actor, game.Turn));
                    // A copy of the search's world must still know the opposing hand cards that are public in the live game.
                    var shown = OpposingHand(game, actor).Where(t => t.Attrs[13] == 1).Select(t => (t.Slot, t.CompIds[0])).ToArray();
                    if (shown.Length > 0)
                    {
                        var kept = OpposingHand(world.FingerprintGame.CloneForSimulation(1, history: false, suppressPowerHistory: true, lazyDormant: true), actor)
                            .Where(t => t.Attrs[13] == 1).Select(t => (t.Slot, t.CompIds[0])).ToHashSet();
                        Interlocked.Add(ref shownCards, shown.Length);
                        foreach (var card in shown.Where(c => !kept.Contains(c)))
                            lock (gate) forgotten[card.Item2] = forgotten.GetValueOrDefault(card.Item2) + 1;
                    }
                    var real = Ids(Seat(game, actor));
                    var sampled = Ids(Seat(world.FingerprintGame, actor));
                    if (real.Length != sampled.Length || real.Length == 0) return;
                    var realCount = real.GroupBy(id => id).ToDictionary(g => g.Key, g => g.Count());
                    double chance = sampled.Sum(id => realCount.GetValueOrDefault(id) / (double)real.Length);
                    lock (gate)
                    {
                        slots += real.Length; expected += chance; hits += real.Zip(sampled).Count(pair => pair.First == pair.Second);
                        // Either end may be the draw end; count both.
                        foreach (int i in new[] { 0, real.Length - 1 })
                        {
                            tops++; topExpected += chance / real.Length;
                            if (real[i] == sampled[i]) topHits++;
                        }
                    }
                }

                static string[] Ids(Controller player) => Enumerable.Range(0, player.DeckZone.Count).Select(i => player.DeckZone.ReadSlot(i).Card.Id).ToArray();

                void Probe(Game game, PlayerTask[] tasks, int actor, int step)
                {
                    Interlocked.Increment(ref probes);
                    int found = V7Lethal(game, actor, tasks, 0, deterministicSearch: true);
                    if (found < 0) return;
                    Interlocked.Increment(ref lethals);
                    var move = BotAction.From(tasks[found]);
                    int held = 0;
                    const int trials = 16;
                    for (int k = 0; k < trials; k++)
                    {
                        var copy = Altered(game, actor);
                        var same = Simulation.Legal(copy).Where(t => move.Equals(BotAction.From(t))).Take(1).ToArray();
                        if (same.Length == 1 && V7Lethal(copy, actor, same, 0, deterministicSearch: true) == 0) held++;
                    }
                    if (held == trials) return;
                    Interlocked.Increment(ref uncertain);
                    var own = Seat(game, actor);
                    lock (gate)
                        if (lucky.Count < 25) lucky.Add(new { seed, seat, step, turn = game.Turn, held = $"{held}/{trials}", attacker = tasks[found].Source?.Card.Id ?? own.Hero.Card.Id,
                            weapon = own.Hero.Weapon?.Card.Id, board = own.BoardZone.Select(m => m.Card.Id), enemy = own.Opponent.BoardZone.Select(m => m.Card.Id) });
                }
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                lock (gate) if (failures.Count < 10) failures.Add(new { seed, seat, error = error.ToString()[..Math.Min(4000, error.ToString().Length)] });
            }
        });
        var report = new
        {
            games, searches, search_mismatches = mismatches, control_differs = controlDiffers,
            deck_slots = slots, slot_match = hits / (double)Math.Max(1, slots), slot_chance = expected / Math.Max(1, slots),
            end_cards = tops, end_match = topHits / (double)Math.Max(1, tops), end_chance = topExpected / Math.Max(1, tops),
            probes, lethals, lethals_needing_hidden_information = uncertain, seconds = timer.Elapsed.TotalSeconds, public_hand_cards_not_marked = unmarked,
            public_hand_cards = shownCards, public_hand_cards_forgotten_in_search = forgotten,
            shared_entity_checks = SharedEntityChecks, shared_entity_failures = SharedEntityFailures.Count, shared_entity_examples = SharedEntityFailures.Take(12), failures, lucky,
        };
        string json = JsonSerializer.Serialize(report, new JsonSerializerOptions { WriteIndented = true });
        if (options.TryGetValue("out", out var path)) File.WriteAllText(path, json);
        Console.WriteLine(json);
        return mismatches == 0 && forgotten.Count == 0 && SharedEntityFailures.IsEmpty && failures.Count == 0 && searches > 0 && controlDiffers > 0 ? 0 : 1;
    }
}
