using System.Diagnostics;
using System.Globalization;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Text.Json.Serialization.Metadata;
using SabberStoneCore.Actions;
using SabberStoneCore.Enchants;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    private const int AutoDenseDim = 128, AutoTokAttrDim = 56, AutoMaxComp = 6, AutoMaxEffects = 24;
    // Checkpoints before the V2 numeric encoding read only the first 44 attributes.
    private const int AutoTokAttrLegacyDim = 44, AutoTokAttrLayout3Dim = 48;
    private static int AutoAttrWidth => AutoFeatureLayout >= 4 ? AutoTokAttrDim : AutoTokAttrLayout3Dim;

    // V2 numeric encoding. Stats stay linear (value / 10) up to AutoStatCap; extremes get flags instead of a log scale.
    // Attributes 44-47 of hero, minion, hand and choice tokens:
    //   44 infinite attack, 45 a finite attack, health or armor above the cap,
    //   46 (attack - opposing hero health - armor) clamped to +-100 / 10, 47 attack >= opposing health + armor.
    // 46-47 are only set for heroes and minions in play. The engine has no infinite-health state, so none is flagged.
    // All comparisons use the uncapped values in 64-bit arithmetic.
    private const int AutoStatCap = 100;
    // What a silenced minion in play is to the model: the card's text is off, but the network kept valuing it whatever attribute 18
    // said. This card has no text at all and is in no list. Stats, race, keywords and attachments gained after the Silence stay its own.
    private const string AutoSilencedBody = "CS2_200";
    private static bool AutoInfinite(long value) => value >= int.MaxValue / 2;
    private static float AutoStat(long value) => Math.Clamp(value, 0, AutoStatCap) / 10f;
    private static bool AutoOverCap(long value) => value > AutoStatCap && !AutoInfinite(value);

    private static void FillAutoNumericFlags(Span<float> attrs, long attack, long health, long armor, long? opposingEhp,
        bool infiniteAttack = false)
    {
        attrs[44] = infiniteAttack || AutoInfinite(attack) ? 1 : 0;
        attrs[45] = AutoOverCap(attack) || AutoOverCap(health) || AutoOverCap(armor) ? 1 : 0;
        if (!AutoLayout1) return;
        attrs[46] = opposingEhp is long ehp ? Math.Clamp(attack - ehp, -AutoStatCap, AutoStatCap) / 10f : 0;
        attrs[47] = opposingEhp is long target && attack > 0 && attack >= target ? 1 : 0;
    }

    // Feature layout of the encoded state. 1: the original Dense128 and token attributes, unchanged, for checkpoints
    // trained on them (legacy checkpoints). 2: hand-made scores, threshold
    // features and copies of per-player facts the hero token already carries are zeroed in place (positions unchanged),
    // and slots 29-32 hold FillAutoBoardDamage. 3: layout 2, but a location is one token (its board token, which the
    // actions point at and which carries durability, exhaustion and parts) instead of also a copy among the effect
    // tokens. 4: layout 3 plus additional board features: attributes 48-55 hold the keywords a card has now
    // (printed or granted, FillAutoKeywords) and the fatigue counter, and rituals, objectives and Sigils in play get an
    // effect token. Attributes 0-47 stay as in layout 3, so a layout 3 model with eight zero input columns more
    // (exp/to_layout4.py) plays the same until it learns them. 5: layout 4 plus what a Herald brings (exp/to_layout5.py, same
    // width): a card that will Herald carries its Soldier as a component (CompHeldMinion: text and printed stats) and, in the
    // attributes 41-42 that hold them on the Soldier's own board token (empty for hand cards until now), the number in the
    // Soldier's text and the multiple of its printed stats at the owner's present Herald count; and the target of playing a minion without a target is what a Soldier of Cho'gall will
    // destroy because of the slot (AutoMeal), with HasTarget still false. 6: layout 5 plus the number of two hero powers, own
    // and enemy (exp/to_layout6.py, same width), in the third value of the effect token that was always 0 for them: minions
    // played toward the doubled Battlecry (JAIL_800hp2), damage of an upgraded power (JAIL_EVENT_101hp). Others have none or
    // a level that is in the input already (Imbue). 7: layout 6 plus, while Zee's hero power (JAIL_800hp2) doubles the
    // Battlecry of the next minion, the power's id as a CompEnchantment component on the own Battlecry minions in hand;
    // and attribute 2 of a hand card, "affordable", is 0 while the card is locked (prepared this turn, Low Security Wing, Arrival of
    // the Titans, ...) and looks at the Corpses, Health or Armor of a card that is not paid with Mana (exp/to_layout7.py, same width).
    // 8: layout 7 plus the slot head (exp/to_layout8.py): the slots of one card are one group of actions (AutoAction.RuleSlot) that differ
    // in nothing but the slot, so no meal is named for them; and a body on a board with a location says where it really
    // stands (token slot + 8 * (place + 1); the tokens list minions first and locations after them).
    // 9: layout 8 plus what hangs on a card or points at it (exp/to_layout9.py): a CompBound component with the id of the card that did
    // it (AutoStoneBindings.cs), e.g. Treasure Fiend on both cards it drew. A layer of its own reads these, which starts at 0.
    // The process binds one layout (from the model, or the replay record)
    // before it encodes anything; binding a second layout throws. A duel against a model of another layout (r12a)
    // encodes that model's inputs under UseAutoFeatureLayout: the client does not bind the process
    // (BindProcessLayout = false), its seat policy passes its layout to every encoder, and the client rejects any
    // state stamped with another layout (AutoState.Layout).
    private static int autoFeatureLayout;
    [ThreadStatic] private static int autoLayoutOverride;
    internal static int AutoFeatureLayout => autoLayoutOverride != 0 ? autoLayoutOverride
        : autoFeatureLayout == 0 ? 1 : autoFeatureLayout;

    internal readonly struct AutoLayoutScope : IDisposable
    {
        private readonly int previous;
        public AutoLayoutScope(int layout)
        {
            if (layout is not (>= 0 and <= 9)) throw new InvalidDataException($"Unknown AutoStone feature layout {layout}.");
            previous = autoLayoutOverride;
            if (layout != 0) autoLayoutOverride = layout;
        }
        public void Dispose() => autoLayoutOverride = previous;
    }

    /// <summary>Encode with this layout on this thread until disposed; 0 keeps the process layout.</summary>
    internal static AutoLayoutScope UseAutoFeatureLayout(int layout) => new(layout);
    internal const int AutoLatestFeatureLayout = 7;

    internal static void BindAutoFeatureLayout(int layout)
    {
        if (layout is not (>= 1 and <= 9)) throw new InvalidDataException($"Unknown AutoStone feature layout {layout}.");
        int previous = Interlocked.CompareExchange(ref autoFeatureLayout, layout, 0);
        if (previous != 0 && previous != layout)
            throw new InvalidDataException($"AutoStone feature layout {layout} requested, but this process already encodes layout {previous}.");
    }

    // Dense slots zeroed in layout 2: 0 constant; 2-5 hero life and the 12-life thresholds; 16-17 hand counts,
    // 19-22 mana crystals and deck counts, 34-37 armor and health, 38-41 quests and unknown hand count, 66-69 deck and
    // fatigue, 74-83 corpses, mana, hero attack, frozen, immune and secrets, 101-104 spell power, hero attack and hero
    // power readiness, 108-119 and 122-125 progress (all on the hero token or its effect tokens); 23-24 weapon
    // attack x durability; 84-88 opponent hand age (the opponent hand tokens carry it); 106 (implied by 100);
    // 126-127 class as a number (42-63 is the one-hot).
    internal static readonly int[] AutoLayout2ZeroDense =
    [
        0, 2, 3, 4, 5, 16, 17, 19, 20, 21, 22, 23, 24, 34, 35, 36, 37, 38, 39, 40, 41,
        66, 67, 68, 69, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88,
        101, 102, 103, 104, 106, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119,
        122, 123, 124, 125, 126, 127,
    ];

    // Layout 3 deck-build flags in dense slots 2-5 (zero in layout 2): own deck conditions that the remaining-deck tokens
    // cannot show, with the engine's own tests. 2: the deck started with 10 different Costs (Elise the Navigator TLC_100);
    // 3: C'Thun started in the deck (Spawn of C'Thun BE_014, Arcane Seal BE_EVENT_106); 4: the deck started with exactly
    // 100 Cost of minions (Vyranoth CATA_213); 5: the deck has no Neutral cards now (Vigilant Sentry JAIL_035).
    private static void FillAutoDeckBuildFlags(Controller controller, Span<float> dense)
    {
        dense[2] = CompositeLocationRules.Eligible(controller) ? 1f : 0f;
        dense[3] = CthunRules.StartedInDeck(controller) ? 1f : 0f;
        dense[4] = CostRules.StartingMinionCost(controller) == 100 ? 1f : 0f;
        dense[5] = controller.DeckZone.Any(p => p.Card.Class == CardClass.NEUTRAL && p.Card[GameTag.MULTIPLE_CLASSES] == 0
            && p.Card.MultiClassGroup == 0) ? 0f : 1f;
    }

    private static void ApplyAutoDenseLayout(Span<float> dense)
    {
        if (AutoFeatureLayout == 1) return;
        foreach (int i in AutoLayout2ZeroDense) dense[i] = 0;
    }

    // Layout 2 token attributes removed in place (zero): per-unit lethal margin and enough-damage flag (46-47, all
    // tokens), the hand keyword score and stats total (hand 6, 8), the board stealth-or-elusive copy, death and effect
    // scores and can-attack copy (board 11, 12, 13, 16), the hero class number and effective-health sum (hero 27, 28).
    private static bool AutoLayout1 => AutoFeatureLayout == 1;

    // V2's board-attack facts in Dense64 slots 29-32 (layout 2 only). FillDense64 keeps the original (any unfrozen minion plus the
    // weapon) because the legacy networks behind trunc_opp v5fast/v63fast were trained on it. No lethal arithmetic:
    // taunts, shields and hero health are left to the model, which sees them on the tokens.
    // A character counts attack x attacks left (Windfury 2, Mega-Windfury 4). Summoning sickness, freeze,
    // CantAttack, dormancy and an Old God with unused abilities (OldGodRules.BlocksAttack) give no attacks; a Rush-only
    // minion attacks minions only, a CantAttackHeroes one too. The side to move counts what is left of this turn; the
    // other side its next turn, when exhaustion and Rush have worn off but freeze and the Old God gate have not.
    //   29: own minion-only attack this turn / 5   30: own attacks left this turn / 5
    //   31: own face attack this turn / 5          32: enemy face attack next turn / 5 (both capped at AutoStatCap)
    internal static void FillAutoBoardDamage(Game game, FairPlayer own, FairPlayer enemy, bool ownActive, Span<float> dense)
    {
        var mine = AutoBoardAttack(game, own, ownActive);
        var theirs = AutoBoardAttack(game, enemy, !ownActive);
        dense[29] = Math.Min(mine.MinionOnly, AutoStatCap) / 5f;
        dense[30] = Math.Min(mine.Attacks, 20) / 5f;
        dense[31] = Math.Min(mine.Face, AutoStatCap) / 5f;
        dense[32] = Math.Min(theirs.Face, AutoStatCap) / 5f;
    }

    internal static (long Face, long MinionOnly, int Attacks) AutoBoardAttack(Game game, FairPlayer player, bool thisTurn)
    {
        long face = 0, minionOnly = 0;
        int attacks = 0;
        foreach (var minion in player.Board)
        {
            if (minion.Dormant != 0 || minion.Frozen || minion.CantAttack || minion.Untouchable || minion.Attack <= 0) continue;
            if (game.IdEntityDic.TryGetValue(minion.EntityId, out var entity) && entity is Minion body
                && OldGodRules.BlocksAttack(body)) continue;
            int hits = !thisTurn ? minion.AttackLimit : minion.Exhausted ? 0 : Math.Max(0, minion.AttackLimit - minion.AttacksThisTurn);
            attacks += hits;
            if ((thisTurn && minion.RushOnly) || minion.CantAttackHeroes) minionOnly += minion.Attack * hits;
            else face += minion.Attack * hits;
        }
        var hero = player.Hero;
        if (!hero.Frozen && !hero.CantAttack)
        {
            long attack;
            int hits;
            if (thisTurn)
            {
                attack = Math.Max(0, hero.Attack);
                hits = hero.Exhausted || attack == 0 ? 0 : Math.Max(0, hero.AttackLimit - hero.AttacksThisTurn);
            }
            else
            {
                attack = player.Weapon?.Attack ?? 0;
                var tags = player.Weapon?.Tags;
                hits = attack <= 0 ? 0 : tags == null ? 1 : tags.GetValueOrDefault(GameTag.MEGA_WINDFURY) > 0 ? 4
                    : tags.GetValueOrDefault(GameTag.WINDFURY) > 0 ? 2 : 1;
            }
            attacks += hits;
            if (hero.CantAttackHeroes) minionOnly += attack * hits;
            else face += attack * hits;
        }
        return (face, minionOnly, attacks);
    }

    private static bool AutoNumericFlagsMatch(AutoToken token, ReadOnlySpan<float> attrs) =>
        token.Attrs.AsSpan(44).SequenceEqual(attrs[44..]); // layout 4: also the keywords, which an aura can change
        private const int AutoStartOfGameEventType = 12, AutoCardBurnedEventType = 13;
    private const byte CompModular = 1, CompAssembleHalf = 2, CompOldGodAbility = 3, CompEnchantment = 4,
        CompStoredSpell = 5, CompHeldMinion = 6, CompCreator = 7, CompBound = 8;
    private const GameTag AutoScriptData3 = (GameTag)2889;

    internal sealed record AutoToken(string CardId, int Zone, int Slot, float[] Attrs,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string[] CompIds = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int[] CompRoles = null);
    [ThreadStatic] private static AutoToken[] tokenScratch;
    internal sealed record AutoState(int Turn, float[] Dense128, CountAtom[] OwnDeck, CountAtom[] OppPlayed,
        AutoToken[] Tokens)
    {
        /// <summary>Feature layout in effect when the state was built; checked by the client that sends it.</summary>
        [JsonIgnore] public int Layout { get; init; } = AutoFeatureLayout;
    }
    internal readonly record struct AutoAction(int ActionType, int SourceTokenIdx, int TargetTokenIdx, string SourceCardId,
        string TargetCardId, int Position, int ChooseOne, bool HasTarget, bool TargetIsOwnHero,
        bool TargetIsEnemyHero, bool IsMinionPlayWithBoard,
        // Layout 8, for a card offered in several slots: 1 + the slot of the hand rule, which is the first of the group. 0: no group.
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingDefault)] int RuleSlot = 0);
    internal sealed record AutoEvent(int Turn, int TurnStep, int EventType, bool IsOwn, string SourceCardId,
        string TargetCardId, int TargetSide, float[] Delta6,
        // Labels only (training reads them, no model input does): see AutoStats.Effects.
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] float[] Effects = null);

    private const int AutoPlay = 0, AutoHeroAttack = 2, AutoHeroPower = 3, AutoChoose = 4,
        AutoEnd = 5, AutoTrade = 7, AutoPrepare = 9;

    private static PlayerTask[] AutoFilterActions(List<PlayerTask> legal, FairFacts facts, bool hasPendingChoice,
        int placementRule = 0)
    {
        if (hasPendingChoice) return legal.ToArray();
        Dictionary<PlayerTask, List<PlayerTask>> meals = null;
        if (placementRule != 0) legal = AutoFixedPlacements(legal, placementRule, out meals);
        var result = TurnBeam.FilterLegalTasks(facts, legal);
        if (ObserveEndpointKey != null && !result.AsSpan().SequenceEqual(V7FilterActions(legal, facts, false)))
            throw new InvalidOperationException("Direct action filtering changed the legal task sequence.");
        if (meals == null) return result;
        // The filter thins out slots, so it only sees the first slot of a card; the others follow the slots it kept.
        var all = new List<PlayerTask>(result.Length + 8);
        foreach (var task in result)
        {
            all.Add(task);
            if (meals.TryGetValue(task, out var others)) all.AddRange(others);
        }
        return all.ToArray();
    }

    // V2 mulligan keep set (quest_keep=v2): only these Quests are always kept. The Warrior (TLC_602) and Druid
    // (TLC_EVENT_400) Quests are evaluated like any other card. quest_keep=all keeps every Quest (the original rule).
    private static bool AutoV2QuestKeep(string cardId) => cardId is "TLC_460" or "TLC_817";

    // Learnable mulligan (mull_mode=policy): one keep / replace decision per offered card, in entity order. The action
    // points at the card (ChooseOne 0 = keep, 1 = replace). Hand tokens of cards already decided carry attribute 36
    // (kept) or 37 (replaced); hand tokens never use 36..43 otherwise, so other states are unchanged.
    private const int AutoMulliganAction = 11, AutoMullKeptAttr = 36, AutoMullReplacedAttr = 37;

    private static string ReadMullMode(Dictionary<string, string> options, string key, string fallback)
    {
        string mode = options.GetValueOrDefault(key, fallback).ToLowerInvariant();
        if (mode is not ("value" or "policy" or "random"))
            throw new ArgumentException($"Expected {key}=value, policy or random.");
        return mode;
    }

    private static string ReadQuestKeep(Dictionary<string, string> options, string key, string fallback)
    {
        string mode = options.GetValueOrDefault(key, fallback).ToLowerInvariant();
        if (mode is not ("all" or "v2")) throw new ArgumentException($"Expected {key}=all or v2.");
        return mode;
    }

    private static int ReadPlacementRule(Dictionary<string, string> options, string key, int fallback)
    {
        int rule = V7Int(options, key, fallback);
        if (rule is not (0 or 1 or 2 or 3 or 4 or 5 or 6 or 9))
            throw new ArgumentException($"Expected {key}=0 (legacy pruning), 1 (fixed placement), 2 (fixed, Shaman Heralds left of their partner) " +
                "3 (2, and a choice of what the Soldiers of Cho'gall destroy) 4 (3, and a slot of its own for the enemy side), 5 (4, and every slot where slots matter), 6 (5, elsewhere a random slot) or 9 (random slot, for tests).");
        return rule;
    }

    // V2 fixed placement (placement_rule=1): every minion or location played from hand gets one board slot, replacing
    // the legacy placement pruning (rightmost, or both ends plus a scored interior slot for Taunts).
    //   location -> leftmost; plain minion -> right of the locations at the left end; Taunt -> rightmost;
    //   Deathrattle or 0 Attack (not Taunt) -> left of the first Taunt counted from the left (rightmost without one);
    //   position-dependent minion (text mentions adjacent/neighbor, or a Battlecry Herald whose Soldier is the Shaman
    //   Soldier of Al'Akir, which gives adjacent minions Attack and arrives immediately right of the played minion)
    //   -> two or more Taunts: immediately right of the first Taunt counted from the left; one Taunt: immediately
    //      left of it; no Taunt: immediately right of the first minion ranked by Windfury, then Deathrattle, then
    //      lowest Attack (the leftmost of equals; right of the left-end locations without a minion).
    // placement_rule=2 differs in one case: without a Taunt a Shaman Herald goes immediately LEFT of its partner. The Soldier
    // arrives right of the played minion, so under rule 1 it never touches the partner it was placed for.
    // placement_rule=3: 2, and slots that change what a Soldier of Cho'gall (Warlock; at the end of our turn destroys the minion to
    // its right and grows) destroys are separate actions (AutoChoGallSlots). The model picks, nothing ranks the meals by hand.
    // placement_rule=4: 3, and a card for either side (EitherSideRules) gets one slot per side, each from the board it goes to. Up to
    // rule 3 the slot on our board counted for both, which removed the enemy side whenever our board reached further than theirs.
    // placement_rule=5, for the slot head (layout 8): 4, but while a card that makes our places matter is in play or
    // in our hand or deck (AutoSlotsMatter), every slot of our board is offered, the one of the hand rule first.
    // placement_rule=6, for training: 5, and as long as slots do not matter a random one, so that no habit is learned.
    // placement_rule=9, for tests: one random slot per card and side, the same whenever the same position is asked again.
    // When the wanted slot is not offered, the nearest offered slot is kept.
    internal static List<PlayerTask> AutoFixedPlacements(List<PlayerTask> legal, int rule = 1) => AutoFixedPlacements(legal, rule, out _);

    // meals: for a kept task the tasks of the same card, target and choice in the other slots of rule 3.
    private static List<PlayerTask> AutoFixedPlacements(List<PlayerTask> legal, int rule, out Dictionary<PlayerTask, List<PlayerTask>> meals)
    {
        meals = null;
        // One entry per card in hand, and under rule 4 another one for its enemy side.
        bool EnemySide(PlayCardTask task) => rule >= 4 && task.ChooseOne == 2 && EitherSideRules.Supports(task.Source.Card);
        int Key(PlayCardTask task) => EnemySide(task) ? ~task.Source.Id : task.Source.Id;
        Dictionary<int, int> wanted = null;
        Dictionary<int, List<int>> extra = null;
        bool? open = null;
        foreach (var task in legal)
            if (task is PlayCardTask { Source: Minion or BoardObject } play && play.ZonePosition >= 0)
            {
                var source = play.Source;
                int key = Key(play);
                wanted ??= [];
                if (wanted.ContainsKey(key)) continue;
                var side = key < 0 ? play.Controller.Opponent : play.Controller;
                bool matters = rule is 5 or 6 && (open ??= AutoSlotsMatter(play.Controller));
                if (rule == 9 || rule == 6 && !matters)
                {
                    var slots = legal.OfType<PlayCardTask>().Where(o => o.Source.Id == source.Id && Key(o) == key && o.ZonePosition >= 0)
                        .Select(o => o.ZonePosition).Distinct().Order().ToArray();
                    wanted[key] = slots[(int)(AutoSlotHash(side, source) % (ulong)slots.Length)];
                    continue;
                }
                int slot = source is Minion minion ? AutoPlacementSlot(side, minion, rule) : 0, best = -1;
                if (rule >= 3)
                {
                    // On the enemy side only away from their Soldiers: what those destroy is not ours to choose.
                    bool targeted = key < 0 || legal.Exists(t => t is PlayCardTask o && o.Source.Id == source.Id && o.ActionTarget != null);
                    (slot, var others) = AutoChoGallSlots(side, source, slot, targeted);
                    if (others != null && !matters) (extra ??= [])[key] = others;
                }
                // The offered slot nearest the wanted one (ties go left): some boards do not offer every slot.
                foreach (var other in legal)
                    if (other is PlayCardTask o && o.Source.Id == source.Id && Key(o) == key && o.ZonePosition >= 0
                        && (best < 0 || Math.Abs(o.ZonePosition - slot) < Math.Abs(best - slot)
                            || Math.Abs(o.ZonePosition - slot) == Math.Abs(best - slot) && o.ZonePosition < best))
                        best = o.ZonePosition;
                wanted[key] = best;
                if (matters && key >= 0)
                    (extra ??= [])[key] = legal.OfType<PlayCardTask>().Where(o => o.Source.Id == source.Id && Key(o) == key
                        && o.ZonePosition >= 0 && o.ZonePosition != best).Select(o => o.ZonePosition).Distinct().ToList();
            }
        if (wanted == null) return legal;
        var kept = new List<PlayerTask>(legal.Count);
        foreach (var task in legal)
            if (task is not PlayCardTask { Source: Minion or BoardObject } play || play.ZonePosition < 0
                || wanted[Key(play)] < 0 || play.ZonePosition == wanted[Key(play)])
                kept.Add(task);
        if (extra != null)
            foreach (var first in kept)
                if (first is PlayCardTask main && extra.TryGetValue(Key(main), out var slots))
                {
                    var others = legal.FindAll(t => t is PlayCardTask o && o.Source.Id == main.Source.Id && o.ZonePosition != main.ZonePosition
                        && slots.Contains(o.ZonePosition) && o.ActionTarget == main.ActionTarget && o.ChooseOne == main.ChooseOne);
                    if (others.Count > 0) (meals ??= new(ReferenceEqualityComparer.Instance))[first] = others;
                }
        return kept.Count == legal.Count ? legal : kept;
    }

    private static readonly System.Text.RegularExpressions.Regex AutoNeighborText = new(
        @"adjacent|neighbor|next to|to (its|the|this minion's) (left|right)|(left|right) of (it|this)|(left|right)-?most minion",
        System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.Compiled);
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Card, object> autoNeighborCards = [];

    internal static bool AutoNeighborCard(Card card) => card != null && (bool)autoNeighborCards.GetValue(card,
        static c => c.Text != null && AutoNeighborText.IsMatch(c.Text.Replace('\n', ' ')));

    // Neighbour texts about something else than the owner's own board: the enemy minions a card hits (Bitter End, Lake Thresher) or
    // the cards beside it in a hand.
    private static readonly System.Text.RegularExpressions.Regex AutoOtherNeighborText = new(
        @"opponent's left|its neighbors|minions next to|damage to a minion\. This continues|cards? next to it|cards adjacent|in (your )?hand",
        System.Text.RegularExpressions.RegexOptions.IgnoreCase | System.Text.RegularExpressions.RegexOptions.Compiled);
    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Card, object> autoOwnNeighborCards = [];

    internal static bool AutoOwnNeighborCard(Card card) => card != null && (bool)autoOwnNeighborCards.GetValue(card,
        static c => AutoNeighborCard(c) && !AutoOtherNeighborText.IsMatch(System.Text.RegularExpressions.Regex.Replace(c.Text, @"<[^>]*>|\[x\]", "").Replace('\n', ' ').Replace('_', ' ')));

    // Command autostone-slot-cards: every card of the engine with a neighbour text, and whether it opens the slots.
    internal static int AutoStoneSlotCards()
    {
        foreach (var card in Cards.All.Where(AutoNeighborCard).OrderBy(c => c.Id, StringComparer.Ordinal))
            Console.WriteLine($"{(AutoOwnNeighborCard(card) ? "open" : "no")}\t{card.Id}\t{card.Type}\t{card.Collectible}\t{card.Class}\t{card.Text.Replace('\n', ' ')}");
        return 0;
    }

    // Whether the place of a minion can matter to this player: a card that cares about its neighbours on our board is there or in our
    // hand or deck, or will Herald a Soldier that does (Shaman, Warlock), or an enemy minion hits the neighbours of its target.
    // Cards that hit enemy neighbours and enemy cards that care about their own board do not count.
    internal static bool AutoSlotsMatter(Controller controller)
    {
        static bool Cares(IPlayable ent) => ent is not (null or Unknown)
            && (AutoOwnNeighborCard(ent.Card) || AutoComingSoldier(ent) is { } soldier && AutoOwnNeighborCard(Cards.FromId(soldier)));
        // A Battlecry is over once the minion is in play; a Deathrattle beside it (Vaultkeeper) is not.
        static bool Spent(IPlayable ent) => ent.Card[GameTag.BATTLECRY] != 0 && ent.Card[GameTag.DEATHRATTLE] == 0;
        for (int i = 0; i < controller.BoardZone.SlotCount; i++)
            if (controller.BoardZone.GetSlot(i) is var ent && Cares(ent) && !Spent(ent)) return true;
        for (int i = 0; i < controller.Opponent.BoardZone.SlotCount; i++)
            if (controller.Opponent.BoardZone.GetSlot(i)?.Card.Id == "CORE_SCH_605") return true;  // its attacks hit the minions beside the target
        foreach (var card in controller.HandZone) if (Cares(card)) return true;
        foreach (var card in controller.DeckZone) if (Cares(card)) return true;
        return false;
    }

    // Mixes the card, the board and both hands and decks, so that it differs between games and positions but uses no random numbers.
    private static ulong AutoSlotHash(Controller side, IPlayable source)
    {
        ulong hash = 14695981039346656037;
        void Mix(int value) { hash = (hash ^ (uint)value) * 1099511628211; hash ^= hash >> 29; }
        Mix(source.Id); Mix(side.PlayerId); Mix(source.Game.Turn);
        for (int i = 0; i < side.BoardZone.SlotCount; i++) Mix(side.BoardZone.GetSlot(i).Id);
        foreach (var card in source.Controller.HandZone) Mix(card.Id);
        foreach (var card in side.Opponent.HandZone) Mix(card.Id);
        return hash ^ hash >> 31;
    }

    internal static int AutoPlacementSlot(Controller controller, Minion minion, int rule = 1)
    {
        var board = controller.BoardZone;
        int end = board.SlotCount, locations = 0;
        while (locations < end && board.GetSlot(locations) is BoardObject) locations++;
        if (AutoPositionalMinion(controller, minion))
        {
            int firstTaunt = -1, taunts = 0;
            for (int i = 0; i < end; i++)
                if (board.GetSlot(i) is Minion { HasTaunt: true })
                {
                    if (taunts++ == 0) firstTaunt = i;
                }
            if (taunts >= 2) return firstTaunt + 1;
            if (taunts == 1) return firstTaunt;
            // No Taunt: right of the first minion ranked by Windfury, then Deathrattle, then lowest Attack (leftmost on ties).
            int best = -1;
            for (int i = 0; i < end; i++)
                if (board.GetSlot(i) is Minion m && (best < 0 || AutoPartnerRank(m, (Minion)board.GetSlot(best)) < 0)) best = i;
            return best < 0 ? locations : rule >= 2 && AutoShamanHerald(controller, minion.Card) ? best : best + 1;
        }
        if (minion.HasTaunt) return end;
        // Deathrattle or 0 Attack: right of the non-Taunt minions, i.e. left of the first Taunt (the right end without one).
        if (minion.HasDeathrattle || minion.AttackDamage == 0)
        {
            for (int i = 0; i < end; i++)
                if (board.GetSlot(i) is Minion { HasTaunt: true }) return i;
            return end;
        }
        return locations;
    }

    // Negative when a ranks before b: Windfury first, then Deathrattle, then lower Attack.
    private static int AutoPartnerRank(Minion a, Minion b)
    {
        if (a.HasWindfury != b.HasWindfury) return a.HasWindfury ? -1 : 1;
        if (a.HasDeathrattle != b.HasDeathrattle) return a.HasDeathrattle ? -1 : 1;
        return a.AttackDamage.CompareTo(b.AttackDamage);
    }

    internal static bool AutoPositionalMinion(Controller controller, Minion minion)
    {
        var card = minion.Card;
        string text = card.Text ?? "";
        if (text.Contains("adjacent", StringComparison.OrdinalIgnoreCase)
            || text.Contains("neighbor", StringComparison.OrdinalIgnoreCase)) return true;
        return AutoShamanHerald(controller, card);
    }

    private static bool AutoShamanHerald(Controller controller, Card card) =>
        card[HeraldRules.Keyword] != 0 && card[GameTag.BATTLECRY] != 0
        && HeraldRules.Soldier(HeraldRules.Class(controller, card)) == "CATA_565t";

    private const string AutoChoGallSoldier = "CATA_725t";

    // The Soldier this card brings when it Heralds, or null. Soldiers, appendages and Deathwing mention Herald without doing it.
    private static string AutoHeraldSoldier(Controller controller, Card card) =>
        card == null || card[HeraldRules.Keyword] == 0 || HeraldRules.IsTiered(card) || card.Type == CardType.HERO ? null
        : HeraldRules.Soldier(HeraldRules.Class(controller, card));

    // Whether this card still has a Herald ahead: anywhere but in play, a location, or a Deathrattle Herald on the board.
    private static string AutoComingSoldier(IPlayable ent) =>
        ent?.Card == null || ent.Card[HeraldRules.Keyword] == 0 || ent.Zone?.Type == Zone.PLAY && ent is not BoardObject
            && !(ent is Minion { HasDeathrattle: true } && ent.Card[GameTag.BATTLECRY] == 0) ? null
        : AutoHeraldSoldier(ent.Controller, ent.Card);

    // CATA_726 on our board: the Soldiers destroy minions in the enemy deck instead (HeraldRules.ConsumeNeighbor).
    private static bool AutoSoldiersRedirected(Controller controller)
    {
        foreach (var minion in controller.BoardZone)
            if (minion.Card.Id == "CATA_726" && !minion.IsSilenced && !minion.IsDormant && !minion.ToBeDestroyed) return true;
        return false;
    }

    private static bool AutoHungry(IPlayable slot) =>
        slot is Minion { Card.Id: AutoChoGallSoldier, IsSilenced: false, IsDormant: false, ToBeDestroyed: false };

    // Playing it brings a Soldier of Cho'gall to its right; with six other bodies there is no room for the Soldier.
    private static bool AutoBringsChoGall(Controller controller, Minion minion) =>
        minion.Card[GameTag.BATTLECRY] != 0 && controller.BoardZone.SlotCount + 1 < Game.MAX_MINIONS_ON_BOARD
        && AutoHeraldSoldier(controller, minion.Card) == AutoChoGallSoldier;

    // placement_rule=3. Slot: where the card goes without feeding a Soldier. Others: the slots that feed one.
    //   A minion that brings a Soldier: right end (the Soldier has nothing to its right), or left of each minion it can destroy.
    //   Another minion: the slot of rule 2, or the nearest that is not right of a Soldier or of a Herald location (its next
    //   Soldier would arrive in between); or right of each Soldier, unless the card has a target (the pointer is taken).
    //   A Herald location: right end, so that its Soldiers have what comes later to their right, first a borrowed minion.
    private static (int Slot, List<int> Others) AutoChoGallSlots(Controller controller, IPlayable source, int slot, bool targeted)
    {
        var board = controller.BoardZone;
        int end = board.SlotCount;
        if (source is not Minion minion)
            return (AutoHeraldSoldier(controller, source.Card) == AutoChoGallSoldier ? end : slot, null);
        bool redirected = AutoSoldiersRedirected(controller);
        List<int> others = null;
        if (!redirected && AutoBringsChoGall(controller, minion))
        {
            for (int i = 0; i < end; i++)
                if (board.GetSlot(i) is Minion { Untouchable: false, ToBeDestroyed: false }) (others ??= []).Add(i);
            return (end, others);
        }
        int best = -1;
        for (int i = 0; i <= end; i++)
        {
            var left = i > 0 ? board.GetSlot(i - 1) : null;
            if (!redirected && AutoHungry(left))
            {
                if (!targeted) (others ??= []).Add(i);
            }
            else if (!(left is BoardObject && AutoHeraldSoldier(controller, left.Card) == AutoChoGallSoldier)
                && (best < 0 || Math.Abs(i - slot) < Math.Abs(best - slot)))
                best = i;
        }
        return (best, others);
    }

    // What the slot of a minion without a target decides: the minion its new Soldier of Cho'gall will destroy, or the Soldier
    // that will destroy the played minion; null for neither.
    private static Minion AutoMeal(Controller controller, Minion minion, int position)
    {
        var board = controller.BoardZone;
        if (position < 0 || position > board.SlotCount) return null;
        bool brings = AutoBringsChoGall(controller, minion);
        var other = brings ? position < board.SlotCount ? board.GetSlot(position) : null : position > 0 ? board.GetSlot(position - 1) : null;
        if (other is not Minion meal || (brings ? meal.Untouchable || meal.ToBeDestroyed : !AutoHungry(meal))) return null;
        return AutoSoldiersRedirected(controller) ? null : meal;
    }

    /// <summary>The actions of a simulated position. placementRule is the searching side's own rule
    /// (AutoSearchOptions.PlacementRule), so simulated minions land where that side would really play them.</summary>
    private static PlayerTask[] AutoSearchTasks(FairBotState state, int placementRule)
    {
        using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.AutoSearchTasks);
        if (!state.CanExpand) return [];
        var player = state.FingerprintGame.CurrentPlayer;
        var legal = player.Options();
        if (player.Choice != null || legal.Count <= 1) return legal.ToArray();
        if (legal.Count <= 12 && LegalFamiliesDistinct(legal, player))
        {
            var result = legal.ToArray();
            if (ObserveEndpointKey != null && !result.AsSpan().SequenceEqual(AutoFilterActions(legal, state.Facts, false, placementRule)))
                throw new InvalidOperationException("The distinct-action shortcut changed the legal task sequence.");
            return result;
        }
        return AutoFilterActions(legal, state.Facts, false, placementRule);
    }

    private static bool LegalFamiliesDistinct(List<PlayerTask> legal, Controller player)
    {
        for (int i = 1; i < legal.Count; i++)
        {
            var task = legal[i];
            for (int j = 0; j < i; j++)
            {
                var other = legal[j];
                if (task.PlayerTaskType != other.PlayerTaskType || task.ChooseOne != other.ChooseOne) continue;
                if (BotAction.TaskSource(task) == BotAction.TaskSource(other) &&
                    BotAction.TaskTarget(task) == BotAction.TaskTarget(other)) return false;
                if ((task as PlayCardTask)?.ZonePosition != (other as PlayCardTask)?.ZonePosition) continue;
                if (CanMatch(task.Source, other.Source) && CanMatch(task.ActionTarget, other.ActionTarget)) return false;
            }
        }
        return true;

        bool CanMatch(IPlayable left, IPlayable right)
        {
            if (left == null || right == null || left.Id == right.Id || !Visible(left) || !Visible(right)) return true;
            string leftId = left.Card.Id, rightId = right.Card.Id;
            // The legacy definition prefix uses a colon separator.
            return leftId == rightId || leftId.Contains(':') || rightId.Contains(':');
        }

        bool Visible(IPlayable card) => card is not Unknown &&
            (card.Controller == player || card.Zone?.Type == Zone.PLAY || card is Hero or HeroPower or Weapon);
    }

    private static int AutoActionType(PlayerTaskType type) => type switch
    {
        PlayerTaskType.PLAY_CARD => AutoPlay,
        PlayerTaskType.MINION_ATTACK => 1,
        PlayerTaskType.HERO_ATTACK => AutoHeroAttack,
        PlayerTaskType.HERO_POWER => AutoHeroPower,
        PlayerTaskType.CHOOSE => AutoChoose,
        PlayerTaskType.END_TURN => AutoEnd,
        PlayerTaskType.ACTIVATE_OLD_GOD => 6,
        PlayerTaskType.TRADE_CARD => AutoTrade,
        PlayerTaskType.ACTIVATE_LOCATION => 8,
        PlayerTaskType.PREPARE_CARD => AutoPrepare,
        _ => 10
    };

    [ThreadStatic] private static Dictionary<string, int> countScratch;

    private static CountAtom[] AutoCounts(IEnumerable<string> ids)
    {
        var counts = countScratch ?? new Dictionary<string, int>(StringComparer.Ordinal);
        countScratch = null;
        try
        {
            foreach (string id in ids)
                if (!string.IsNullOrEmpty(id))
                {
                    counts.TryGetValue(id, out int count);
                    counts[id] = count + 1;
                }
            if (counts.Count == 0) return [];
            var result = new CountAtom[counts.Count];
            int index = 0;
            foreach (var entry in counts) result[index++] = new CountAtom(entry.Key, entry.Value);
            Array.Sort(result, static (left, right) => StringComparer.Ordinal.Compare(left.Id, right.Id));
            return result;
        }
        finally
        {
            if (counts.Count <= 128)
            {
                counts.Clear();
                countScratch = counts;
            }
        }
    }

    private static string[] AutoPublicPlays(Game game, Controller controller)
    {
        var (history, hidden) = ReadableAutoHistory(game, controller);
        return CollectOpponentPlays(history, controller, hidden);
    }

    private static bool AutoKnown(FairCard card) => card != null && !card.Unknown && !string.IsNullOrEmpty(card.CardId);
    private static string AutoCardId(IPlayable card) => card is null or Unknown ? "" : card.Card.Id ?? "";

    private static readonly string[] AutoBasicPowers = ["CS2_102", "CS2_049", "CS2_083b", "CS2_101",
        "DS1h_292", "CS2_017", "CS2_056", "CS2_034", "CS1h_001", "HERO_10bp", "HERO_11bp"];
    private static readonly System.Text.RegularExpressions.Regex AutoHeroSkin = new(
        @"^(HERO_(?:0[1-9]|1[01]))(?:[a-z]+\d*)?$",
        System.Text.RegularExpressions.RegexOptions.CultureInvariant |
        System.Text.RegularExpressions.RegexOptions.IgnoreCase);

    private static string AutoLiveCardId(string id)
    {
        id = id?.Trim() ?? "";
        if (id.Length > 128 || id.Any(c => !char.IsAsciiLetterOrDigit(c) && c != '_')) return "";
        if (id.Contains("_COIN", StringComparison.OrdinalIgnoreCase) ||
            id.StartsWith("COIN_", StringComparison.OrdinalIgnoreCase)) return "GAME_005";
        var skin = AutoHeroSkin.Match(id);
        if (!skin.Success) return id;
        var baseHero = skin.Groups[1].Value.ToUpperInvariant();
        if (id.EndsWith("bp", StringComparison.OrdinalIgnoreCase))
            return AutoBasicPowers[int.Parse(baseHero.AsSpan(5)) - 1];
        return TryCard(id)?.Type == CardType.HERO || id.Length == baseHero.Length ? baseHero : id;
    }

    /// <summary>The parts of a silenced minion: halves, held cards and the like are text and gone, what was attached since is not.</summary>
    private static (string[] CompIds, int[] CompRoles) OnlyAttachments((string[] CompIds, int[] CompRoles) parts)
    {
        if (parts.CompIds == null) return parts;
        var kept = Enumerable.Range(0, parts.CompIds.Length).Where(i => parts.CompRoles[i] == CompEnchantment).ToArray();
        return kept.Length == 0 ? default : ([.. kept.Select(i => parts.CompIds[i])], [.. kept.Select(i => parts.CompRoles[i])]);
    }

    private static (string[] CompIds, int[] CompRoles) ExtractComponents(Game game, IPlayable ent,
        FairCard fairCard, bool isOwn, bool includeCreator)
    {
        bool known = ent is not (null or Unknown);
        var printed = known ? PrintedFor(ent.Card) : null;
        string[] ids = null;
        int[] roles = null;
        int count = 0;
        if (known)
        {
            AddPart(CompModular, GameTag.MODULAR_ENTITY_PART_1);
            AddPart(CompModular, GameTag.MODULAR_ENTITY_PART_2);
            AddPart(CompAssembleHalf, AssembleRules.FirstHalf);
            AddPart(CompAssembleHalf, AssembleRules.SecondHalf);
        }
        if (ent is Minion minion && printed.OldGodAbilities.Length != 0 && !minion.IsSilenced)
        {
            var catalog = printed.OldGodAbilities;
            int used = OldGodRules.UsedAbilities(minion);
            for (int i = 0; i < catalog.Length; i++)
                if ((used & (1 << i)) == 0) Add(CompOldGodAbility, catalog[i]);
        }
        if (known && (isOwn || (ent.Card.Id == "BE_055t" && ent.Controller.Hero.Weapon == ent))
            && (ent.Card?.Id == "MEND_046t" || (fairCard?.HasStoredSpell ?? true)))
        {
            int dbf = PayloadRules.WeaponSpellDbfId(ent);
            if (dbf != 0) Add(CompStoredSpell, Cards.FromAssetId(dbf)?.Id);
            if (ent.Card?.Id == "MEND_046t")
                Add(CompStoredSpell, PayloadRules.Entries(ent, 1).FirstOrDefault()?.Card?.Id);
        }
        if (fairCard?.Held is { Count: > 0 } held)
            foreach (string id in held) Add(CompHeldMinion, id);
        if (AutoFeatureLayout >= 5 && known) Add(CompHeldMinion, AutoComingSoldier(ent));
        if (includeCreator && known)
        {
            int creatorId = ent[GameTag.DISPLAYED_CREATOR];
            if (creatorId == 0) creatorId = ent[GameTag.CREATOR];
            if (creatorId > 0 && ReadEntity(game, creatorId) is { } creator && creator is not Unknown
                && (isOwn || creator.Zone?.Type is not (Zone.HAND or Zone.DECK)) && creator.Card?.Id != ent.Card?.Id)
                Add(CompCreator, creator.Card?.Id);
        }
        if (known && ent.AppliedEnchantments is { Count: > 0 } enchantments)
            foreach (IPlayable enchantment in enchantments)
            {
                if (count == AutoMaxComp) break;
                if (enchantment is not (null or Unknown) && enchantment.Card?.Id != ent.Card?.Id)
                    Add(CompEnchantment, enchantment.Card?.Id);
            }
        if (ids != null && count != AutoMaxComp)
        {
            Array.Resize(ref ids, count);
            Array.Resize(ref roles, count);
        }
        return (ids, roles);

        void AddPart(byte role, GameTag tag)
        {
            int dbf = ent.Card[tag];
            if (dbf == 0) dbf = ent[tag];
            if (dbf != 0) Add(role, Cards.FromAssetId(dbf)?.Id);
        }

        void Add(byte role, string id)
        {
            if (string.IsNullOrEmpty(id) || count == AutoMaxComp) return;
            ids ??= new string[AutoMaxComp];
            roles ??= new int[AutoMaxComp];
            for (int i = 0; i < count; i++)
                if (roles[i] == role && ids[i] == id) return;
            ids[count] = id;
            roles[count++] = role;
        }
    }

    /// <summary>A Dark Gift discover offer (DARK_GIFT_ENTITY links it to the rolled gift spell) also carries that gift's
    /// enchantment as a CompEnchantment component: the same id and role the card has once picked, so the choice step
    /// sees what each offer would become.</summary>
    /// <summary>The Dark Gift this offer of the open choice receives when picked, or null. The engine leaves
    /// DARK_GIFT_ENTITY on the offers that were not picked (Xavius's stay in the deck, Jumpscare!'s are shuffled into
    /// it), so the link only counts in the choice that rolled it: its source is the gift executor EDR_102t, which
    /// created the gift spell. Another discover that offers such a card offers it without a gift.</summary>
    private static DarkGifts.Gift OfferedDarkGift(Game game, Choice choice, IPlayable ent)
    {
        int link = ent[GameTag.DARK_GIFT_ENTITY];
        if (link == 0 || choice == null || !choice.Choices.Contains(ent.Id) ||
            ReadEntity(game, choice.SourceId)?.Card?.Id != "EDR_102t") return null;
        if (ReadEntity(game, link) is not { } spell || spell is Unknown || spell[GameTag.CREATOR] != choice.SourceId) return null;
        return DarkGifts.Registry.FirstOrDefault(g => g.SpellId == spell.Card?.Id);
    }

    /// <summary>The tag effects of an offer's Dark Gift enchantment (stats, cost, keywords), read from the engine's
    /// definition of the enchantment card; empty without a gift.</summary>
    private static IEffect[] OfferedDarkGiftEffects(Game game, Choice choice, IPlayable ent) =>
        OfferedDarkGift(game, choice, ent) is { } gift
            ? Cards.FromId(gift.EnchantmentId)?.Power?.Enchant?.Effects ?? Array.Empty<IEffect>()
            : Array.Empty<IEffect>();

    /// <summary>value after the effects on tag, applied in order (as Effect.ApplyTo does for these operators).</summary>
    private static int AfterEffects(IEffect[] effects, GameTag tag, int value)
    {
        foreach (var effect in effects)
        {
            if (effect.Tag != tag) continue;
            value = effect.Operator switch
            {
                EffectOperator.ADD => value + effect.Value,
                EffectOperator.SUB => value - effect.Value,
                EffectOperator.MUL => value * effect.Value,
                _ => effect.Value,
            };
        }
        return value;
    }

    private static (string[] CompIds, int[] CompRoles) WithOfferedDarkGift(Game game, Choice choice, IPlayable ent,
        (string[] CompIds, int[] CompRoles) components) =>
        WithEnchantment(components, OfferedDarkGift(game, choice, ent)?.EnchantmentId);

    private static bool AutoAffordable(Controller controller, IPlayable card, bool enoughMana)
    {
        if (PlayLockRules.IsLockedInHand(controller, card)) return false;
        var quote = CostRules.Quote(controller, card);
        return quote.Kind == SabberStoneCore.Model.Costs.CostPaymentKind.Mana ? enoughMana : CostRules.CanPay(controller, quote);
    }

    /// <summary>Zee's Might: every fifth minion its owner plays triggers its Battlecry twice.</summary>
    private const string AutoDoublingPower = "JAIL_800hp2";

    private static bool AutoNextBattlecryDoubled(Controller controller)
    {
        foreach (var power in controller.HeroPowers)
            if (power.Card.Id == AutoDoublingPower) return power[GameTag.TAG_SCRIPT_DATA_NUM_1] == 4;
        return false;
    }

    private static (string[] CompIds, int[] CompRoles) WithEnchantment((string[] CompIds, int[] CompRoles) components, string enchantment)
    {
        int count = components.CompIds?.Length ?? 0;
        if (enchantment == null || count >= AutoMaxComp) return components;
        for (int i = 0; i < count; i++)
            if (components.CompRoles[i] == CompEnchantment && components.CompIds[i] == enchantment) return components;
        var ids = new string[count + 1];
        var roles = new int[count + 1];
        if (count > 0)
        {
            Array.Copy(components.CompIds, ids, count);
            Array.Copy(components.CompRoles, roles, count);
        }
        ids[count] = enchantment;
        roles[count] = CompEnchantment;
        return (ids, roles);
    }

    private static float RaceBucket(Card card) => (card?.GetRawRace() switch
    {
        Race.BEAST => 1, Race.DEMON => 2, Race.DRAGON => 3, Race.MECHANICAL => 4, Race.MURLOC => 5,
        Race.PIRATE => 6, Race.TOTEM => 7, Race.ELEMENTAL => 8, Race.NAGA => 9, Race.UNDEAD => 10,
        Race.QUILBOAR => 11, Race.ALL => 12, Race.DRAENEI => 13, _ => 0
    }) / 13f;

    private static float SpellSchoolNorm(Card card) => Math.Clamp((card?[GameTag.SPELL_SCHOOL] ?? 0) / 8f, 0, 1);
    private static float AutoClass(CardClass value) => Math.Clamp((int)value, 0, 14) / 14f;
    private static float AutoScriptLog(int value) => (float)Math.Log(1.0 + Math.Clamp(value, 0, 100)) / 4f;
    private static float AutoSignedLog(int value) => (float)(Math.Sign(value) * Math.Log(1.0 + Math.Abs((double)value)));
    private static bool AutoHasParts(Card def) => def != null &&
        (def[GameTag.MODULAR_ENTITY_PART_1] != 0 || def[GameTag.MODULAR_ENTITY_PART_2] != 0 ||
         def[AssembleRules.FirstHalf] != 0 || def[AssembleRules.SecondHalf] != 0);
    private static bool AutoHasParts(int[] roles) => roles != null &&
        Array.Exists(roles, role => role is CompModular or CompAssembleHalf);

    private sealed class AutoPrintedCard
    {
        internal readonly Card Definition;
        internal readonly int Cost, Attack, Health, Durability;
        internal readonly float Race, School;
        internal readonly bool HasParts, OnBoardEffect;
        internal readonly string[] OldGodAbilities;

        internal AutoPrintedCard(Card card)
        {
            Definition = card;
            Cost = card.Cost;
            Attack = card.ATK;
            Health = card.Health;
            Durability = card[GameTag.DURABILITY];
            Race = RaceBucket(card);
            School = SpellSchoolNorm(card);
            HasParts = AutoHasParts(card);
            OldGodAbilities = OldGodRules.Catalog(card.Id);
            var text = card.Text;
            OnBoardEffect = !string.IsNullOrEmpty(text) &&
                (text.Contains("freeze", StringComparison.OrdinalIgnoreCase)
                || text.Contains("at the end of", StringComparison.OrdinalIgnoreCase)
                || text.Contains("at the start of", StringComparison.OrdinalIgnoreCase)
                || text.Contains("after ", StringComparison.OrdinalIgnoreCase)
                || text.Contains("whenever ", StringComparison.OrdinalIgnoreCase));
        }
    }

    private static readonly System.Runtime.CompilerServices.ConditionalWeakTable<Card, AutoPrintedCard> AutoPrinted = new();
    private static AutoPrintedCard PrintedFor(Card card) => card == null ? null :
        AutoPrinted.GetValue(card, static definition => new AutoPrintedCard(definition));
    private static AutoPrintedCard[] AutoPrintedById = new AutoPrintedCard[1024];
    private static readonly object AutoPrintedSync = new();

    private static AutoPrintedCard CanonicalPrinted(FairCard card)
    {
        int id = card.CardInternId;
        var table = Volatile.Read(ref AutoPrintedById);
        if (id < table.Length && Volatile.Read(ref table[id]) is { } hit) return hit;
        if (id == 0) return null;
        lock (AutoPrintedSync)
        {
            table = AutoPrintedById;
            if (id >= table.Length)
            {
                Array.Resize(ref table, Math.Max(id + 1, table.Length * 2));
                Volatile.Write(ref AutoPrintedById, table);
            }
            if (table[id] is { } existing) return existing;
            var feature = PrintedFor(TryCard(card.CardId));
            Volatile.Write(ref table[id], feature);
            return feature;
        }
    }

    // Attributes 48-54 of hand, minion and weapon tokens in layout 4. DeckPlanEvaluator.Tag (attributes 20-24 and 28 in hand, 7-9 and
    // 29-31 on the board) only sees tags written on the entity itself, so it misses almost every printed keyword.
    private const int AutoKeywordAttr = 48, AutoFatigueAttr = 55;
    private static readonly GameTag[] AutoKeywordTags =
        [GameTag.RUSH, GameTag.CHARGE, GameTag.LIFESTEAL, GameTag.POISONOUS, GameTag.REBORN, GameTag.TRADEABLE, GameTag.CANT_BE_TARGETED_BY_SPELLS];

    private static void FillAutoKeywords(Span<float> attrs, IPlayable ent, Card def, bool inHand)
    {
        if (AutoFeatureLayout < 4) return;
        for (int i = 0; i < AutoKeywordTags.Length; i++)
        {
            var tag = AutoKeywordTags[i];
            bool has = tag == GameTag.TRADEABLE && !inHand ? false
                : tag == GameTag.LIFESTEAL && ent != null ? ent.HasLifeSteal
                : (ent != null ? ent[tag] : def?[tag] ?? 0) != 0;
            if (tag == GameTag.REBORN && ent != null && ent[GameTag.HAS_BEEN_REBORN] != 0) has = false;
            attrs[AutoKeywordAttr + i] = has ? 1 : 0;
        }
    }

    private static float[] AutoHandAttrs(CardAtom atom, int slot, FairCard card = null, IPlayable ent = null,
        bool hasParts = false) => AutoHandAttrs(atom, slot, card, ent, hasParts, TryCard(atom.Id));

    private static float[] AutoHandAttrs(CardAtom atom, int slot, FairCard card, IPlayable ent, bool hasParts, Card def)
    {
        var attrs = new float[AutoAttrWidth];
        FillAutoHandAttrs(atom, slot, card, ent, hasParts, def, attrs);
        return attrs;
    }

    private static void FillAutoHandAttrs(CardAtom atom, int slot, FairCard card, IPlayable ent, bool hasParts,
        Card def, Span<float> attrs)
    {
        var type = card?.Type ?? def?.Type;
        attrs[0] = (float)atom.Cost;
        attrs[1] = (float)atom.CostDelta;
        attrs[2] = (float)atom.Playable;
        attrs[3] = (float)atom.ScriptData1Log;
        attrs[4] = (float)atom.HasScriptData1;
        attrs[5] = (float)atom.HandStatBoost;
        attrs[6] = AutoLayout1 ? (float)atom.HandKeywordScore : 0;
        attrs[7] = (float)atom.HasAttachedOrStored;
        attrs[8] = AutoLayout1 ? (float)atom.HandStatsTotal : 0;
        attrs[9] = slot / 10f;
        long attack = card?.Attack ?? def?.ATK ?? 0, health = card?.Health ?? def?.Health ?? 0;
        attrs[10] = AutoStat(attack);
        attrs[11] = AutoStat(health);
        attrs[12] = Math.Clamp(card?.Durability ?? def?[GameTag.DURABILITY] ?? 0, 0, 10) / 5f;
        FillAutoNumericFlags(attrs, attack, health, 0, null);
        attrs[13] = type == CardType.MINION ? 1 : 0;
        attrs[14] = type == CardType.SPELL ? 1 : 0;
        attrs[15] = type == CardType.WEAPON ? 1 : 0;
        attrs[16] = type == CardType.LOCATION ? 1 : 0;
        attrs[17] = type == CardType.HERO ? 1 : 0;
        attrs[18] = (card?.Taunt ?? def?.Taunt ?? false) ? 1 : 0;
        attrs[19] = (card?.DivineShield ?? def?.DivineShield ?? false) ? 1 : 0;
        attrs[20] = Tag(GameTag.RUSH) != 0 ? 1 : 0;
        attrs[21] = Tag(GameTag.CHARGE) != 0 ? 1 : 0;
        attrs[22] = Tag(GameTag.LIFESTEAL) != 0 ? 1 : 0;
        attrs[23] = Tag(GameTag.POISONOUS) != 0 ? 1 : 0;
        attrs[24] = Tag(GameTag.REBORN) != 0 ? 1 : 0;
        attrs[25] = (card != null ? card.AttackLimit >= 2 : def?.Windfury == true || Tag(GameTag.MEGA_WINDFURY) != 0) ? 1 : 0;
        attrs[26] = (card != null ? DeckPlanEvaluator.Deathrattle(card) : def?.Deathrattle == true) ? 1 : 0;
        attrs[27] = (def?[GameTag.BATTLECRY] ?? 0) != 0 || Tag(GameTag.BATTLECRY) != 0 ? 1 : 0;
        attrs[28] = Tag(GameTag.TRADEABLE) != 0 ? 1 : 0;
        attrs[29] = Math.Clamp(Tag(GameTag.SPELLPOWER), 0, 10) / 5f;
        var feature = PrintedFor(ent?.Card ?? def);
        attrs[30] = (feature?.OldGodAbilities.Length ?? 0) > 0 ? 1 : 0;
        attrs[31] = hasParts || feature?.HasParts == true ? 1 : 0;
        attrs[32] = AutoScriptLog(card?.ScriptData2 ?? Tag(GameTag.TAG_SCRIPT_DATA_NUM_2));
        attrs[33] = feature?.School ?? 0;
        attrs[34] = feature?.Race ?? 0;
        attrs[35] = ent?.Game != null && ent.Controller != null && ent.Card != null &&
            PoweredUp.IsMet(ent) ? 1f : 0f;
        FillAutoKeywords(attrs, ent, def, inHand: true);
        int Tag(GameTag tag) => card != null ? DeckPlanEvaluator.Tag(card, tag) : def?[tag] ?? 0;
    }

    private struct AutoProgress(Controller ctrl, FairPlayer player)
    {
        public readonly int CthunMask = CthunRules.Progress(ctrl) & 15;
        public int CthunPop => System.Numerics.BitOperations.PopCount((uint)CthunMask);
        public readonly int CthunDiscount = ctrl[(GameTag)31161];
        public readonly int Herald = HeraldRules.Count(ctrl), Imbue = ctrl[GameTag.IMBUE];
        public readonly int PendingRewards = player.PendingQuestRewards.Count, HeroPortal = ctrl.Hero[(GameTag)4717];
        public int DrSummons = Math.Max(0, ctrl[(GameTag)32702]);
        public int SpellsCast, SchoolMask, MinionsDied, DrDied;
        public int Schools => System.Numerics.BitOperations.PopCount((uint)SchoolMask);

        public void AddHistory(AutoHistoryProgress history)
        {
            DrSummons += history.DrSummons;
            SpellsCast = history.SpellsCast;
            SchoolMask = history.SchoolMask;
            MinionsDied = history.MinionsDied;
            DrDied = history.DrDied;
        }

        public void FillDense(Span<float> dense, int side)
        {
            dense[108 + side] = CthunPop / 4f;
            dense[110 + side] = Math.Clamp(Herald, 0, 8) / 4f;
            dense[112 + side] = Math.Clamp(Imbue, 0, 10) / 5f;
            dense[114 + side] = Math.Clamp(DrSummons, 0, 20) / 10f;
            dense[116 + side] = Math.Clamp(SpellsCast, 0, 30) / 10f;
            dense[118 + side] = Math.Clamp(Schools, 0, 7) / 7f;
            dense[120 + side] = Math.Clamp(MinionsDied, 0, 30) / 15f;
            dense[122 + side] = Math.Clamp(PendingRewards, 0, 5) / 3f;
            dense[124 + side] = HeroPortal != 0 ? 1 : 0;
            dense[126 + side] = AutoClass(player.Class);
        }
    }

    private static AutoState AutoTurn0State(MetaSample sample, CardClass ownClass, CardClass enemyClass,
        string ownHeroId = null, string enemyHeroId = null, int layout = 0)
    {
        using var layoutScope = UseAutoFeatureLayout(layout);
        var dense = new float[AutoDenseDim];
        for (int i = 0; i < 64; i++) dense[i] = (float)sample.Dense64[i];
        MetaSearchNet.FillGlobalRules20(sample, dense.AsSpan(64, 20));
        dense[126] = (int)ownClass / 14f;
        dense[127] = (int)enemyClass / 14f;
        if (!AutoLayout1) dense.AsSpan(29, 4).Clear();
        ApplyAutoDenseLayout(dense);
        string ownId = ownHeroId ?? Cards.HeroCard(ownClass).Id;
        string enemyId = enemyHeroId ?? Cards.HeroCard(enemyClass).Id;
        var tokens = new List<AutoToken>
        {
            new(ownId, 1, 0, HeroAttrs(sample.OwnDeck.Sum(c => c.Count), sample.Hand.Length, 0.1f, ownClass)),
            new(enemyId, 2, 0, HeroAttrs((float)(sample.Dense64[22] * 10), (float)sample.Dense64[17], 0, enemyClass))
        };
        for (int i = 0; i < sample.Hand.Length; i++)
            tokens.Add(new AutoToken(sample.Hand[i].Id, 3, i, AutoHandAttrs(sample.Hand[i], i)));
        return new AutoState(0, dense, sample.OwnDeck, [], tokens.ToArray());

        static float[] HeroAttrs(float deck, float hand, float mana, CardClass cardClass)
        {
            var attrs = new float[AutoAttrWidth];
            attrs[0] = 3;
            attrs[2] = 3;
            attrs[9] = 0.2f;
            attrs[10] = 1;
            attrs[11] = mana;
            attrs[12] = mana;
            attrs[13] = deck / 30f;
            attrs[14] = hand / 10f;
            attrs[27] = AutoLayout1 ? AutoClass(cardClass) : 0;
            return attrs;
        }
    }

    private static AutoState EncodeAutoState(Game game, Controller controller, FairFacts facts,
        string[] played, ReadOnlySpan<double> temporal, int intraTurnStep, out Dictionary<int, int> entityToToken,
        CountAtom[] deckOverride = null, CountAtom[] playedAtoms = null,
        (AutoHistoryProgress Own, AutoHistoryProgress Enemy)? historyProgress = null, bool needPointers = true,
        TurnEvalCache cache = null, Dictionary<int, int> pointerBuffer = null, bool handTokens = false, OpeningSlots opening = null,
        int layout = 0, HashSet<int> hiddenIds = null)
    {
        using var layoutScope = UseAutoFeatureLayout(layout);
        var own = facts.Own;
        var enemy = facts.Opponent;
        var opponent = controller.Opponent;
        bool active = game.CurrentPlayer == controller;
        bool heroCanAttack = active && controller.Hero.CanAttack;
        bool heroPowerReady = false;
        if (active && !controller.HeroPowerDisabled)
            foreach (var power in controller.HeroPowers)
                if (!power.IsExhausted && !power.IsPassiveHeroPower && CostRules.CanPlay(controller, power))
                {
                    heroPowerReady = true;
                    break;
                }
        bool pending = controller.Choice != null && game.Step != Step.BEGIN_MULLIGAN;
        int cardsPlayed = active ? controller.NumCardsPlayedThisTurn : 0;
        Span<float> dense = stackalloc float[AutoDenseDim];
        dense.Clear();
        MetaSearchNet.FillDense64(own, enemy, facts.Turn, own.Hand, dense[..64]);
        // Who began. Not the seat number: Aya's lists can change the order.
        dense[33] = game.FirstPlayer?.PlayerId == controller.PlayerId ? 1f : 0f;
        if (!AutoLayout1) FillAutoBoardDamage(game, own, enemy, active, dense);
        Span<double> rules = stackalloc double[20];
        MetaSearchNet.FillLiveGlobalRules20(own, enemy, rules);
        for (int i = 0; i < rules.Length; i++) dense[64 + i] = (float)rules[i];
        // Fatigue: always 0 in the games layout 1 models learned from (it was read from the wrong entity).
        dense[68] = dense[69] = 0;
        if (!temporal.IsEmpty)
            for (int i = 0; i < 12; i++) dense[84 + i] = (float)temporal[i];
        MetaSearchNet.FillAura4(own, enemy, dense.Slice(96, 4));
        dense[100] = Math.Clamp(cardsPlayed, 0, 15) / 5f;
        dense[101] = Math.Clamp(controller.CurrentSpellPower, 0, 10) / 5f;
        dense[102] = Math.Clamp(opponent.CurrentSpellPower, 0, 10) / 5f;
        dense[103] = heroCanAttack ? 1f : 0f;
        dense[104] = heroPowerReady ? 1f : 0f;
        dense[105] = pending ? 1f : 0f;
        dense[106] = cardsPlayed > 0 ? 1f : 0f;
        dense[107] = Math.Clamp(intraTurnStep, 0, 15) / 10f;

        var ownProgress = new AutoProgress(controller, own);
        var enemyProgress = new AutoProgress(opponent, enemy);
        var progress = historyProgress.GetValueOrDefault();
        if (!historyProgress.HasValue)
        {
            var (history, hidden) = ReadableAutoHistory(game, controller);
            hiddenIds ??= hidden;
            ReadHistoryProgress(history, controller, hidden, 0, ref progress.Own, ref progress.Enemy);
        }
        ownProgress.AddHistory(progress.Own);
        enemyProgress.AddHistory(progress.Enemy);
        ownProgress.FillDense(dense, 0);
        enemyProgress.FillDense(dense, 1);

        var tokens = tokenScratch ?? new AutoToken[64];
        tokenScratch = null;
        int tokenCount = 0;
        var pointers = needPointers || pending ? pointerBuffer ?? new Dictionary<int, int>(24) : null;
        long ownEhp = (long)own.Hero.Health + own.Hero.Armor, enemyEhp = (long)enemy.Hero.Health + enemy.Hero.Armor;
        AddHero(own, controller, ownProgress, 1, heroCanAttack, heroPowerReady, own.Mana);
        AddHero(enemy, opponent, enemyProgress, 2, false, enemy.HeroPower is { Exhausted: false }, enemy.BaseMana);
        var bindings = AutoFeatureLayout >= 9 ? AutoBindings(game, controller) : null;
        Span<float> handAttrs = stackalloc float[AutoAttrWidth];
        bool nextDoubled = AutoFeatureLayout >= 7 && AutoNextBattlecryDoubled(controller);
        for (int slot = 0; slot < own.Hand.Count; slot++)
        {
            var card = own.Hand[slot];
            if (AutoKnown(card))
            {
                var ent = Entity(card);
                // A simulated copy still shares the entities it has not touched with its parent. Whether a card's condition is
                // met depends on its owner (corpses, last turn's plays), so ask this game's own entity.
                if (ent?.Card != null && ent.Game != game && PoweredUp.HasCondition(ent.Card)) ent = game.IdEntityDic[card.EntityId];
                int mana = own.Mana;
                bool affordable = AutoFeatureLayout >= 7 && ent is not (null or Unknown) ? AutoAffordable(controller, ent, card.Cost <= mana) : card.Cost <= mana;
                bool bound = AutoIsBound(bindings, card.EntityId); // changes without touching the card
                var reusable = !bound && ReusableToken(card, ent, inHand: true) ? cache : null;
                var token = reusable?.FindToken(card, ent.Card, 3, slot, affordable);
                if (token != null && AutoFeatureLayout >= 4)
                {
                    handAttrs.Clear();
                    FillAutoKeywords(handAttrs, ent, null, inHand: true);
                    if (!token.Attrs.AsSpan(AutoKeywordAttr).SequenceEqual(handAttrs[AutoKeywordAttr..])) token = null;
                }
                bool doubled = nextDoubled && ent is Minion { HasBattleCry: true };
                // The cache key does not hold the count of the hero power.
                if (token != null && AutoFeatureLayout >= 7 && doubled != (token.CompIds?.Contains(AutoDoublingPower) ?? false)) token = null;
                if (token != null)
                {
                    AddToken(token, card.EntityId);
                    continue;
                }
                var components = ExtractComponents(game, ent, card, true, false);
                if (doubled) components = WithEnchantment(components, AutoDoublingPower);
                if (bound) components = WithBindings(components, bindings, card.EntityId);
                var printed = CanonicalPrinted(card);
                handAttrs.Clear();
                FillAutoHandAttrs(BuildHandAtom(card, mana, printed) with { Playable = affordable ? 1 : 0 }, slot, card, ent,
                    AutoHasParts(components.CompRoles), printed?.Definition, handAttrs);
                FillAutoHerald(ent, handAttrs);
                token = new AutoToken(card.CardId, 3, slot, Features(handAttrs), components.CompIds, components.CompRoles);
                reusable?.CacheToken(card, ent.Card, token, affordable);
                AddToken(token, card.EntityId);
            }
        }

        AddBoard(own, 4);
        AddBoard(enemy, 5);
        AddEffects(own, controller, ownProgress, 6, heroPowerReady);
        AddEffects(enemy, opponent, enemyProgress, 7, false);
        if (pending)
        {
            int slot = 0;
            foreach (int id in controller.Choice.Choices)
            {
                if (pointers.ContainsKey(id) || ReadEntity(game, id) is not { } ent || ent is Unknown)
                    continue;
                var card = ent.Card;
                var components = WithOfferedDarkGift(game, controller.Choice, ent, ExtractComponents(game, ent, null, true, false));
                // A Dark Gift offer shows the stats, cost and keywords it will have once picked (as its hand token will).
                var gift = OfferedDarkGiftEffects(game, controller.Choice, ent);
                int choiceCost = Math.Max(0, AfterEffects(gift, GameTag.COST, ent.Cost));
                var attrs = new float[AutoAttrWidth];
                attrs[0] = AutoScaled(choiceCost);
                attrs[1] = choiceCost <= own.Mana ? 1 : 0;
                attrs[2] = AutoScaled(card.ATK);
                attrs[3] = AutoScaled(card.Health);
                attrs[4] = ent is Minion m && m.HasTaunt || card.Taunt || Gifted(GameTag.TAUNT) ? 1 : 0;
                attrs[5] = ent is Minion n && n.HasDivineShield || card.DivineShield || Gifted(GameTag.DIVINE_SHIELD) ? 1 : 0;
                attrs[6] = ent[GameTag.DEATHRATTLE] != 0 || card.Deathrattle ? 1 : 0;
                attrs[7] = card.Type == CardType.SPELL ? 1 : 0;
                attrs[8] = card.Type == CardType.MINION ? 1 : 0;
                attrs[9] = card.Type is CardType.WEAPON or CardType.LOCATION ? 1 : 0;
                long choiceAttack = Math.Max(0, AfterEffects(gift, GameTag.ATK, (ent as Character)?.AttackDamage ?? card.ATK));
                long choiceHealth = AfterEffects(gift, GameTag.HEALTH, (ent as Character)?.Health ?? card.Health);
                attrs[10] = AutoStat(choiceAttack);
                attrs[11] = AutoStat(choiceHealth);
                FillAutoNumericFlags(attrs, choiceAttack, choiceHealth, 0, null);
                attrs[12] = Keyword(GameTag.RUSH);
                attrs[13] = Keyword(GameTag.CHARGE);
                attrs[14] = Keyword(GameTag.LIFESTEAL);
                attrs[15] = Keyword(GameTag.POISONOUS);
                attrs[16] = Keyword(GameTag.REBORN);
                attrs[17] = card.Windfury || Keyword(GameTag.WINDFURY) != 0 || Keyword(GameTag.MEGA_WINDFURY) != 0 ? 1 : 0;
                attrs[18] = Keyword(GameTag.BATTLECRY);
                attrs[19] = SpellSchoolNorm(card);
                attrs[20] = AutoHasParts(components.CompRoles) || AutoHasParts(card) ? 1 : 0;
                Add(card.Id, 8, Math.Min(slot++, 7), attrs, id, components);

                float Keyword(GameTag tag) => ent[tag] != 0 || card[tag] != 0 || Gifted(tag) ? 1 : 0;
                bool Gifted(GameTag tag) => AfterEffects(gift, tag, 0) != 0;
            }
        }

        if (handTokens)
            foreach (var token in PublicHandTokens(game, controller, opening, hiddenIds, bindings)) AddToken(token, 0);

        entityToToken = pointers;
        var deck = deckOverride ?? EncodeOwnDeck(facts.OwnDeckKnowledge);
        var encoded = tokens.AsSpan(0, tokenCount).ToArray();
        Array.Clear(tokens, 0, tokenCount);
        tokenScratch = tokens;
        ApplyAutoDenseLayout(dense);
        if (AutoFeatureLayout >= 3) FillAutoDeckBuildFlags(controller, dense);
        return new AutoState(facts.Turn, Features(dense), deck, playedAtoms ?? AutoCounts(played), encoded);

        float[] Features(ReadOnlySpan<float> values) => cache == null ? values.ToArray() : cache.Features(values);

        IPlayable Entity(FairCard card) => ReadEntity(game, card.EntityId);

        bool ReusableToken(FairCard card, IPlayable entity, bool inHand = false) => cache != null &&
            entity is not (null or Unknown) && (entity.AppliedEnchantments?.Count ?? 0) == 0 &&
            (!inHand || entity.Card is { ConsumesHistory: false } definition && !PoweredUp.HasCondition(definition)) &&
            !card.HasStoredSpell && entity.Card?.Id != "MEND_046t" &&
            PayloadRules.Entries(entity, 1).FirstOrDefault() == null && card.Held == null &&
            PrintedFor(entity.Card).OldGodAbilities.Length == 0 &&
            entity[GameTag.MODULAR_ENTITY_PART_1] == 0 && entity[GameTag.MODULAR_ENTITY_PART_2] == 0 &&
            entity[AssembleRules.FirstHalf] == 0 && entity[AssembleRules.SecondHalf] == 0 &&
            // The Soldier depends on the owner's class and Herald count.
            (AutoFeatureLayout < 5 || entity.Card[HeraldRules.Keyword] == 0 || AutoComingSoldier(entity) == null);

        // What the Soldier would be if the card Heralded now (HeraldRules.ConfigureSummon).
        void FillAutoHerald(IPlayable ent, Span<float> attrs)
        {
            if (AutoFeatureLayout < 5 || ent is Unknown || AutoComingSoldier(ent) is not { } soldier) return;
            int factor = 1 << HeraldRules.Tier(ent.Controller);
            attrs[41] = AutoScriptLog(Cards.FromId(soldier)[GameTag.TAG_SCRIPT_DATA_NUM_1] * factor);
            attrs[42] = AutoScriptLog(factor);
        }

        void Add(string cardId, int zone, int slot, float[] attrs, int entityId = 0,
            (string[] CompIds, int[] CompRoles) components = default)
        {
            AddToken(new AutoToken(cardId, zone, slot, attrs, components.CompIds, components.CompRoles), entityId);
        }

        void AddToken(AutoToken token, int entityId)
        {
            if (tokenCount == tokens.Length) Array.Resize(ref tokens, tokenCount * 2);
            tokens[tokenCount++] = token;
            if (entityId > 0) pointers?.TryAdd(entityId, tokenCount);
        }

        void AddHero(FairPlayer player, Controller ctrl, AutoProgress progress, int zone, bool canAttack, bool powerReady, int mana)
        {
            Span<float> attrs = stackalloc float[AutoAttrWidth];
            attrs.Clear();
            FillHeroAttrs(player, ctrl, progress, canAttack, powerReady, mana, zone == 1 ? enemyEhp : ownEhp, attrs);
            var hero = ctrl.Hero;
            var components = (hero.AppliedEnchantments?.Count ?? 0) == 0 &&
                player.Hero.Held == null && !player.Hero.HasStoredSpell &&
                hero[GameTag.MODULAR_ENTITY_PART_1] == 0 && hero[GameTag.MODULAR_ENTITY_PART_2] == 0 &&
                hero[AssembleRules.FirstHalf] == 0 && hero[AssembleRules.SecondHalf] == 0
                ? default : ExtractComponents(game, hero, player.Hero, zone == 1, false);
            bool reusable = cache != null && components == default;
            var token = reusable ? (zone == 1 ? cache.OwnHeroToken : cache.EnemyHeroToken) : null;
            if (token == null || token.CardId != player.Hero.CardId ||
                !System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(attrs)
                    .SequenceEqual(System.Runtime.InteropServices.MemoryMarshal.Cast<float, int>(token.Attrs.AsSpan())))
            {
                token = new AutoToken(player.Hero.CardId, zone, 0, Features(attrs), components.CompIds, components.CompRoles);
                if (reusable)
                {
                    if (zone == 1) cache.OwnHeroToken = token;
                    else cache.EnemyHeroToken = token;
                }
            }
            AddToken(token, player.Hero.EntityId);
        }

        void AddBoard(FairPlayer player, int zone)
        {
            int slot = 0;
            long opposingEhp = zone == 4 ? enemyEhp : ownEhp;
            Span<float> attrs = stackalloc float[AutoAttrWidth];
            for (int i = 0; i < player.Board.Count + player.Locations.Count; i++)
            {
                var card = i < player.Board.Count ? player.Board[i] : player.Locations[i - player.Board.Count];
                if (!AutoKnown(card)) continue;
                var ent = Entity(card);
                bool isLocation = i >= player.Board.Count;
                int tokenSlot = Math.Min(slot++, 7);
                if (AutoFeatureLayout >= 8 && player.Locations.Count > 0 && ent != null)
                {
                    var row = ent.Controller.BoardZone;
                    for (int place = 0; place < row.SlotCount; place++)
                        if (row.GetSlot(place) == ent) { tokenSlot += 8 * (place + 1); break; }
                }
                var reusable = ReusableToken(card, ent) ? cache : null;
                var token = reusable?.FindToken(card, ent.Card, zone, tokenSlot, false);
                // Cached tokens hold the margin against the opposing hero, which changes without touching the minion.
                attrs.Clear();
                if (!isLocation)
                {
                    FillAutoNumericFlags(attrs, card.Attack, card.Health, 0, opposingEhp);
                    FillAutoKeywords(attrs, ent, null, inHand: false);
                }
                if (token != null && AutoNumericFlagsMatch(token, attrs))
                {
                    AddToken(token, card.EntityId);
                    continue;
                }
                bool textOff = AutoFeatureLayout >= 7 && ent is Minion { IsSilenced: true };
                var components = ExtractComponents(game, ent, card, zone == 4, false);
                if (textOff) components = OnlyAttachments(components);
                components = WithBindings(components, bindings, card.EntityId);
                attrs.Clear();
                var atom = BuildBoardAtom(card, isLocation);
                FillBoardAtomAttributes(atom, attrs[..20]);
                if (!AutoLayout1) attrs[11] = attrs[12] = attrs[13] = attrs[16] = 0;
                if (!isLocation)
                {
                    // The shared board atom caps stats at 30 for older models; V2 uses the 100 cap and flags.
                    attrs[0] = AutoStat(card.Attack);
                    attrs[1] = AutoStat(card.Health);
                    attrs[15] = AutoStat(Math.Max((long)card.Health + card.Damage, card.Health));
                    FillAutoNumericFlags(attrs, card.Attack, card.Health, 0, opposingEhp);
                }
                attrs[20] = Math.Clamp(card.Cost, 0, 15) / 10f;
                attrs[40] = card.HasAttachedEffects || (isLocation && AutoHasParts(components.CompRoles)) ? 1 : 0;
                attrs[41] = AutoScriptLog(BoundedScriptData1(card));
                attrs[42] = AutoScriptLog(card.ScriptData2);
                FillAutoHerald(ent, attrs);
                if (isLocation)
                    attrs[21] = card.Exhausted ? 1 : 0;
                else
                {
                    var minion = ent as Minion;
                    var printed = ent == null ? CanonicalPrinted(card) : PrintedFor(ent.Card);
                    int abilityCount = minion != null && !minion.IsSilenced ? printed.OldGodAbilities.Length : 0;
                    bool oldGod = abilityCount != 0;
                    bool blocksAttack = oldGod && OldGodRules.UsedAbilities(minion) != 15;
                    int remaining = oldGod ? abilityCount -
                        System.Numerics.BitOperations.PopCount((uint)(OldGodRules.UsedAbilities(minion) &
                        ((1 << abilityCount) - 1))) : 0;
                    bool canActivate = oldGod && (active && zone == 4 ? OldGodRules.CanActivate(controller, minion) :
                        remaining > 0 && !card.Frozen && !card.CantAttack && !card.Untouchable &&
                        card.AttacksThisTurn < card.AttackLimit);
                    int attacks = card.Frozen || card.CantAttack || card.Exhausted || card.Untouchable ||
                        card.Dormant > 0 || blocksAttack ? 0 : Math.Clamp(card.AttackLimit - card.AttacksThisTurn, 0, 4);
                    attrs[21] = card.CantAttack ? 1 : 0;
                    attrs[22] = card.CantAttackHeroes ? 1 : 0;
                    attrs[23] = card.RushOnly ? 1 : 0;
                    attrs[24] = attacks / 4f;
                    attrs[25] = card.Untouchable ? 1 : 0;
                    attrs[26] = card.Doomed ? 1 : 0;
                    attrs[27] = Math.Clamp(card.SpellPower, 0, 10) / 5f;
                    attrs[28] = card.Stealth ? 1 : 0;
                    attrs[29] = Tag(GameTag.CANT_BE_TARGETED_BY_SPELLS) != 0 ? 1 : 0;
                    attrs[30] = Tag(GameTag.CHARGE) != 0 ? 1 : 0;
                    attrs[31] = Tag(GameTag.RUSH) != 0 ? 1 : 0;
                    attrs[32] = oldGod ? 1 : 0;
                    attrs[33] = remaining / 4f;
                    attrs[34] = canActivate ? 1 : 0;
                    attrs[35] = blocksAttack ? 1 : 0;
                    attrs[36] = Math.Clamp((float)card.DeathValue.Bodies, -4, 8) / 4f;
                    attrs[37] = Math.Clamp((float)(card.DeathValue.Attack + card.DeathValue.Health), 0, 40) / 20f;
                    attrs[38] = Math.Clamp((float)card.DeathValue.Cards, 0, 8) / 4f;
                    attrs[39] = Math.Clamp((float)card.DeathValue.Other, -10, 10) / 5f;
                    attrs[43] = printed?.Race ?? 0;
                    FillAutoKeywords(attrs, ent, card.Unknown ? null : TryCard(card.CardId), inHand: false);
                }
                token = new AutoToken(textOff ? AutoSilencedBody : atom.Id, zone, tokenSlot, Features(attrs), components.CompIds, components.CompRoles);
                reusable?.CacheToken(card, ent.Card, token, false);
                AddToken(token, card.EntityId);

                int Tag(GameTag tag) => DeckPlanEvaluator.Tag(card, tag);
            }
        }

        void AddEffects(FairPlayer player, Controller ctrl, AutoProgress progress, int zone, bool hpUsable)
        {
            int slot = 0;
            bool isOwn = zone == 6;
            if (AutoKnown(player.HeroPower))
                Emit(player.HeroPower.CardId, 0, player.HeroPower.Cost / 10f, player.HeroPower.Exhausted ? 1 : 0,
                    AutoFeatureLayout >= 6 && player.HeroPower.CardId is ("JAIL_800hp2" or "JAIL_EVENT_101hp")
                        ? Math.Clamp(AutoSignedLog(player.HeroPower.ScriptData1), -10, 10) : 0,
                    flag14: hpUsable, entityId: player.HeroPower.EntityId);

            // At most AutoMaxEffects entries can be emitted. Store their source and token
            // positions so duplicate effects still point at the first emitted token.
            Span<(int Source, int Token)> seen = stackalloc (int, int)[AutoMaxEffects];
            int seenCount = 0;
            int effectCount = player.PlayerEffects.Count + player.Auras.Count;
            int EffectCount(FairCard effect) => effect.CardId == "JAIL_719e2" && Entity(effect) is { } ledger
                ? PayloadRules.Entries(ledger, 1).Length : effect.ScriptData2;
            for (int i = 0; i < effectCount; i++)
            {
                bool aura = i >= player.PlayerEffects.Count;
                var card = aura ? player.Auras[i - player.PlayerEffects.Count] : player.PlayerEffects[i];
                if (!AutoKnown(card)) continue;
                int s1 = card.ScriptData1;
                // Void membership is public. Encode its count in the same effect
                // feature as Godfrey, without exposing identities or queue order.
                int s2 = EffectCount(card);
                int s3 = card.Tags.GetValueOrDefault(AutoScriptData3);
                int duplicate = 0;
                for (int j = 0; j < seenCount; j++)
                {
                    int source = seen[j].Source;
                    var previous = source < player.PlayerEffects.Count ? player.PlayerEffects[source] :
                        player.Auras[source - player.PlayerEffects.Count];
                    if (previous.CardId == card.CardId && previous.ScriptData1 == s1 &&
                        EffectCount(previous) == s2 && previous.Tags.GetValueOrDefault(AutoScriptData3) == s3)
                    {
                        duplicate = seen[j].Token;
                        break;
                    }
                }
                if (duplicate != 0)
                {
                    if (isOwn) pointers?.TryAdd(card.EntityId, duplicate);
                    continue;
                }
                if (slot == AutoMaxEffects) continue;
                var entity = Entity(card);
                float val3 = aura ? Math.Clamp(entity is Spell spell ? AuraSpellRules.Remaining(spell) : 0, 0, 10) / 5f
                    : Math.Clamp(AutoSignedLog(s3), -10, 10);
                if (card.CardId == "JAIL_509e" && entity != null)
                {
                    // Unordered multiset. Keep duplicates and split long queues at
                    // the existing six-component boundary without changing layout.
                    var ids = PayloadRules.Entries(entity).Where(c => c is not Unknown && c[PayloadRules.Value] > 0)
                        .Select(c => c.Card.Id).OrderBy(id => id, StringComparer.Ordinal).ToArray();
                    if (ids.Length > 0)
                    {
                        foreach (var chunk in ids.Chunk(AutoMaxComp))
                            Emit(card.CardId, 1, AutoSignedLog(s1), AutoSignedLog(s2), val3, entityId: card.EntityId,
                                components: (chunk, Enumerable.Repeat((int)CompHeldMinion, chunk.Length).ToArray()));
                        continue;
                    }
                }
                Emit(card.CardId, 1, AutoSignedLog(s1), AutoSignedLog(s2), val3, flag11: aura, entityId: card.EntityId,
                    components: ExtractComponents(game, entity, card, isOwn, true));
                if (effectCount > 1) seen[seenCount++] = (i, tokenCount);
            }

            // Rituals, objectives and Sigils in play, own and enemy (public). Like an aura spell, but val3 is the number of
            // starts of the owner's turn until it goes off (a Sigil: 1). Equal ones are not merged: each of them goes off.
            for (int i = 0; AutoFeatureLayout >= 4 && i < player.Waiting.Count; i++)
            {
                var card = player.Waiting[i];
                if (!AutoKnown(card) || Entity(card) is not { } waiting) continue;
                int left = ObjectiveRules.IsObjective(waiting) ? ObjectiveRules.Remaining(waiting) : 1;
                Emit(card.CardId, 1, AutoSignedLog(card.ScriptData1), AutoSignedLog(card.ScriptData2), Math.Clamp(left, 0, 10) / 5f,
                    flag11: true, entityId: card.EntityId, components: ExtractComponents(game, waiting, card, isOwn, true));
            }

            for (int i = 0; i < player.Quests.Count; i++)
            {
                var card = player.Quests[i];
                if (!AutoKnown(card)) continue;
                int current = card.Tags.GetValueOrDefault(GameTag.QUEST_PROGRESS);
                int total = card.Tags.GetValueOrDefault(GameTag.QUEST_PROGRESS_TOTAL);
                Emit(card.CardId, 2, (float)current / Math.Max(1, total), (float)Math.Log(1.0 + Math.Max(0, current)),
                    flag12: card.GeneratedQuest, entityId: card.EntityId);
            }
            if (player.Weapon is { } weapon && AutoKnown(weapon) && slot < AutoMaxEffects)
                Emit(weapon.CardId, 5, weapon.Attack / 5f, weapon.Durability / 5f,
                    flag13: weapon.HasStoredSpell, flag14: weapon.AttackLimit >= 2,
                    entityId: weapon.EntityId,
                    components: ExtractComponents(game, ctrl.Hero.Weapon, weapon, isOwn, false));

            int knownSecrets = 0;
            if (isOwn)
                for (int i = 0; i < player.Secrets.Count; i++)
                {
                    var card = player.Secrets[i];
                    if (!AutoKnown(card)) continue;
                    Emit(card.CardId, 6, 1, entityId: card.EntityId);
                    knownSecrets++;
                }
            if (player.SecretCount > knownSecrets)
                Emit("UNKNOWN_SECRET", 6, Math.Clamp(player.SecretCount - knownSecrets, 0, 5) / 5f, 1);
            // Layouts 1 and 2 also list each location among the effects; layout 3 keeps only its board token.
            for (int i = 0; AutoFeatureLayout < 3 && i < player.Locations.Count && slot < AutoMaxEffects; i++)
            {
                var card = player.Locations[i];
                if (!AutoKnown(card)) continue;
                Emit(card.CardId, 3, card.Durability / 5f, card.Exhausted ? 1 : 0,
                    components: ExtractComponents(game, Entity(card), card, isOwn, false));
            }

            float spellsCast = Math.Clamp(progress.SpellsCast, 0, 30) / 10f;
            float schools = progress.Schools / 7f;
            if (progress.CthunMask != 0 || progress.CthunDiscount != 0)
            {
                int mask = progress.CthunMask;
                (string[] CompIds, int[] CompRoles) components = default;
                if (mask != 15)
                {
                    var remaining = OldGodRules.Catalog("BE_013").Where((_, i) => (mask & (1 << i)) == 0).ToArray();
                    components = (remaining, Enumerable.Repeat((int)CompOldGodAbility, remaining.Length).ToArray());
                }
                Emit("GLOBAL_CTHUN_PROGRESS", 7, progress.CthunPop / 4f, progress.CthunMask == 15 ? 1 : 0,
                    progress.CthunDiscount / 10f, components: components, extraBits: mask);
            }
            if (progress.DrSummons > 0)
                Emit("GLOBAL_NZOTH_DR_POOL", 7, Math.Clamp(progress.DrSummons, 0, 20) / 10f, progress.DrDied / 10f);
            if (progress.SpellsCast > 0) Emit("GLOBAL_SPELLS_PLAYED", 7, spellsCast, schools);
            if (progress.Schools > 0)
                Emit("GLOBAL_SPELL_SCHOOLS", 7, schools, spellsCast, extraBits: progress.SchoolMask);
            if (progress.PendingRewards > 0) Emit("GLOBAL_PENDING_QUEST_REWARD", 7, progress.PendingRewards / 3f);
            if (progress.HeroPortal != 0) Emit("GLOBAL_HERO_PORTAL", 7, AutoSignedLog(progress.HeroPortal));

            var publicTags = (FairTags)player.PublicTags;
            for (int i = 0; i < publicTags.Count; i++)
            {
                if (slot == AutoMaxEffects) break;
                var tag = (GameTag)publicTags.RawKeys[i];
                int value = publicTags.RawValues[i];
                if (value == 0) continue;
                string replacement = tag == PayloadRules.CoinReplacement ? Cards.FromAssetId(value)?.Id : null;
                Emit(replacement ?? AutoPublicTagId(tag), 4, AutoSignedLog(value));
            }

            void Emit(string id, int kind, float val1, float val2 = 0, float val3 = 0,
                bool flag11 = false, bool flag12 = false, bool flag13 = false, bool flag14 = false,
                int entityId = 0, (string[] CompIds, int[] CompRoles) components = default, int extraBits = 0)
            {
                if (slot == AutoMaxEffects) return;
                int tokenSlot = slot++;
                var shared = components.CompIds == null && components.CompRoles == null ? cache?.EffectTokens : null;
                var key = (id, zone, tokenSlot, kind, (flag11 ? 1 : 0) | (flag12 ? 2 : 0) |
                    (flag13 ? 4 : 0) | (flag14 ? 8 : 0), BitConverter.SingleToInt32Bits(val1),
                    BitConverter.SingleToInt32Bits(val2), BitConverter.SingleToInt32Bits(val3), extraBits);
                if (shared != null && shared.TryGetValue(key, out var token))
                {
                    AddToken(token, isOwn ? entityId : 0);
                    return;
                }
                var attrs = new float[AutoAttrWidth];
                attrs[kind] = 1;
                attrs[8] = val1;
                attrs[9] = val2;
                attrs[10] = val3;
                attrs[11] = flag11 ? 1 : 0;
                attrs[12] = flag12 ? 1 : 0;
                attrs[13] = flag13 ? 1 : 0;
                attrs[14] = flag14 ? 1 : 0;
                if (id == "GLOBAL_CTHUN_PROGRESS")
                    for (int i = 0; i < 4; i++) attrs[15 + i] = (extraBits >> i) & 1;
                else if (id == "GLOBAL_SPELL_SCHOOLS")
                    for (int i = 0; i < 7; i++) attrs[15 + i] = (extraBits >> (i + 1)) & 1;
                token = new AutoToken(id, zone, tokenSlot, attrs, components.CompIds, components.CompRoles);
                shared?.Add(key, token);
                AddToken(token, isOwn ? entityId : 0);
            }
        }

        static void FillHeroAttrs(FairPlayer player, Controller ctrl, AutoProgress progress, bool canAttack, bool hpReady, int mana,
            long opposingEhp, Span<float> attrs)
        {
            attrs[0] = AutoScaled(player.Hero.Health);
            attrs[1] = AutoScaled(player.Hero.Armor);
            attrs[2] = AutoScaled(ctrl.Hero.BaseHealth);
            attrs[3] = AutoScaled(player.Hero.Attack);
            attrs[4] = player.Hero.Frozen ? 1 : 0;
            attrs[5] = player.Hero.Immune ? 1 : 0;
            attrs[6] = canAttack ? 1 : 0;
            attrs[7] = AutoScaled(player.Weapon?.Attack ?? 0);
            attrs[8] = AutoScaled(player.Weapon?.Durability ?? 0, 5);
            attrs[9] = AutoScaled(player.HeroPower?.Cost ?? 0);
            attrs[10] = hpReady ? 1 : 0;
            attrs[11] = mana / 10f;
            attrs[12] = player.BaseMana / 10f;
            attrs[13] = player.DeckCount / 30f;
            attrs[14] = player.Hand.Count / 10f;
            // 15 stays 0: it was meant for fatigue but read the wrong entity, so no model learned it. Layout 4 has its own place.
            if (AutoFeatureLayout >= 4) attrs[AutoFatigueAttr] = Math.Clamp(player.Fatigue, 0, 30) / 10f;
            attrs[16] = player.Corpses / 10f;
            attrs[17] = player.SecretCount / 5f;
            attrs[18] = progress.CthunPop / 4f;
            attrs[19] = Math.Clamp(progress.Herald, 0, 8) / 4f;
            attrs[20] = Math.Clamp(progress.Imbue, 0, 10) / 5f;
            attrs[21] = Math.Clamp(progress.PendingRewards, 0, 5) / 3f;
            attrs[22] = progress.HeroPortal != 0 ? 1 : 0;
            attrs[23] = Math.Clamp(ctrl.CurrentSpellPower, 0, 10) / 5f;
            attrs[24] = Math.Clamp(progress.SpellsCast, 0, 30) / 10f;
            attrs[25] = Math.Clamp(progress.Schools, 0, 7) / 7f;
            attrs[26] = Math.Clamp(progress.DrSummons, 0, 20) / 10f;
            attrs[27] = AutoLayout1 ? AutoClass(player.Class) : 0;
            long health = player.Hero.Health, armor = player.Hero.Armor, attack = player.Hero.Attack;
            long weapon = player.Weapon?.Attack ?? 0;
            attrs[28] = AutoLayout1 ? AutoStat(health + armor) : 0;
            FillAutoNumericFlags(attrs, attack, health, armor, opposingEhp, infiniteAttack: AutoInfinite(weapon));
            if (AutoOverCap(weapon)) attrs[45] = 1;
        }
    }

    private static readonly System.Collections.Concurrent.ConcurrentDictionary<GameTag, string> AutoPublicTagIds = new();
    private static string AutoPublicTagId(GameTag tag) => AutoPublicTagIds.GetOrAdd(tag, static t => $"TAG_{(int)t}");

    internal static long SharedEntityChecks;
    internal static readonly System.Collections.Concurrent.ConcurrentQueue<string> SharedEntityFailures = new();

    // May be an entity of the parent game that this simulated copy still shares: read its own values, not its owner or game.
    private static IPlayable ReadEntity(Game game, int id) =>
        (uint)id < (uint)game.IdEntityDic.Capacity ? game.IdEntityDic.RawAt(id) : null;

    private static (IPlayable Source, IPlayable Target) AutoEntities(PlayerTask task, int type)
    {
        var controller = task.Controller;
        var source = task.Source;
        var target = task.ActionTarget;
        if (type == AutoHeroPower) source ??= controller.Hero.HeroPower;
        if (type == AutoHeroAttack) source ??= controller.Hero;
        if (task is ChooseTask choice)
        {
            if (controller.Choice is { SourceId: > 0 } pending)
                controller.Game.IdEntityDic.TryGetValue(pending.SourceId, out source);
            if (choice.Choices.Count == 1)
                controller.Game.IdEntityDic.TryGetValue(choice.Choices[0], out target);
        }
        return (source, target);
    }

    // The actions of a decision. Layout 8: the slots of one card, target and choice stand together, the hand rule's first
    // (AutoFilterActions); all of them carry its slot and name no meal, so that only the slot head can tell them apart.
    private static AutoAction[] DescribeAutoActions(PlayerTask[] tasks, Dictionary<int, int> pointers, int layout = 0)
    {
        using var layoutScope = UseAutoFeatureLayout(layout);
        var actions = new AutoAction[tasks.Length];
        for (int i = 0; i < tasks.Length;)
        {
            int end = i + 1;
            if (AutoFeatureLayout >= 8 && tasks[i] is PlayCardTask { ZonePosition: >= 0 } first && first.Source is Minion or BoardObject)
                while (end < tasks.Length && tasks[end] is PlayCardTask { ZonePosition: >= 0 } other && other.Source == first.Source
                    && other.ActionTarget == first.ActionTarget && other.ChooseOne == first.ChooseOne) end++;
            int rule = end > i + 1 ? 1 + ((PlayCardTask)tasks[i]).ZonePosition : 0;
            for (; i < end; i++) actions[i] = DescribeAutoAction(tasks[i], pointers, rule);
        }
        return actions;
    }

    // For the search, which compares cards: the best slot of a group stands for the whole group.
    private static float[] CollapseSlots(AutoAction[] actions, float[] logits)
    {
        float[] result = null;
        for (int i = 0; i < logits.Length;)
        {
            int end = i + 1;
            if (actions[i].RuleSlot > 0)
                while (end < logits.Length && actions[end].RuleSlot > 0 && actions[end].Position != actions[end].RuleSlot - 1) end++;
            if (end > i + 1)
            {
                result ??= (float[])logits.Clone();
                int best = i;
                for (int j = i; j < end; j++) if (logits[j] > logits[best]) best = j;
                double sum = 0;
                for (int j = i; j < end; j++) sum += Math.Exp(logits[j] - logits[best]);
                for (int j = i; j < end; j++) result[j] = logits[best] - 30;
                result[best] = (float)(logits[best] + Math.Log(sum));
            }
            i = end;
        }
        return result ?? logits;
    }

    private static AutoAction DescribeAutoAction(PlayerTask task, Dictionary<int, int> pointers, int ruleSlot = 0)
    {
        int type = AutoActionType(task.PlayerTaskType);
        var (source, target) = AutoEntities(task, type);
        int src = source == null ? -1 : pointers.GetValueOrDefault(source.Id, -1);
        int dst = target == null ? -1 : pointers.GetValueOrDefault(target.Id, -1);
        int position = (task as PlayCardTask)?.ZonePosition ?? -1;
        string targetCard = AutoCardId(target);
        // A minion put on the enemy side does not stand beside our Soldiers.
        if (AutoFeatureLayout >= 5 && ruleSlot == 0 && type == AutoPlay && target == null && source is Minion played
            && !(task.ChooseOne == 2 && EitherSideRules.Supports(played.Card)) && AutoMeal(task.Controller, played, position) is { } meal)
        {
            dst = pointers.GetValueOrDefault(meal.Id, -1);
            targetCard = AutoCardId(meal);
        }
        int chooseOne = task is PlayCardTask play && (play.Source?.Card.ChooseOne == true || play.ChooseOne > 0)
            ? play.ChooseOne : -1;
        return new AutoAction(type, src, dst, AutoCardId(source), targetCard, position, chooseOne,
            target != null, dst == 1, dst == 2, type == AutoPlay && task.Controller.BoardZone.Count > 0 && position >= 0, ruleSlot);
    }

    internal sealed class AutoEventLog
    {
        // Forks share the existing event prefix and append without copying its backing array.
        private sealed class EventTail(AutoEvent value, EventTail previous)
        {
            internal readonly AutoEvent Value = value;
            internal readonly EventTail Previous = previous;
        }

        private readonly int seat;
        private AutoEvent[] events = [];
        private int count;
        private bool shared;
        private bool fork;
        private int prefixCount;
        private EventTail tail;
        private int turn = -1;
        private int burnedHistoryCursor;
        public int TurnStep { get; private set; }
        public int Count => count;

        public AutoEventLog(int seat)
        {
            this.seat = seat;
        }

        private AutoEventLog(AutoEventLog source)
        {
            seat = source.seat;
            turn = source.turn;
            TurnStep = source.TurnStep;
            burnedHistoryCursor = source.burnedHistoryCursor;
            count = source.count;
            fork = true;
            prefixCount = source.fork ? source.prefixCount : source.count;
            tail = source.tail;
            if (count != 0)
            {
                events = source.events;
                shared = source.shared = true;
            }
        }

        public AutoEventLog Clone() => new(this);
        public AutoEvent[] All() => Since(0);
        public AutoEvent[] Since(int cursor)
        {
            if (!fork) return events.AsSpan(cursor, count - cursor).ToArray();
            if ((uint)cursor > (uint)count) throw new ArgumentOutOfRangeException(nameof(cursor));
            if (cursor == count) return [];
            var result = new AutoEvent[count - cursor];
            var node = tail;
            for (int i = count - 1; i >= Math.Max(cursor, prefixCount); i--)
            {
                result[i - cursor] = node.Value;
                node = node.Previous;
            }
            if (prefixCount > cursor) events.AsSpan(cursor, prefixCount - cursor).CopyTo(result);
            return result;
        }
        public AutoEvent[] Recent() => Since(Math.Max(0, count - 256));

        private void OwnEvents(int required)
        {
            if (!shared && required <= events.Length) return;
            int capacity = required <= events.Length ? events.Length : Math.Max(required, Math.Max(4, events.Length * 2));
            var copy = new AutoEvent[capacity];
            Array.Copy(events, copy, count);
            events = copy;
            shared = false;
        }

        private void Add(AutoEvent item)
        {
            if (fork)
            {
                tail = new EventTail(item, tail);
                count++;
                return;
            }
            // Siblings only read the prefix they inherited. One branch can extend it in place.
            if (shared && count < events.Length && Interlocked.CompareExchange(ref events[count], item, null) == null)
            {
                count++;
                return;
            }
            OwnEvents(count + 1);
            events[count++] = item;
        }

        public void SeedHistory(IEnumerable<AutoEvent> history, int currentTurn)
        {
            if (history == null) return;
            if (shared) events = [];
            else Array.Clear(events, 0, count);
            shared = false;
            count = 0;
            fork = false;
            tail = null;
            foreach (var ev in history.TakeLast(256))
            {
                if (ev == null || ev.EventType is < 1 or > AutoCardBurnedEventType) continue;
                var delta = new float[6];
                for (int i = 0; i < Math.Min(delta.Length, ev.Delta6?.Length ?? 0); i++)
                    if (float.IsFinite(ev.Delta6[i])) delta[i] = Math.Clamp(ev.Delta6[i], -50, 50);
                string source = AutoLiveCardId(ev.SourceCardId);
                string target = AutoLiveCardId(ev.TargetCardId);
                int side = Math.Clamp(ev.TargetSide, 0, 6);
                if (!ev.IsOwn)
                {
                    if (ev.EventType is AutoChoose + 1 or AutoTrade + 1 or AutoPrepare + 1)
                        (source, target, side) = ("", "", 0);
                    else if (ev.EventType == AutoPlay + 1 && TryCard(source)?.IsSecret == true)
                        source = "UNKNOWN_SECRET";
                }
                Add(ev with { Turn = Math.Max(0, ev.Turn), TurnStep = Math.Clamp(ev.TurnStep, 0, int.MaxValue - 256),
                    SourceCardId = source, TargetCardId = target, TargetSide = side, Delta6 = delta });
            }
            turn = currentTurn;
            int turnCount = 0;
            int maxStep = 0;
            foreach (var ev in events.AsSpan(0, this.count))
            {
                if (ev.Turn != currentTurn) continue;
                turnCount++;
                maxStep = Math.Max(maxStep, ev.TurnStep);
            }
            TurnStep = Math.Max(turnCount, maxStep);
        }

        public AutoEvent[] FromOtherSeat()
        {
            var result = All();
            for (int i = 0; i < count; i++)
            {
                var ev = result[i];
                bool hide = ev.IsOwn && ev.EventType is AutoChoose + 1 or AutoTrade + 1 or AutoPrepare + 1;
                bool publicBurn = ev.EventType == AutoCardBurnedEventType;
                string source = publicBurn ? ev.SourceCardId : hide ? "" : ev.IsOwn && ev.EventType == AutoPlay + 1 && TryCard(ev.SourceCardId)?.IsSecret == true
                    ? "UNKNOWN_SECRET" : ev.SourceCardId;
                int side = publicBurn ? ev.TargetSide switch { 1 => 2, 2 => 1, _ => ev.TargetSide }
                    : hide ? 0 : ev.TargetSide switch { 1 => 2, 2 => 1, 3 => 4, 4 => 3, _ => ev.TargetSide };
                result[i] = ev with
                {
                    IsOwn = !ev.IsOwn, SourceCardId = source, TargetCardId = publicBurn || !hide ? ev.TargetCardId : "", TargetSide = side,
                    Delta6 = [0, ev.Delta6[2], ev.Delta6[1], ev.Delta6[4], ev.Delta6[3], 0], Effects = null
                };
            }
            return result;
        }

        public double RecentPlayFrequency(int currentTurn, bool isOwn)
        {
            int plays = 0, firstTurn = Math.Max(1, currentTurn - 2);
            int length = fork ? prefixCount : count;
            foreach (var ev in events.AsSpan(0, length))
                if (Matches(ev) && ++plays == 10) return 2.0;
            for (var node = tail; node != null; node = node.Previous)
                if (Matches(node.Value) && ++plays == 10) return 2.0;
            return plays / 5.0;

            bool Matches(AutoEvent ev) => ev.EventType == AutoPlay + 1 &&
                ev.IsOwn == isOwn && ev.Turn >= firstTurn && ev.Turn < currentTurn;
        }

        public AutoEventLog CloneForSampledReply(AutoEventLog other)
        {
            // The real replier's private plays and choices do not belong to a sampled world.
            var clone = Clone();
            var originals = All();
            var observations = other.fork ? other.All() : other.events;
            clone.events = originals;
            clone.prefixCount = count;
            clone.tail = null;
            for (int i = 0; i < count; i++)
            {
                var ev = originals[i];
                if (!ev.IsOwn || ev.EventType is AutoStartOfGameEventType or AutoCardBurnedEventType) continue;
                var visible = observations[i];
                originals[i] = ev with
                {
                    SourceCardId = visible.SourceCardId,
                    TargetCardId = visible.TargetCardId,
                    TargetSide = visible.TargetSide == 0 ? 0 : ev.TargetSide
                };
            }
            return clone;
        }

        public void StartTurn(Game game)
        {
            if (game.Step == Step.BEGIN_MULLIGAN || game.State == State.COMPLETE || turn == game.Turn) return;
            SyncBurned(game, turn);
            turn = game.Turn;
            TurnStep = 0;
            SyncBurned(game, turn);
        }

        public void AddStartOfGame(int controllerId, string cardId, int order) =>
            Add(new AutoEvent(0, Math.Clamp(order, 0, 15), AutoStartOfGameEventType,
                controllerId == seat, cardId ?? "", "", 0, new float[6]));

        public PendingEvent Before(Game game, PlayerTask task)
        {
            if (game.Step == Step.BEGIN_MULLIGAN) return default;
            StartTurn(game);
            int type = AutoActionType(task.PlayerTaskType);
            bool isOwn = task.Controller.PlayerId == seat;
            string src = "", dst = "";
            int side = 0;
            if (!isOwn && type == AutoPlay && task.Source?.Card.IsSecret == true)
                src = "UNKNOWN_SECRET";
            else if (isOwn || type is not (AutoTrade or AutoChoose or AutoPrepare))
            {
                var (source, target) = AutoEntities(task, type);
                src = isOwn || type == AutoPlay || IsPublic(source) ? AutoCardId(source) : "";
                dst = isOwn || IsPublic(target) ? AutoCardId(target) : "";
                side = target switch
                {
                    null => 0,
                    Hero => target.Controller.PlayerId == seat ? 1 : 2,
                    _ when target.Zone?.Type == Zone.PLAY => target.Controller.PlayerId == seat ? 3 : 4,
                    _ when type == AutoChoose || target.Zone?.Type == Zone.HAND => 5,
                    _ => 6
                };
            }
            return new PendingEvent(game.Turn, TurnStep + 1, type + 1, isOwn, src, dst, side,
                AutoStats.Read(Seat(game, seat)));

            static bool IsPublic(IPlayable card) => card is not null and not Unknown &&
                (card is Hero or HeroPower or Weapon || card.Zone?.Type == Zone.PLAY);
        }

        public void After(Game game, PendingEvent? action, bool effects = false)
        {
            if (action is { EventType: not 0 } pending)
            {
                var before = pending.Before;
                var after = AutoStats.Read(Seat(game, seat));
                Add(new AutoEvent(pending.Turn, pending.Step, pending.EventType, pending.IsOwn,
                    pending.Source, pending.Target, pending.Side,
                    [Delta(before.Mana, after.Mana), Delta(after.OwnHp, before.OwnHp),
                        Delta(after.EnemyHp, before.EnemyHp), Delta(after.OwnBoard, before.OwnBoard, 5),
                        Delta(after.EnemyBoard, before.EnemyBoard, 5), Delta(after.Hand, before.Hand, 5)],
                    effects ? AutoStats.Effects(Seat(game, seat), before, after,
                        pending.EventType == 6) : null));
                TurnStep++;
            }
            SyncBurned(game, turn);
            StartTurn(game);
        }

        public void MarkHistorySynchronized(Game game) => burnedHistoryCursor = game?.HistoryFacts.Count ?? 0;

        private void SyncBurned(Game game, int? throughTurn = null)
        {
            if (game?.HistoryFacts == null) return;
            int ownControllerId = Seat(game, seat).Id;
            var history = game.HistoryFacts;
            int count = history.Count;
            int cursor = Math.Clamp(burnedHistoryCursor, 0, count);
            int i = cursor;
            for (; i < count; i++)
            {
                var fact = history.RecordAt(i + 1L);
                if (throughTurn.HasValue && fact.Turn > throughTurn.Value) break;
                if (fact is not CardBurnedFact burn) continue;
                IPlayable card = ReadEntity(game, burn.CardId);
                string burnedCard = AutoCardId(card);
                if (!string.IsNullOrEmpty(burnedCard))
                {
                    IPlayable cause = burn.SourceId > 0 ? ReadEntity(game, burn.SourceId) : null;
                    string causeCard = cause is not null and not Unknown &&
                        (cause.Controller?.PlayerId == seat || cause.Zone?.Type is Zone.PLAY or Zone.GRAVEYARD or Zone.SETASIDE)
                        ? AutoCardId(cause) : "";
                    bool isOwn = burn.ControllerId == ownControllerId;
                    int side = isOwn ? 1 : 2;
                    TurnStep = Math.Min(15, TurnStep + 1);
                    Add(new AutoEvent(Math.Max(0, burn.Turn), Math.Clamp(TurnStep, 0, 15), AutoCardBurnedEventType,
                        isOwn, burnedCard, causeCard, side, new float[6]));
                }
            }
            burnedHistoryCursor = i;
        }

        internal readonly record struct PendingEvent(int Turn, int Step, int EventType, bool IsOwn,
            string Source, string Target, int Side, AutoStats Before);

        private static float Delta(double left, double right, double scale = 10) =>
            (float)Math.Clamp((left - right) / scale, -50.0, 50.0);
    }

    private static float AutoScaled(double value, double scale = 10) => (float)(Math.Clamp(value, -100, 100) / scale);
    private static int AutoJsonHp(long value) => (int)Math.Clamp(value, -10000, 10000);

    internal readonly record struct AutoStats(int Mana, long OwnHp, long EnemyHp, int OwnBoard, int EnemyBoard,
        int Hand, long OwnAttack, long EnemyAttack, long OwnBoardHp, long EnemyBoardHp, int EnemyHand,
        int EnemyMana, int Turn)
    {
        public static AutoStats Read(Controller own)
        {
            var enemy = own.Opponent;
            return new AutoStats(own.RemainingMana, (long)own.Hero.Health + own.Hero.Armor, (long)enemy.Hero.Health + enemy.Hero.Armor,
                own.BoardZone.Count, enemy.BoardZone.Count, own.HandZone.Count,
                Attack(own), Attack(enemy), Health(own), Health(enemy), enemy.HandZone.Count,
                enemy.RemainingMana, own.Game.Turn);

            static long Attack(Controller ctrl)
            {
                long total = 0;
                foreach (var minion in ctrl.BoardZone.GetSpan())
                    if (!minion.IsDead && !minion.Untouchable) total += Math.Max(0, minion.AttackDamage);
                return total;
            }

            static long Health(Controller ctrl)
            {
                long total = 0;
                foreach (var minion in ctrl.BoardZone.GetSpan())
                    if (!minion.IsDead && !minion.Untouchable) total += Math.Max(0, minion.Health);
                return total;
            }
        }

        // What an action did, as training labels (AutoEvent.Effects). Entries 1-5 follow Delta6. Entries 0 and 11 are the mana
        // the own seat and the enemy have left, the rest are changes: 1/2 own/enemy hero health + armor, 3/4 own/enemy board
        // minions, 5 own hand, 6/7 own/enemy minion attack, 8/9 own/enemy minion health, 10 enemy hand. Dormant minions count as
        // minions but have no attack or health until they wake. The card a player draws by itself at the start of a turn is no
        // hand change. The end-turn action reads mana before its end-of-turn effects. Tenths; cards in fifths.
        public static float[] Effects(Controller own, in AutoStats before, in AutoStats after, bool endTurn)
        {
            var mana = endTurn ? before : after;
            return [Scale(mana.Mana, 10), Scale(after.OwnHp - before.OwnHp, 10), Scale(after.EnemyHp - before.EnemyHp, 10),
                Scale(after.OwnBoard - before.OwnBoard, 5), Scale(after.EnemyBoard - before.EnemyBoard, 5),
                Scale(after.Hand - before.Hand - TurnDraws(own, before.Turn), 5),
                Scale(after.OwnAttack - before.OwnAttack, 10), Scale(after.EnemyAttack - before.EnemyAttack, 10),
                Scale(after.OwnBoardHp - before.OwnBoardHp, 10), Scale(after.EnemyBoardHp - before.EnemyBoardHp, 10),
                Scale(after.EnemyHand - before.EnemyHand - TurnDraws(own.Opponent, before.Turn), 5),
                Scale(mana.EnemyMana, 10)];

            static float Scale(double value, double scale) => (float)Math.Clamp(value / scale, -10.0, 10.0);
        }

        // Turns begun since then whose automatic draw reached the player's hand (even if that card then split or was cast and
        // replaced), not one that was burnt or did not happen. Some cards end the turn and play another one: up to one per turn.
        private static int TurnDraws(Controller player, int since)
        {
            int draws = 0;
            var history = player.Game.HistoryFacts.Query;
            for (int turn = since + 1; turn <= player.Game.Turn; turn++)
                if (history.HandEntries(new HistoryWindow(turn)).Any(entry => entry.ControllerId == player.Id
                    && entry.EntryKind == HistoryHandEntryKind.TurnStartDraw)) draws++;
            return draws;
        }
    }

    private sealed record AutoStep(int Seat, int Turn, int EventCursor, AutoState State, AutoAction[] Actions,
        int ChosenIdx, double[] SoftProbs, int OwnHp, int OppHp, string[] OppHandIds = null, CountAtom[] OppDeckCounts = null,
        double? OldLogProb = null, double? OldValueProb = null, double? PbrsEotValue = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double[] SearchQ = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] int[] SearchVisits = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? RootValueLogit = null);
    private sealed record AutoOpening(int Seat, AutoState State);
    private sealed record AutoEot(int Seat, int Turn, int EventCursor, AutoState State, int OwnHp, int OppHp);
    private sealed record AutoSiblingCand(AutoState EotState, AutoEvent[] DeltaEvents, double SearchQ, double VLogit,
        bool IsTerminal, double? TerminalOutcome,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherH = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherV63Static = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherV63Deep = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string PlanKey = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherV63Minimax = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherV63ReplyRaw = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherNeuralReply = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? TeacherV5Rollout = null);
    private sealed record AutoSiblingGroup(int Seat, int Turn, int RootEventCursor, AutoState RootState,
        AutoSiblingCand[] Candidates,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] double? GroupWeight = null);
    private sealed record AutoGame(int Seed, int Seat, string Primary, string Opponent, int Winner, int Turns,
        AutoOpening[] Turn0Samples, AutoEot[] EotSamples, AutoStep[] Steps, AutoEvent[] EventsSeat1, AutoEvent[] EventsSeat2,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] AutoSiblingGroup[] SiblingGroups = null,
        int TurnsSeat1 = 0, int TurnsSeat2 = 0, int MissedFreeDamageSeat1 = 0, int MissedFreeDamageSeat2 = 0);
    private sealed record AutoRolloutGame(int Seed, int Seat, int GroupId, string Primary, string Opponent, int Winner,
        int Turns, AutoOpening[] Turn0Samples, AutoEot[] EotSamples, AutoStep[] Steps, AutoEvent[] EventsSeat1, AutoEvent[] EventsSeat2,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] AutoSiblingGroup[] SiblingGroups = null,
        int TurnsSeat1 = 0, int TurnsSeat2 = 0, int? MissedFreeDamageSeat1 = null, int? MissedFreeDamageSeat2 = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] AutoReplay Replay = null,
        // Rule outcome labels of every recorded step, written while sampling (rollout option outcomes=1); the same
        // labels `autostone-replay outcomes=` writes after replaying the game.
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] AutoOutcome[] Outcomes = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] bool? CompactEvents = null);

    /// <summary>A decision point as the policy encoded it, handed to the trace so it is not encoded twice.</summary>
    private sealed record AutoRootEncoding(AutoState State, Dictionary<int, int> Pointers, AutoAction[] Actions);

    private static void AutoCheckReuse(AutoRootEncoding root, AutoState state, Dictionary<int, int> pointers, AutoAction[] actions)
    {
        string a = JsonSerializer.Serialize(root.State, AutoJson), b = JsonSerializer.Serialize(state, AutoJson);
        if (a != b) throw new InvalidOperationException("Reused root state differs: " + FirstDifference(a, b));
        if (!root.Actions.SequenceEqual(actions)) throw new InvalidOperationException("Reused root actions differ.");
        if (root.Pointers.Count != pointers.Count || root.Pointers.Any(p => pointers.GetValueOrDefault(p.Key, -1) != p.Value))
            throw new InvalidOperationException("Reused root pointers differ.");
    }

    private static AutoOutcome[] RolloutOutcomes(AutoMatchTrace trace)
    {
        if (trace.Outcomes == null) return null;
        // Learnable-mulligan steps (keep / replace per card) do not go through BeforeTask and stay null; they get no
        // rule loss anyway.
        var labels = trace.Outcomes.Outcomes;
        if (labels.Count > trace.Steps.Count)
            throw new InvalidOperationException($"outcome labels for {labels.Count} of {trace.Steps.Count} steps");
        while (labels.Count < trace.Steps.Count) labels.Add(null);
        return labels.ToArray();
    }

    private sealed class AutoMatchTrace(int seed, ImportedDeck deck1, ImportedDeck deck2, BrainOptions brain,
        bool captureOpening, bool privileged, UniStoneEnsemble pbrs = null)
    {
        public bool UsesHandTokens { get; init; }
        public bool MeasureMissedDamage { get; init; } = true;
        public bool HandLabels { get; init; }
        /// <summary>Placement rule of the recorded seats' action lists (see AutoFixedPlacements); replays reuse it.</summary>
        public int PlacementRule { get; init; }
        public AutoReplayRecorder Replay { get; init; }
        public AutoOutcomeRecorder Outcomes { get; init; }
        public readonly OpeningSlots OpeningInfo = new();

        // Public input for any seat, exactly as BeforeTask records it. Used by hidden-information audits.
        public AutoState EncodePublic(Game game, Controller ctrl)
        {
            var facts = Facts(game, ctrl);
            var played = AutoPublicPlays(game, ctrl);
            using var scope = AutoHandSourceStats.Record();
            return EncodeAutoState(game, ctrl, facts, played, Temporal(game, ctrl, facts, played),
                logs[ctrl.PlayerId].TurnStep, out _, handTokens: true, opening: OpeningInfo);
        }
        private readonly ImportedDeck[] decks = [null, deck1, deck2];
        private readonly AutoEventLog[] logs = [null, new(1), new(2)];
        private readonly OwnDeckLedger[] ledgers = new OwnDeckLedger[3];
        private readonly AutoStats[] previous = new AutoStats[3], turnStart = new AutoStats[3];
        private readonly int[] seenTurn = new int[3];
        private readonly Dictionary<int, int> handEntered = [];
        private readonly HashSet<int> mulliganKept = [];
        private readonly AutoEventLog.PendingEvent[] pending = new AutoEventLog.PendingEvent[3];
        private bool opened;
        private bool capturedStartOfGame;
        private (int ControllerId, string CardId)[] startOfGameTriggers = [];
        private int pendingEotSeat;
        private int pbrsIndex = -1;
        private (PlayerTask[] Options, double LogProb, double ValueProb, AutoSearchResult Search, AutoRootEncoding Root)? policyStats;
        // AUTOSTONE_REUSE_CHECK=1: encode again in BeforeTask and require the reused root encoding to be identical.
        private static readonly bool ReuseCheck = Environment.GetEnvironmentVariable("AUTOSTONE_REUSE_CHECK") == "1";
        // AUTOSTONE_NO_REUSE=1: always encode again (the pre-reuse behaviour), for A/B timing.
        private static readonly bool NoReuse = Environment.GetEnvironmentVariable("AUTOSTONE_NO_REUSE") == "1";
        private IReadOnlyList<KeyValuePair<BotAction, double>> candidates;

        public List<AutoStep> Steps { get; } = [];
        public List<AutoEot> EotSamples { get; } = [];
        /// <summary>Keep the position after END_TURN also when the decisions are not recorded.</summary>
        public bool KeepEot { get; set; }
        private List<AutoSiblingGroup> siblingGroups;
        public IReadOnlyList<AutoSiblingGroup> SiblingGroups => siblingGroups is null ? Array.Empty<AutoSiblingGroup>() : siblingGroups;
        public int TurnsSeat1 { get; private set; }
        public int TurnsSeat2 { get; private set; }
        public int MissedFreeDamageSeat1 { get; private set; }
        public int MissedFreeDamageSeat2 { get; private set; }
        public void AddSiblingGroup(AutoSiblingGroup group) => (siblingGroups ??= []).Add(group);

        public void BeforeEndTurn(Game game, List<PlayerTask> tasks, PlayerTask task)
        {
            if (task.PlayerTaskType != PlayerTaskType.END_TURN) return;
            int seat = game.CurrentPlayer.PlayerId;
            if (seat == 1) TurnsSeat1++; else if (seat == 2) TurnsSeat2++;
            if (!MeasureMissedDamage) return; // Skip diagnostic clones only. Keep the turn counters.
            if (game.CurrentPlayer.Opponent.SecretZone.Count != 0 ||
                !tasks.Any(candidate => candidate.PlayerTaskType is PlayerTaskType.HERO_ATTACK or PlayerTaskType.MINION_ATTACK or PlayerTaskType.HERO_POWER)) return;
            bool missed = false;
            foreach (var candidate in tasks)
            {
                if (candidate.PlayerTaskType is not (PlayerTaskType.HERO_ATTACK or PlayerTaskType.MINION_ATTACK or PlayerTaskType.HERO_POWER)) continue;
                try
                {
                    var after = game.CloneExact();
                    var cloneTask = after.CurrentPlayer.Options().FirstOrDefault(option =>
                        BotAction.From(option).Equals(BotAction.From(candidate)));
                    if (cloneTask == null) continue;
                    Apply(after, cloneTask);
                    if (IsStrictlyDominatingEnemyDamage(game, after, seat, cloneTask.PlayerTaskType,
                        game.CurrentPlayer.Opponent.SecretZone.Count > 0, out _)) { missed = true; break; }
                }
                catch (Exception error) when (error is not OutOfMemoryException) { }
            }
            if (!missed) return;
            if (seat == 1) MissedFreeDamageSeat1++; else if (seat == 2) MissedFreeDamageSeat2++;
        }
        public AutoOpening[] Openings { get; private set; } = [];
        public AutoEventLog Log(int seat) => logs[seat];
        public OwnDeckLedger Ledger(int seat) => ledgers[seat];
        public string DeckLabel(int seat) => decks[seat]?.Label;
        public BrainOptions Brain => brain;

        public static AutoMatchTrace ForTruncatedRollout(Game branch, int seed, int ownSeat,
            AutoEventLog ownLog, AutoEventLog oppLog, BrainOptions brain)
        {
            var trace = new AutoMatchTrace(seed, null, null, brain, captureOpening: false, privileged: false)
            {
                opened = true, capturedStartOfGame = true
            };
            trace.logs[ownSeat] = ownLog.Clone();
            if (oppLog != null) trace.logs[3 - ownSeat] = oppLog.Clone();
            else trace.logs[3 - ownSeat].SeedHistory(ownLog.FromOtherSeat(), branch.Turn);
            return trace;
        }

        public AutoMatchTrace ForkReplay(bool preserveInputs = false)
        {
            var copy = new AutoMatchTrace(seed, decks[1], decks[2], brain, false, false)
            {
                opened = opened, capturedStartOfGame = capturedStartOfGame, startOfGameTriggers = startOfGameTriggers,
                UsesHandTokens = preserveInputs && UsesHandTokens, PlacementRule = preserveInputs ? PlacementRule : 0
            };
            for (int seat = 1; seat <= 2; seat++) copy.logs[seat] = logs[seat].Clone();
            ledgers.CopyTo(copy.ledgers, 0);
            previous.CopyTo(copy.previous, 0);
            turnStart.CopyTo(copy.turnStart, 0);
            seenTurn.CopyTo(copy.seenTurn, 0);
            foreach (var pair in handEntered) copy.handEntered.Add(pair.Key, pair.Value);
            copy.mulliganKept.UnionWith(mulliganKept);
            foreach (var pair in OpeningInfo.Origin) copy.OpeningInfo.Origin.Add(pair.Key, pair.Value);
            return copy;
        }

        public void BeforeDecision(Game game)
        {
            if (!opened) OpeningInfo.Observe(game);
            if (game.Step == Step.BEGIN_MULLIGAN)
            {
                if (!capturedStartOfGame)
                {
                    capturedStartOfGame = true;
                    startOfGameTriggers = game.IdEntityDic.Values
                        .Where(e => e is not Unknown && e[StartOfGameRules.Pending] == 1 &&
                            !string.IsNullOrEmpty(e.Card?.Id))
                        .OrderBy(e => e.Controller == game.FirstPlayer ? 0 : 1).ThenBy(e => e.Id)
                        .Select(e => (e.Controller.PlayerId, e.Card.Id)).ToArray();
                }
                return;
            }
            if (!opened)
                for (int i = 0; i < startOfGameTriggers.Length; i++)
                {
                    var (controllerId, cardId) = startOfGameTriggers[i];
                    logs[1].AddStartOfGame(controllerId, cardId, i);
                    logs[2].AddStartOfGame(controllerId, cardId, i);
                }
            int actor = game.CurrentPlayer.PlayerId;
            for (int seat = 1; seat <= 2; seat++)
            {
                logs[seat].StartTurn(game);
                var ctrl = Seat(game, seat);
                foreach (var card in ctrl.HandZone)
                {
                    handEntered.TryAdd(card.Id, opened ? game.Turn : 0);
                    if (!opened) mulliganKept.Add(card.Id);
                }
                // Update on every action boundary so future own samples include cards drawn and played between turns.
                ledgers[seat] = OwnDeckLedger.Observe(game, ctrl, ledgers[seat]);
            }
            if (seenTurn[actor] != game.Turn || !opened)
            {
                var current = AutoStats.Read(Seat(game, actor));
                previous[actor] = seenTurn[actor] == 0 ? current : turnStart[actor];
                turnStart[actor] = current;
                seenTurn[actor] = game.Turn;
            }
            if (opened) return;
            opened = true;
            if (captureOpening) Openings = [Opening(game, 1), Opening(game, 2)];
        }

        private AutoOpening Opening(Game game, int seat)
        {
            var ctrl = Seat(game, seat);
            var enemy = ctrl.Opponent;
            var hand = ctrl.HandZone.Where(c => c is not Unknown).Select(c => (c.Card.Id, c.Cost)).ToArray();
            var deck = ledgers[seat].Sample(game, ctrl, Salt(seed, seat, 0));
            var sample = MetaSearchEnsemble.BuildTurn0MetaSample(seat, decks[seat].Label, decks[3 - seat].Label,
                game.FirstPlayer != ctrl, ctrl.BaseClass, enemy.BaseClass, hand, deck, enemy.HandZone.Count, enemy.DeckZone.Count);
            return new AutoOpening(seat, AutoTurn0State(sample, ctrl.BaseClass, enemy.BaseClass, ctrl.Hero.Card.Id, enemy.Hero.Card.Id));
        }

        public FairFacts Facts(Game game, Controller ctrl)
        {
            int seat = ctrl.PlayerId;
            return new FairFacts(game, ctrl, ctrl.Opponent.SecretZone.Count(c => c.IsSecret),
                // Before the first post-mulligan decision there is no ledger yet (learnable mulligan reads the facts then).
                (ledgers[seat] ?? OwnDeckLedger.Observe(game, ctrl, null)).Sample(game, ctrl, Salt(seed, seat, game.Turn)),
                hideOpponentHand: true);
        }

        public double[] TemporalBase(Game game, Controller ctrl, string[] played) =>
            ComputeTemporalBase(game, ctrl, ctrl.Opponent, handEntered, mulliganKept, played, brain);

        public double[] Temporal(Game game, Controller ctrl, FairFacts facts, string[] played,
            AutoTemporalHistory? history = null)
        {
            var temporal = new double[12];
            Temporal(temporal, game, ctrl, facts, played, history);
            return temporal;
        }

        public void Temporal(Span<double> temporal, Game game, Controller ctrl, FairFacts facts, string[] played,
            AutoTemporalHistory? history = null)
        {
            var prior = seenTurn[ctrl.PlayerId] == 0 ? AutoStats.Read(ctrl) : previous[ctrl.PlayerId];
            ComputeTemporalBase(temporal, game, ctrl, ctrl.Opponent, handEntered, mulliganKept, played, brain, history);
            WithActionTemporal(temporal, facts, prior.OwnHp, prior.EnemyHp, prior.OwnAttack, prior.EnemyAttack);
        }

        public void Candidates(IReadOnlyList<KeyValuePair<BotAction, double>> value) => candidates = value;
        public void PolicyStats(PlayerTask[] options, double logProb, double valueProb, AutoSearchResult search,
            AutoRootEncoding root = null) =>
            policyStats = (options, logProb, valueProb, search, root);

        public void AddMulliganStep(Game game, Controller ctrl, AutoState state, AutoAction[] actions, int chosen,
            double? logProb, double? valueProb)
        {
            int seat = ctrl.PlayerId;
            var stats = AutoStats.Read(ctrl);
            lock (Steps)
                Steps.Add(new AutoStep(seat, game.Turn, logs[seat].Count, state, actions, chosen,
                    chosen == 0 ? [1.0, 0.0] : [0.0, 1.0], AutoJsonHp(stats.OwnHp), AutoJsonHp(stats.EnemyHp),
                    (privileged || HandLabels) ? ctrl.Opponent.HandZone.Select(AutoCardId).ToArray() : null,
                    privileged ? AutoCounts(ctrl.Opponent.DeckZone.Select(AutoCardId)) : null, logProb, valueProb));
        }

        public void BeforeTask(Game game, List<PlayerTask> legal, PlayerTask task, bool record)
        {
            Replay?.Record(legal, task);
            if (game.Step == Step.BEGIN_MULLIGAN) return;
            for (int seat = 1; seat <= 2; seat++) pending[seat] = logs[seat].Before(game, task);
            if (record)
            {
                var ctrl = task.Controller;
                int actor = ctrl.PlayerId;
                // The policy already encoded this exact state for these options (EvaluateRoot): reuse it.
                var root = NoReuse ? null : policyStats?.Root;
                var facts = root != null && !ReuseCheck ? null : Facts(game, ctrl);
                var options = policyStats?.Options ?? AutoFilterActions(legal, facts, ctrl.Choice != null, PlacementRule);
                int chosen = Array.IndexOf(options, task);
                if (chosen < 0)
                {
                    var move = BotAction.From(task);
                    chosen = Array.FindIndex(options, candidate => move.Equals(BotAction.From(candidate)));
                    if (chosen < 0)
                    {
                        chosen = options.Length;
                        options = [.. options, task];
                        root = null;
                    }
                }
                AutoState state;
                Dictionary<int, int> pointers;
                AutoAction[] actions;
                if (root != null && !ReuseCheck)
                    (state, pointers, actions) = (root.State, root.Pointers, root.Actions);
                else
                {
                    facts ??= Facts(game, ctrl);
                    var played = AutoPublicPlays(game, ctrl);
                    using (AutoHandSourceStats.Record())
                        state = EncodeAutoState(game, ctrl, facts, played, Temporal(game, ctrl, facts, played),
                            logs[actor].TurnStep, out pointers, handTokens: UsesHandTokens, opening: OpeningInfo);
                    var described = DescribeAutoActions(options, pointers);
                    actions = described;
                    if (root != null) AutoCheckReuse(root, state, pointers, actions);
                }
                var stats = AutoStats.Read(ctrl);
                var soft = AutoSoftProbs(options, candidates, chosen);
                Steps.Add(new AutoStep(actor, game.Turn, logs[actor].Count, state, actions, chosen, soft, AutoJsonHp(stats.OwnHp),
                    AutoJsonHp(stats.EnemyHp), (privileged || HandLabels) ? ctrl.Opponent.HandZone.Select(AutoCardId).ToArray() : null,
                    privileged ? AutoCounts(ctrl.Opponent.DeckZone.Select(AutoCardId)) : null,
                    policyStats?.LogProb, policyStats?.ValueProb, SearchQ: policyStats?.Search?.Q,
                    SearchVisits: policyStats?.Search?.Visits, RootValueLogit: policyStats?.Search?.RootValue));
                Outcomes?.BeforeTask(game, ctrl, task, pointers, Steps.Count - 1);
                if (task.PlayerTaskType == PlayerTaskType.END_TURN)
                {
                    pendingEotSeat = actor;
                    if (pbrs != null) pbrsIndex = Steps.Count - 1;
                }
            }
            else if (KeepEot && task.PlayerTaskType == PlayerTaskType.END_TURN) pendingEotSeat = task.Controller.PlayerId;
            candidates = null;
            policyStats = null;
        }

        public void AfterTask(Game game)
        {
            Outcomes?.AfterTask(game);
            for (int seat = 1; seat <= 2; seat++)
            {
                logs[seat].After(game, pending[seat], effects: true);
                if (seat == pendingEotSeat && game.State != State.COMPLETE)
                {
                    var ending = Seat(game, seat);
                    var eotFacts = Facts(game, ending);
                    var played = AutoPublicPlays(game, ending);
                    AutoState state;
                    using (AutoHandSourceStats.Record())
                        state = EncodeAutoState(game, ending, eotFacts, played, Temporal(game, ending, eotFacts, played),
                            logs[seat].TurnStep, out _, handTokens: UsesHandTokens, opening: OpeningInfo);
                    var stats = AutoStats.Read(ending);
                    EotSamples.Add(new AutoEot(seat, game.Turn, logs[seat].Count, state, AutoJsonHp(stats.OwnHp), AutoJsonHp(stats.EnemyHp)));
                }
                pending[seat] = default;
            }
            pendingEotSeat = 0;
            if (pbrsIndex < 0) return;
            var step = Steps[pbrsIndex];
            var ctrl = Seat(game, step.Seat);
            var facts = Facts(game, ctrl);
            double value = pbrs.FastPredict(facts.Own, facts.Opponent, facts.Turn, facts.OwnDeckKnowledge, facts.Own.Hand,
                AutoPublicPlays(game, ctrl));
            Steps[pbrsIndex] = step with { PbrsEotValue = value };
            pbrsIndex = -1;
        }
    }

    private static double[] AutoSoftProbs(PlayerTask[] legal, IReadOnlyList<KeyValuePair<BotAction, double>> candidates,
        int chosenIdx)
    {
        if (candidates is not { Count: > 0 }) return null;
        var scores = new Dictionary<BotAction, double>();
        foreach (var (action, score) in candidates)
            if (action != null && double.IsFinite(score) && score > scores.GetValueOrDefault(action, double.NegativeInfinity))
                scores[action] = score;
        var logits = Array.ConvertAll(legal, task => scores.GetValueOrDefault(BotAction.From(task), double.NegativeInfinity));
        double max = logits.Max();
        if (!double.IsFinite(max)) return null;
        var weights = Array.ConvertAll(logits, score => Math.Exp((score - max) / 25.0));
        if (Array.IndexOf(weights, weights.Max()) != chosenIdx) return null;
        double total = weights.Sum();
        for (int i = 0; i < weights.Length; i++) weights[i] /= total;
        return weights;
    }

    internal static double BlendReplyProbs(IReadOnlyList<double> probs, double beta)
    {
        if (probs.Count == 1) return probs[0];
        return (1 - beta) * probs.Average() + beta * probs.Min();
    }

    private const string DefaultV63UniStone =
        "runs/v63-unistone-g4/unistone-s0.json|runs/v63-unistone-g4/unistone-s1.json|runs/v63-unistone-g4/unistone-s2.json";

    private readonly record struct AutoSearchOptions(int RolloutK, double RolloutTemp, int ReplyTop, int ReplyWorlds,
        string SearchMode, int GumbelM, double? GumbelScale, double GumbelCVisit, double GumbelCScale, bool PlanReuse, int LethalK,
        string QAgg = "max", string ReplyMode = "neural", int ReplyNodes = 48, double ReplyBeta = 0.25,
        double ReplyBlend = 1.0, bool ReplyUpdateQ = false, string ReplyGate = "always",
        string QNorm = "none", double QNormEps = 0.01, string EotEval = "neural",
        string V63UniStone = DefaultV63UniStone, double V63HMix = 0.35, double V63NnScale = 55.0, double V63TfBlend = 0.85,
        double EotHLambda = 0.0, string SiblingLog = "off", string SiblingTeacher = "none", double DeltaVBeta = 0.0,
        int TruncPlies = 2, int TruncWorlds = 8, int TruncRolloutK = 1, double TruncTemp = 0.0,
        int TruncLethalK = 0, string TruncOpp = "self", string TruncOppBudget = "trunc_fast", double TruncMargin = 0.0,
        bool TwoLayer = false, bool RootDedupePos = false, bool AntiOptimism = false, bool IntentSearch = false,
        bool PlanEval = false, bool ThreatEval = false, bool DefenseFallback = false, string DeckPlans = "",
        string ExplainLog = "", double PlanScale = 0.40,
        bool ExactLethal = false, bool TrailingHp = false, bool BlunderGuards = false,
        string ClockMode = "off", double ClockLambda = 0, bool ClockDisableDeckSetup = false,
        int BeamW = 8, int BeamBoostW = 12, int BeamBranch = 4, int BeamTopK = 8, int EvWorlds = 12,
        int EvRerankTop = 0, bool EvRerankRollout = false, string EvPick = "argmax", double EvPickTemp = 0.02,
        bool EndTurnCompletion = false, int ChoiceCoverMax = 4, double EvPriorLambda = 0.0, string EvDiagLog = "", bool SearchFixes = false,
        bool DeterministicSearch = false, int PlacementRule = 0, string QuestKeep = "all", string MullMode = "value",
        bool MullRecord = false,
        // Lines tried inside the turn, 0 = off (first moves only, as before). Lethal turns keep the old way.
        int TurnSearch = 0, double TurnPrior = 0.02, double TurnMinP = 0.02, double TurnMargin = 0.10, int TurnWorlds = 3, int TurnFinal = 8, bool TurnHalving = false, int TurnAfter = 1,
        // Extra lines at the end of turn_search: the best lines again with a card or hero power before the attacks that preceded it. 0 = off.
        int TurnSwap = 0,
        // Share of the policy penalty by how sure the difference to the policy's own line is (0 = always all of it, as before):
        // full only when at least EvPriorSame things differ at the end; full only when the mean difference over the worlds is under EvPriorSure errors.
        int EvPriorSame = 0, double EvPriorSure = 0,
        // Above 0 the policy penalty is a curve instead of EvPriorLambda times the gap: EvPriorSmooth * (1 - chance of the line / chance of the
        // policy's favourite). Steeper between near ties, at most EvPriorSmooth for moves the policy hardly considers.
        double EvPriorSmooth = 0,
        // Measurement only (AutoStoneOrderFix.cs): known order mistakes of a policy without search are corrected by rule.
        string OrderFix = "",
        // What a mulligan head with mull_decks is told about the enemy's deck, and the share of seats told nothing (AutoStoneMullDeck.cs).
        string MullOpp = "bayes", double MullHide = 0,
        // Reply after the rerank (AutoStoneReplyHands.cs). ReplyHands: where the enemy's hidden hand comes from ("": off).
        string ReplyHands = "", int ReplyDraws = 4, int ReplyLines = 4, double ReplyShare = 1, bool ReplyOwnView = false)
    {
        // gap: log chance of the line minus that of the policy's favourite, never above 0.
        public double PriorPenalty(double gap) => EvPriorSmooth > 0 ? EvPriorSmooth * (Math.Exp(gap) - 1) : EvPriorLambda * gap;
        public bool AnalyzeIntent => AntiOptimism || IntentSearch || PlanEval || ThreatEval || DefenseFallback || BlunderGuards ||
            !string.IsNullOrEmpty(ExplainLog);
        public bool UseClock => ClockMode != "off";
        public bool UseBeamEv => SearchMode == "beam_ev";

        public void RequireClockHead(IAutoStoneEvaluator model)
        {
            if (!UseClock) return;
            if (EotEval != "delta") throw new ArgumentException("Active clock_mode requires eot_eval=delta.");
            if (!model.HasClockHead) throw new InvalidOperationException("Active clock_mode requires a model with a clock head.");
        }
    }

    private sealed class AutoV63Context
    {
        public UniStoneEnsemble UniEns { get; }
        public (
            Func<FairPlayer, FairPlayer, int, IReadOnlyDictionary<string, int>, IReadOnlyList<FairCard>, IReadOnlyList<string>, double, bool, double> SearchHook,
            Func<FairBotState, FairFacts, DeckPlanEvaluator, string[], BrainOptions, double> ReplyHook
        ) Hooks { get; }
        public Budget Budget { get; }
        public BrainOptions Brain { get; }
        public double TfBlend { get; }

        public static AutoV63Context Create(AutoSearchOptions search, BrainOptions brain)
        {
            if (search.UseBeamEv) return null;
            if (search.EotEval is ("neural" or "neural_h" or "delta") && search.ReplyMode != "v63_minimax"
                && search.SiblingTeacher is ("none" or "h" or "neural_reply")) return null;
            return new AutoV63Context(search, brain);
        }

        private AutoV63Context(AutoSearchOptions search, BrainOptions brain)
        {
            UniEns = UniStoneEnsemble.Load(AutoModelPaths(search.V63UniStone));
            Hooks = UniEns.CreateHooks(search.V63HMix, search.V63NnScale, "minimax");
            Budget = ResolveSearchBudget("fast", brain);
            Brain = brain;
            TfBlend = search.V63TfBlend;
        }
    }

    private sealed record AutoEndpoint(FairBotState State, AutoEventLog Log, int FirstAction,
        FairBotState BeforeEnd, AutoEventLog ReplyLog);

    private sealed partial class AutoStoneSeatPolicy(IAutoStoneEvaluator model, int seed, int actor, ImportedDeck deck,
        double temperature, int lethalMs, AutoSearchOptions search, AutoMatchTrace trace, int group, int mullDraws,
        AutoV63Context v63 = null, IReadOnlyDictionary<string, int> explicitOwnDeck = null,
        AutoTruncOppContext truncOpp = null)
    {
        private readonly Random random = new(Salt(seed, actor, unchecked(707 + group * 1009)));
        private readonly GoldenPilot v63Pilot = v63 != null && deck != null ? BuildCleanGolden(deck, v63.Brain, v63.Budget) : null;
        public long DecisionTicks { get; private set; }
        public long MaxDecisionTicks { get; private set; }
        public long MaxTurnTicks { get; private set; }
        public int TimedTurns { get; private set; }
        private int timedTurn = -1;
        private long turnTicks;
        public int DecisionCount { get; private set; }
        public int LethalHits { get; private set; }
        public int MaxDistinctSearchRoots { get; private set; }
        /// <summary>The newest EvaluateRoot encoding (state, entity pointers, action descriptions).</summary>
        public AutoRootEncoding LastRoot { get; private set; }
        public float[] LastLogits { get; private set; }
        public double LastValue { get; private set; }
        /// <summary>Rollouts: searches some recorded decisions for a training label; the game still follows the policy.</summary>
        public AutoTeacher Teach { get; init; }

        public PlayerTask Choose(Game game, List<PlayerTask> legal, bool recordPolicy,
            Action<AutoTurnCandidate> collect = null, Action<double, int> observeSelection = null)
        {
            LastRerank = null;
            var ctrl = legal[0].Controller;
            if (game.Step == Step.BEGIN_MULLIGAN)
            {
                if (legal.Count == 1) return legal[0];
                var offered = ctrl.Choice.Choices.Select(id =>
                {
                    var card = game.IdEntityDic[id].Card;
                    return new MulliganCard(id, card.Id, card.Cost);
                }).ToArray();
                long mulliganStarted = AutoStoneProfile.Stamp();
                int[] keep;
                if (search.MullMode == "policy") keep = PolicyMulligan(game, ctrl, offered, recordPolicy, null);
                else if (search.MullMode == "random") keep = RandomMulligan(offered);
                else
                {
                    keep = model.ChooseMulligan(offered, game.FirstPlayer != ctrl, deck.Main.Select(c => c.Id).ToArray(),
                        ctrl.BaseClass, ctrl.Opponent.BaseClass, unchecked(seed * 131 + actor), mullDraws,
                        search.QuestKeep == "v2" ? AutoV2QuestKeep : null).Order().ToArray();
                    if (recordPolicy && search.MullRecord) PolicyMulligan(game, ctrl, offered, true, keep);
                }
                AutoStoneProfile.Add(ref AutoStoneProfile.MulliganTicks, mulliganStarted);
                AutoStoneProfile.Count(ref AutoStoneProfile.Mulligans);
                return legal.OfType<ChooseTask>().Single(task => task.Choices.SequenceEqual(keep));
            }

            long started = Stopwatch.GetTimestamp();
            DecisionCount++;
            try
            {
                var facts = trace.Facts(game, ctrl);
                var tasks = AutoFilterActions(legal, facts, ctrl.Choice != null, search.PlacementRule);
                AutoStoneProfile.Add(ref AutoStoneProfile.FactsFilterTicks, started);
                LastDecision = new AutoDecisionNote("policy", tasks, null);  // record-only decision metadata
                if (collect == null && TryReusePlan(game, ctrl, tasks, recordPolicy) is { } cached)
                {
                    LastDecision = LastDecision with { Kind = "reuse" };
                    return cached;
                }
                if (tasks.Length == 1 && !recordPolicy) { LastDecision = LastDecision with { Kind = "single" }; return tasks[0]; }
                bool lethalPlausible = tasks.Length > 1 && (lethalMs > 0 || search.UseBeamEv ||
                    search.RolloutK > 1 && search.SearchMode == "gumbel")
                    && LethalBound.Plausible(facts);
                int chosen = -1;
                if (lethalMs > 0 && lethalPlausible)
                {
                    chosen = V7Lethal(game, actor, tasks, lethalMs, search.DeterministicSearch);
                    if (chosen < 0 && search.ExactLethal) chosen = TryExactFairLethal(game, tasks, recordPolicy);
                }
                if (chosen >= 0)
                {
                    LastDecision = LastDecision with { Kind = "lethal" };
                    LethalHits++;
                    if (!recordPolicy) return tasks[chosen];
                }
                var (value, logits) = EvaluateRoot(game, ctrl, facts, tasks, out var rootSample);
                var rootEncoding = LastRoot;
                LastLogits = logits;
                bool searched = false;
                double? legacyQ = null;
                AutoSearchResult searchResult = null;
                // Rewind or keep: the simulated game has only "keep", a search can never answer "rewind". The policy has learned both.
                bool rewind = search.SearchFixes && ctrl.Choice?.ChoiceAction == ChoiceAction.REWIND;
                if (chosen < 0 && tasks.Length > 1 && !rewind && (search.UseBeamEv || search.RolloutK > 1))
                {
                    var cardLogits = CollapseSlots(rootEncoding.Actions, logits);
                    if (search.UseBeamEv)
                    {
                        searchResult = ChooseBeamEvSearch(game, tasks, value, cardLogits, lethalPlausible, recordPolicy,
                            collect: collect, rootSample: rootSample);
                        chosen = searchResult.Chosen;
                    }
                    else if (search.SearchMode == "gumbel")
                    {
                        searchResult = ChooseGumbelSearch(game, tasks, value, cardLogits, lethalPlausible, recordPolicy,
                            collect: collect, rootSample: rootSample);
                        chosen = searchResult.Chosen;
                    }
                    else chosen = ChooseSearch(game, tasks, cardLogits, out _, value,
                        observeQ: observeSelection == null ? null : q => legacyQ = q);
                    searched = chosen >= 0;
                }
                if (searchResult != null) LastDecision = LastDecision with { Kind = "search", Search = searchResult };
                // The best move: a card counts with all its slots together, then goes to its best one.
                if (chosen < 0) chosen = V7Select(temperature <= 0 ? CollapseSlots(rootEncoding.Actions, logits) : logits, temperature, random);
                LastValue = 1 / (1 + Math.Exp(-value));
                if (search.OrderFix != "" && !searched && !recordPolicy && OrderFixFor(search.OrderFix, chosen, out _) is >= 0 and var fix) chosen = fix;
                observeSelection?.Invoke(searchResult != null && double.IsFinite(searchResult.BestQ[chosen])
                    ? searchResult.BestQ[chosen] : legacyQ ?? value, searchResult?.Visits[chosen] ?? 0);
                if (recordPolicy)
                {
                    // PPO probabilities describe the root distribution only for direct sampling.
                    double logProb = searched || temperature <= 0 ? 0 : AutoLogProb(logits, chosen, temperature);
                    if (Teach != null && searchResult == null && tasks.Length > 1 && !rewind)
                        searchResult = Teach.Label(game, tasks, value, logits, rootEncoding.Actions, facts, rootSample);
                    trace.PolicyStats(tasks, logProb, 1 / (1 + Math.Exp(-value)), searchResult, rootEncoding);
                }
                return tasks[chosen];
            }
            finally
            {
                long ticks = Stopwatch.GetTimestamp() - started;
                DecisionTicks += ticks;
                MaxDecisionTicks = Math.Max(MaxDecisionTicks, ticks);
                AutoStoneProfile.Count(ref AutoStoneProfile.DecisionTicks, ticks);
                AutoStoneProfile.Count(ref AutoStoneProfile.Decisions);
                if (timedTurn != game.Turn)
                {
                    timedTurn = game.Turn;
                    TimedTurns++;
                    turnTicks = 0;
                }
                turnTicks += ticks;
                MaxTurnTicks = Math.Max(MaxTurnTicks, turnTicks);
            }
        }

        private int TryExactFairLethal(Game game, PlayerTask[] tasks, bool recordPolicy)
        {
            int chosen = -1;
            try
            {
                var own = Seat(game, actor);
                if (own.Choice != null || own.Opponent.Hero[GameTag.IMMUNE] != 0) return -1;

                var fairRoot = TryV7Simulation(() => FairBotState.Create(game, actor, Salt(seed, actor, game.Turn),
                    DeckStyle.Control, new FairOptions { TrackOwnDeck = true, Observations = trace.Ledger(actor),
                        RemoveOpponentSecrets = false, MaterializeOwnDeckTriggers = true, ExplicitOwnDeck = explicitOwnDeck,
                        ShowOwnCarriedCards = true, ShowPublicCaptures = true }));
                if (fairRoot?.CanExpand != true) return -1;
                long started = search.DeterministicSearch ? 0 : Stopwatch.GetTimestamp();
                var job = new LethalJob(fairRoot, cap: 800);
                while (!job.IsDone && (search.DeterministicSearch ||
                    Stopwatch.GetElapsedTime(started).TotalMilliseconds < lethalMs)) job.StepNode();
                var result = job.Result;
                if (result.Outcome != LethalOutcome.Found || result.Line.Count == 0) return -1;
                chosen = Array.FindIndex(tasks, task => result.Line[0].Equals(BotAction.From(task)));
                if (chosen < 0 || !search.PlanReuse || recordPolicy || result.Line.Count <= 1) return chosen;

                var moves = result.Line.ToArray();
                var keys = new string[moves.Length];
                var state = fairRoot;
                for (int i = 0; i < moves.Length; i++)
                {
                    if (!state.CanExpand) return chosen;
                    var before = state;
                    var move = moves[i];
                    state = TryV7Simulation(() => before.Apply(move));
                    if (state == null) return chosen;
                    keys[i] = StrictPlanKey(state.FingerprintGame, actor);
                }
                cachedPlan = new TurnPlan(game.Turn, moves, keys);
            }
            catch (Exception error) when (error is not OutOfMemoryException) { }
            return chosen;
        }

        /// <summary>Baseline for the mulligan head (mull_mode=random): the cards PolicyMulligan forces are kept, every other
        /// card is replaced with probability 1/2, from a generator seeded by the game seed and the seat.</summary>
        private int[] RandomMulligan(MulliganCard[] offered)
        {
            Func<string, bool> forceKeep = search.QuestKeep == "v2" ? AutoV2QuestKeep : QuestValue.IsQuest;
            var toggleable = offered.Where(c => c.CardId != "GAME_005").OrderBy(c => c.EntityId).ToArray();
            var forced = toggleable.Where(c => forceKeep(c.CardId)).GroupBy(c => c.CardId)
                .Select(g => g.First().EntityId).ToHashSet();
            var rng = new Random(unchecked(seed * 131 + actor) ^ 0x2545F491);
            return [.. toggleable.Where(c => forced.Contains(c.EntityId) || rng.Next(2) == 0).Select(c => c.EntityId).Order()];
        }

        /// <summary>Per-card keep / replace decisions (see AutoMulliganAction). teacher: the keep set to record instead of
        /// sampling (distillation of the value mulligan; no model call). Returns the kept entity ids in ascending order.</summary>
        /// <summary>The last mulligan by the head: how likely it keeps each card, given its answers for the cards before.
        /// A card that is always kept (a Quest) is not in it.</summary>
        public Dictionary<int, double> LastMulliganKeep { get; private set; }

        /// <summary>The enemy archetypes the mulligan head is asked about, with their weights (AutoStoneMullDeck.cs).</summary>
        private (int Id, double Weight)[] MullEnemies(Controller ctrl)
        {
            if (model.MullDecks == 0 || search.MullOpp == "off") return [(0, 1)];
            var enemies = search.MullOpp == "bayes" ? MullDecks.Table.Prior(ctrl.Opponent.BaseClass)
                : [(new Random(unchecked(seed * 137 + actor) ^ 0x3C6EF372).NextDouble() < search.MullHide ? 0
                    : MullDecks.Table.Id(trace.DeckLabel(3 - actor)), 1.0)];
            if (enemies.Any(e => e.Item1 >= model.MullDecks)) throw new InvalidOperationException($"The mulligan head knows {model.MullDecks} archetypes only.");
            return enemies;
        }

        private int[] PolicyMulligan(Game game, Controller ctrl, MulliganCard[] offered, bool record, int[] teacher,
            Func<int, int> order = null)
        {
            LastMulliganKeep = [];
            Func<string, bool> forceKeep = search.QuestKeep == "v2" ? AutoV2QuestKeep : QuestValue.IsQuest;
            var toggleable = offered.Where(c => c.CardId != "GAME_005").OrderBy(c => order?.Invoke(c.EntityId) ?? c.EntityId).ToArray();
            var forced = toggleable.Where(c => forceKeep(c.CardId)).GroupBy(c => c.CardId)
                .Select(g => g.First().EntityId).ToHashSet();
            var status = forced.ToDictionary(id => id, _ => AutoMullKeptAttr);
            if (toggleable.Length == forced.Count) return [.. forced.Order()];
            var facts = trace.Facts(game, ctrl);
            var root = EncodeRoot(game, ctrl, facts, out var pointers, out var recent);
            var enemies = MullEnemies(ctrl);
            if (record && enemies.Length > 1) throw new InvalidOperationException("Training games need mull_opp=true or off.");
            foreach (var card in toggleable)
            {
                if (forced.Contains(card.EntityId)) continue;
                var state = WithMulliganStatus(root, pointers, status);
                int source = pointers.GetValueOrDefault(card.EntityId, -1);
                AutoAction[] About(int enemy) => [
                    new(AutoMulliganAction, source, -1, card.CardId, null, -1 - enemy, 0, false, false, false, false),
                    new(AutoMulliganAction, source, -1, card.CardId, null, -1 - enemy, 1, false, false, false, false)];
                var actions = About(enemies[0].Id);
                int chosen;
                double? logProb = null, valueProb = null;
                if (teacher != null) chosen = teacher.Contains(card.EntityId) ? 0 : 1;
                else
                {
                    var (value, logits) = model.EvaluateStep(state, recent, actions);
                    if (enemies.Length > 1)
                    {
                        double keep = 0;
                        for (int e = 0; e < enemies.Length; e++)
                        {
                            var own = e == 0 ? logits : model.EvaluateStep(state, recent, About(enemies[e].Id)).PolicyLogits;
                            keep += enemies[e].Weight / (1 + Math.Exp(own[1] - own[0]));
                        }
                        logits = [(float)Math.Log(Math.Max(keep, 1e-12)), (float)Math.Log(Math.Max(1 - keep, 1e-12))];
                    }
                    LastMulliganKeep[card.EntityId] = 1 / (1 + Math.Exp(logits[1] - logits[0]));
                    chosen = V7Select(logits, temperature, random);
                    logProb = temperature <= 0 ? 0 : AutoLogProb(logits, chosen, temperature);
                    valueProb = 1 / (1 + Math.Exp(-value));
                }
                if (record) trace.AddMulliganStep(game, ctrl, state, actions, chosen, logProb, valueProb);
                status[card.EntityId] = chosen == 0 ? AutoMullKeptAttr : AutoMullReplacedAttr;
            }
            return [.. status.Where(p => p.Value == AutoMullKeptAttr).Select(p => p.Key).Order()];
        }

        private static AutoState WithMulliganStatus(AutoState root, Dictionary<int, int> pointers, Dictionary<int, int> status)
        {
            var tokens = (AutoToken[])root.Tokens.Clone();
            foreach (var (entity, attr) in status)
            {
                if (!pointers.TryGetValue(entity, out int pointer) || pointer < 1 || pointer > tokens.Length) continue;
                var token = tokens[pointer - 1];
                var attrs = (float[])token.Attrs.Clone();
                attrs[attr] = 1;
                tokens[pointer - 1] = token with { Attrs = attrs };
            }
            return root with { Tokens = tokens };
        }

        private AutoState EncodeRoot(Game game, Controller ctrl, FairFacts facts, out Dictionary<int, int> pointers,
            out AutoEvent[] recent)
        {
            var (history, hidden) = ReadableAutoHistory(game, ctrl);
            var played = CollectOpponentPlays(history, ctrl, hidden);
            (AutoHistoryProgress Own, AutoHistoryProgress Enemy) progress = default;
            ReadHistoryProgress(history, ctrl, hidden, 0, ref progress.Own, ref progress.Enemy);
            var log = trace.Log(actor);
            var state = EncodeAutoState(game, ctrl, facts, played, trace.Temporal(game, ctrl, facts, played),
                log.TurnStep, out pointers, explicitOwnDeck == null ? null :
                    explicitOwnDeck.OrderBy(p => p.Key, StringComparer.Ordinal).Select(p => new CountAtom(p.Key, p.Value)).ToArray(),
                historyProgress: progress, handTokens: model.UsesHandTokens, opening: trace.OpeningInfo,
                layout: ModelLayout, hiddenIds: hidden);
            recent = model.NeedsEventHistory ? log.Recent() : [];
            return state;
        }

        public (float ValueLogit, float[] PolicyLogits) EvaluateRoot(Game game, Controller ctrl, FairFacts facts, PlayerTask[] tasks)
            => EvaluateRoot(game, ctrl, facts, tasks, out _);

        public (float ValueLogit, float[] PolicyLogits) EvaluateRoot(Game game, Controller ctrl, FairFacts facts,
            PlayerTask[] tasks, out AutoState state)
        {
            long encodeStarted = AutoStoneProfile.Stamp();
            state = EncodeRoot(game, ctrl, facts, out var pointers, out var recent);
            var actions = DescribeAutoActions(tasks, pointers, ModelLayout);
            LastRoot = new AutoRootEncoding(state, pointers, actions);
            AutoStoneProfile.Add(ref AutoStoneProfile.EncodeTicks, encodeStarted);
            return model.EvaluateStep(state, recent, actions);
        }

        public int ChooseSearch(Game game, PlayerTask[] legal, float[] rootLogits, out bool won, float? rootValue = null,
            Action<double> observeQ = null)
        {
            won = false;
            int turnSeed = Salt(seed, actor, game.Turn);
            var root = TryV7Simulation(() => FairBotState.Create(game, actor, turnSeed, DeckStyle.Control,
                new FairOptions { TrackOwnDeck = true, Observations = trace.Ledger(actor), RemoveOpponentSecrets = true,
                    MaterializeOwnDeckTriggers = true, ExplicitOwnDeck = explicitOwnDeck,
                    ShowOwnCarriedCards = true, ShowPublicCaptures = true }));
            if (root == null || !root.CanExpand) return -1;
            bool neuralEot = search.EotEval is "neural" or "neural_h";
            var v63Turn = neuralEot ? null : CreateV63Turn(game, root);
            var moves = Array.ConvertAll(legal, BotAction.From);
            var sortedRoot = Enumerable.Range(0, legal.Length).OrderByDescending(i => rootLogits[i]).ToArray();
            int distinctRoot = Math.Min(legal.Length, Math.Max(2, search.RolloutK / 2 + search.RolloutK % 2));
            int coveredRoots = 0;
            var unique = new Dictionary<string, AutoEndpoint>(StringComparer.Ordinal);
            var rootLog = trace.Log(actor);
            bool runReply = CanRunReply(game, legal, rootValue);
            bool v63Reply = search.ReplyMode == "v63_minimax";
            var replyRoot = runReply && !v63Reply ? trace.Log(3 - actor).CloneForSampledReply(rootLog) : null;
            for (int k = 0; k < search.RolloutK; k++)
            {
                double temp = k == 0 ? 0 : search.RolloutTemp;
                var state = root;
                var log = rootLog.Clone();
                var replyLog = replyRoot?.Clone();
                int first = k < distinctRoot ? sortedRoot[k] : V7Select(rootLogits, temp, random);
                for (int step = 0; step < 16; step++)
                {
                    PlayerTask task;
                    BotAction move;
                    if (step == 0)
                    {
                        task = legal[first];
                        move = moves[first];
                    }
                    else
                    {
                        var tasks = AutoSearchTasks(state, search.PlacementRule);
                        if (tasks.Length == 0) break;
                        int index = tasks.Length == 1 ? 0 : PickSimulation(state, log, tasks, temp);
                        task = tasks[index];
                        move = BotAction.From(task);
                    }
                    var before = state.FingerprintGame;
                    var actionEvent = log.Before(before, task);
                    var replyEvent = replyLog?.Before(before, task);
                    var next = TryV7Simulation(() => state.Apply(move));
                    if (next == null) break;
                    if (step == 0 && k < distinctRoot)
                        MaxDistinctSearchRoots = Math.Max(MaxDistinctSearchRoots, ++coveredRoots);
                    log.After(next.FingerprintGame, actionEvent);
                    if (next.OwnPlayState == PlayState.WON)
                    {
                        won = true;
                        return first;
                    }
                    if (move.Type == PlayerTaskType.END_TURN || next.IsTerminal || next.CurrentPlayerId != actor)
                    {
                        // Keep the pre-pass world for sampling the reply before its turn-start draw.
                        if (move.Type != PlayerTaskType.END_TURN)
                            replyLog?.After(next.FingerprintGame, replyEvent);
                        var beforeEnd = move.Type == PlayerTaskType.END_TURN ? state : null;
                        var endpoint = new AutoEndpoint(next, log, first, beforeEnd, replyLog);
                        unique.TryAdd(search.EotEval == "neural" ? V7EotKey(next) : V63EotKey(next, beforeEnd), endpoint);
                        break;
                    }
                    replyLog?.After(next.FingerprintGame, replyEvent);
                    state = next;
                }
            }
            if (unique.Count == 0) return -1;
            var endpoints = unique.Values.ToArray();
            float[] eotVLogits = null;
            double[] scores;
            if (neuralEot)
            {
                eotVLogits = model.EvaluateValues(Array.ConvertAll(endpoints, e => SimulationSample(e.State, e.Log, out _, needPointers: false)),
                    Array.ConvertAll(endpoints, e => e.Log.Recent()));
                scores = endpoints.Select((e, i) => e.State.IsTerminal ? V7TerminalScore(e.State, 1_000_000)
                    : search.EotEval == "neural_h" ? NeuralHScore(e.State, e.BeforeEnd, eotVLogits[i]) : (double)eotVLogits[i]).ToArray();
            }
            else
                scores = Array.ConvertAll(endpoints, e => (double)ScoreV63StaticLeaf(e.State, e.BeforeEnd, v63Turn));
            var ranked = Enumerable.Range(0, endpoints.Length).OrderByDescending(i => scores[i]);
            if (!runReply) return Select(ranked.First());
            var top = ranked.Take(search.ReplyTop).ToArray();
            if (search.ReplyMode == "neural_delta")
            {
                var (finalScores, _) = EvaluateNeuralReplyDeltas(
                    Array.ConvertAll(top, i => endpoints[i]), Array.ConvertAll(top, i => scores[i]),
                    Array.ConvertAll(top, i => eotVLogits?[i]), turnSeed, search.ReplyNodes, search.ReplyWorlds,
                    search.ReplyBlend, search.ReplyBeta);
                int bestIdx = Enumerable.Range(0, top.Length).MaxBy(i => finalScores[i]);
                return Select(top[bestIdx], finalScores[bestIdx]);
            }
            if (v63Reply)
            {
                if (top.Length == 1) return Select(top[0]);
                var finalScores = EvaluateV63MinimaxReplies(game, root, top.Select(i => endpoints[i]).ToArray(),
                    top.Select(i => ScoreToProb(scores[i])).ToArray(), turnSeed, v63Turn);
                int bestIdx = Enumerable.Range(0, top.Length).MaxBy(i => finalScores[i]);
                return Select(top[bestIdx], finalScores[bestIdx]);
            }
            if (search.ReplyMode == "beam")
            {
                var finalProbs = EvaluateBeamReplies(top.Select(i => endpoints[i]).ToArray(),
                    top.Select(i => ScoreToProb(scores[i])).ToArray(), turnSeed);
                int bestIdx = Enumerable.Range(0, top.Length).MaxBy(i => finalProbs[i]);
                return Select(top[bestIdx], ProbToLogit(finalProbs[bestIdx]));
            }
            foreach (int i in top) scores[i] = ReplyScore(endpoints[i], scores[i], turnSeed);
            return Select(top.MaxBy(i => scores[i]));

            int Select(int index, double? q = null)
            {
                observeQ?.Invoke(q ?? scores[index]);
                return endpoints[index].FirstAction;
            }
        }

        private string[] PolicyPublicPlays(Game game, Controller ctrl)
        {
            return AutoPublicPlays(game, ctrl);
        }

        private AutoState SimulationSample(FairBotState state, AutoEventLog log, out Dictionary<int, int> pointers,
            bool reply = false, bool needPointers = true, Dictionary<int, int> pointerBuffer = null)
        {
            using var timing = SearchPhaseTiming.Measure(SearchPhaseTiming.Phase.SimulationSample);
            var game = state.FingerprintGame;
            var facts = state.Facts;
            var ctrl = Seat(game, facts.Own.PlayerId);
            string[] played = null;
            CountAtom[] playedAtoms = null;
            AutoTemporalHistory? temporalHistory = null;
            (AutoHistoryProgress Own, AutoHistoryProgress Enemy) progress = default;
            if (turnEvalCache == null || !turnEvalCache.TryRead(game, ctrl, out played, out playedAtoms, out temporalHistory, out progress))
            {
                var (history, hidden) = ReadableAutoHistory(game, ctrl);
                played = CollectOpponentPlays(history, ctrl, hidden);
                ReadHistoryProgress(history, ctrl, hidden, 0, ref progress.Own, ref progress.Enemy);
            }
            else played ??= PolicyPublicPlays(game, ctrl);
            var deckCounts = reply ? AutoCounts(ctrl.DeckZone.Select(AutoCardId))
                : turnEvalCache?.OwnDeckAtoms(facts.OwnDeckKnowledge, state.OwnDeckKnowledgeIsSorted) ??
                  EncodeOwnDeck(facts.OwnDeckKnowledge, state.OwnDeckKnowledgeIsSorted);
            Span<double> temporal = stackalloc double[12];
            trace.Temporal(temporal, game, ctrl, facts, played, history: temporalHistory);
            var encoded = EncodeAutoState(game, ctrl, facts, played, temporal,
                log.TurnStep, out pointers, deckCounts, playedAtoms, progress, needPointers, turnEvalCache, pointerBuffer,
                handTokens: model.UsesHandTokens, opening: trace.OpeningInfo,
                layout: ModelLayout);
            if (!CheckSharedEntities) return encoded;
            // AUTOSTONE_SHARED_ENTITIES=check: once more without the cache, after the copy got entities of its own.
            string shared = JsonSerializer.Serialize(encoded, AutoJson);
            _ = game.IdEntityDic.Values.Count;
            string own = JsonSerializer.Serialize(EncodeAutoState(game, ctrl, facts, played, temporal,
                log.TurnStep, out _, deckCounts, playedAtoms, progress, needPointers, null, null,
                handTokens: model.UsesHandTokens, opening: trace.OpeningInfo, layout: ModelLayout), AutoJson);
            Interlocked.Increment(ref SharedEntityChecks);
            if (shared != own) SharedEntityFailures.Enqueue(FirstDifference(shared, own));
            return encoded;
        }

        private static readonly bool CheckSharedEntities = Environment.GetEnvironmentVariable("AUTOSTONE_SHARED_ENTITIES") == "check";

        // The model's own feature layout (0 for evaluators without one: the process layout).
        private int ModelLayout => model.FeatureLayout;

        [ThreadStatic] private static Dictionary<int, int> policyPointerScratch;

        private PolicyInput SampleSimulationPolicy(FairBotState state, AutoEventLog log, PlayerTask[] tasks, bool reply = false)
        {
            var buffer = policyPointerScratch ?? new Dictionary<int, int>(24);
            policyPointerScratch = null;
            try
            {
                var sample = SimulationSample(state, log, out var pointers, reply, pointerBuffer: buffer);
                var events = log.Recent();
                var actions = DescribeAutoActions(tasks, pointers, ModelLayout);
                return new PolicyInput(sample, events, actions);
            }
            finally
            {
                buffer.Clear();
                policyPointerScratch = buffer;
            }
        }

        private int PickSimulation(FairBotState state, AutoEventLog log, PlayerTask[] tasks, double temp, bool reply = false)
        {
            var input = SampleSimulationPolicy(state, log, tasks, reply);
            var (_, logits) = model.EvaluateStep(input.State, input.Events, input.Actions);
            return V7Select(logits, temp, random);
        }

        private double ReplyScore(AutoEndpoint endpoint, double value, int turnSeed)
        {
            if (endpoint.State.IsTerminal) return V7TerminalScore(endpoint.State, 1_000_000);
            double baseProb = ScoreToProb(value);
            var probs = new double[search.ReplyWorlds];
            for (int world = 0; world < search.ReplyWorlds; world++)
            {
                var log = endpoint.ReplyLog.Clone();
                var ended = SampleReplyEnd(endpoint, log, turnSeed, world);
                if (ended == null) probs[world] = baseProb;
                else if (ended.IsTerminal) probs[world] = ScoreToProb(V7TerminalScore(ended, 1_000_000));
                else
                {
                    var reply = TryV7Simulation(() => ended.ForReply(keepDeckOrder: true));
                    probs[world] = reply == null ? baseProb : ScoreToProb(PlayReply(reply, log));
                }
            }
            return ProbToLogit(BlendWithEndOfTurn(baseProb, probs));
        }

        private FairBotState SampleReplyEnd(AutoEndpoint endpoint, AutoEventLog log, int turnSeed, int world,
            IReadOnlyDictionary<int, string> hand = null, AutoEventLog ownLog = null)
        {
            int replySeat = 3 - actor;
            return TryReply("end of turn", () =>
            {
                var sampled = (endpoint.BeforeEnd ?? endpoint.State).WithArtificialSeed(world + 1);
                var game = sampled.FingerprintGame;
                MaterializeFair(game, Seat(game, replySeat), new Random(Salt(turnSeed, replySeat, world)), hand: hand);
                if (endpoint.BeforeEnd == null) return sampled;
                var pass = EndTurnTask.Any(Seat(game, actor));
                var actionEvent = log.Before(game, pass);
                var ownEvent = ownLog?.Before(game, pass);
                var next = sampled.ForReplyEndTurn();
                log.After(next.FingerprintGame, actionEvent);
                ownLog?.After(next.FingerprintGame, ownEvent);
                return next;
            });
        }

        private double BlendWithEndOfTurn(double baseProb, IReadOnlyList<double> worldProbs) =>
            (1 - search.ReplyBlend) * baseProb + search.ReplyBlend * BlendReplyProbs(worldProbs, search.ReplyBeta);

        private static TurnLine FindBeamReply(FairBotState reply, int nodes)
        {
            var beam = new TurnBeam(reply, s => s.Evaluate(), nodes, ReplyModel.BeamWidth, true);
            while (!beam.IsDone) beam.StepNode();
            return beam.Leaves.Where(n => !double.IsNegativeInfinity(n.Value))
                .OrderByDescending(n => n.Value).ThenBy(n => n.Key, StringComparer.Ordinal).FirstOrDefault();
        }

        private (double[] FinalScores, double[] ReplyDeltas) EvaluateNeuralReplyDeltas(
            IReadOnlyList<AutoEndpoint> endpoints, IReadOnlyList<double> baseScores, IReadOnlyList<float?> eotVLogits,
            int turnSeed, int replyNodes, int replyWorlds, double replyBlend, double replyBeta)
        {
            const double limit = 6;
            var baselines = new double[endpoints.Count];
            var missing = Enumerable.Range(0, endpoints.Count)
                .Where(i => !endpoints[i].State.IsTerminal && !eotVLogits[i].HasValue).ToArray();
            for (int i = 0; i < endpoints.Count; i++)
                if (eotVLogits[i] is float logit) baselines[i] = Math.Clamp((double)logit, -limit, limit);
            if (missing.Length > 0)
            {
                var values = model.EvaluateValues(
                    Array.ConvertAll(missing, i => SimulationSample(endpoints[i].State, endpoints[i].Log, out _, needPointers: false)),
                    Array.ConvertAll(missing, i => endpoints[i].Log.Recent()));
                for (int i = 0; i < missing.Length; i++)
                    baselines[missing[i]] = Math.Clamp((double)values[i], -limit, limit);
            }

            var finalScores = new double[endpoints.Count];
            var replyDeltas = new double[endpoints.Count];
            var worldValues = new double[endpoints.Count][];
            var pending = new List<(int Endpoint, int World, AutoState State, AutoEvent[] Events)>();
            for (int i = 0; i < endpoints.Count; i++)
            {
                var endpoint = endpoints[i];
                if (endpoint.State.IsTerminal)
                {
                    finalScores[i] = V7TerminalScore(endpoint.State, 1_000_000);
                    continue;
                }

                var values = worldValues[i] = new double[replyWorlds];
                Array.Fill(values, baselines[i]);
                for (int world = 0; world < replyWorlds; world++)
                {
                    var log = endpoint.ReplyLog.Clone();
                    var ended = SampleReplyEnd(endpoint, log, turnSeed, world);
                    if (ended == null) continue;
                    if (ended.IsTerminal)
                    {
                        values[world] = V7TerminalScore(ended, (float)limit);
                        continue;
                    }

                    var reply = TryV7Simulation(() => ended.ForReply(keepDeckOrder: true));
                    if (reply == null) continue;
                    var best = TryV7Simulation(() => FindBeamReply(reply, replyNodes));
                    if (best?.State == null) continue;
                    if (best.State.IsTerminal)
                    {
                        values[world] = -V7TerminalScore(best.State, (float)limit);
                        continue;
                    }

                    ReplayBeamReply(reply, best.Actions, log);
                    pending.Add((i, world, SimulationSample(best.State, log, out _, reply: true, needPointers: false), log.Recent()));
                }
            }

            if (pending.Count > 0)
            {
                var values = model.EvaluateValues(pending.Select(p => p.State).ToArray(),
                    pending.Select(p => p.Events).ToArray());
                for (int i = 0; i < pending.Count; i++)
                    worldValues[pending[i].Endpoint][pending[i].World] = Math.Clamp(-(double)values[i], -limit, limit);
            }
            for (int i = 0; i < endpoints.Count; i++)
            {
                if (worldValues[i] is not { } values) continue;
                double aggregate = values.Length == 1 ? values[0]
                    : (1 - replyBeta) * values.Average() + replyBeta * values.Min();
                replyDeltas[i] = Math.Clamp(aggregate - baselines[i], -limit, limit);
                finalScores[i] = baseScores[i] + replyBlend * replyDeltas[i];
            }
            return (finalScores, replyDeltas);
        }

        private double[] EvaluateBeamReplies(IReadOnlyList<AutoEndpoint> endpoints, IReadOnlyList<double> eotProbs, int turnSeed)
        {
            var finalProbs = new double[endpoints.Count];
            var worldProbs = new double[endpoints.Count][];
            var pending = new List<(int Endpoint, int World, AutoState State, AutoEvent[] Events)>();
            for (int eIdx = 0; eIdx < endpoints.Count; eIdx++)
            {
                var endpoint = endpoints[eIdx];
                if (endpoint.State.IsTerminal)
                {
                    finalProbs[eIdx] = ScoreToProb(V7TerminalScore(endpoint.State, 1_000_000));
                    continue;
                }

                var probs = worldProbs[eIdx] = new double[search.ReplyWorlds];
                for (int world = 0; world < probs.Length; world++)
                {
                    probs[world] = eotProbs[eIdx];
                    var log = endpoint.ReplyLog.Clone();
                    var ended = SampleReplyEnd(endpoint, log, turnSeed, world);
                    if (ended == null) continue;
                    if (ended.IsTerminal)
                    {
                        probs[world] = ScoreToProb(V7TerminalScore(ended, 1_000_000));
                        continue;
                    }
                    var reply = TryV7Simulation(() => ended.ForReply(keepDeckOrder: true));
                    if (reply == null) continue;
                    var best = FindBeamReply(reply, search.ReplyNodes);
                    if (best?.State == null) continue;
                    if (best.State.IsTerminal)
                    {
                        probs[world] = ScoreToProb(-V7TerminalScore(best.State, 1_000_000));
                        continue;
                    }
                    ReplayBeamReply(reply, best.Actions, log);
                    pending.Add((eIdx, world, SimulationSample(best.State, log, out _, reply: true, needPointers: false), log.Recent()));
                }
            }

            if (pending.Count > 0)
            {
                var values = model.EvaluateValues(pending.Select(p => p.State).ToArray(),
                    pending.Select(p => p.Events).ToArray());
                for (int i = 0; i < pending.Count; i++)
                    worldProbs[pending[i].Endpoint][pending[i].World] = ScoreToProb(-values[i]);
            }
            for (int i = 0; i < endpoints.Count; i++)
                if (worldProbs[i] is { } probs)
                    finalProbs[i] = BlendWithEndOfTurn(eotProbs[i], probs);
            return finalProbs;
        }

        private static void ReplayBeamReply(FairBotState current, IReadOnlyList<BotAction> actions, AutoEventLog log)
        {
            try
            {
                foreach (var action in actions)
                {
                    var game = current.FingerprintGame;
                    // The reply comes from TurnBeam, which places minions by the legacy rule.
                    var task = Array.Find(AutoSearchTasks(current, 0), t => BotAction.From(t).Equals(action))
                        ?? Legal(game, 0).Find(t => BotAction.From(t).Equals(action));
                    if (task == null) break;
                    var actionEvent = log.Before(game, task);
                    // TurnBeam settles its pass sentinel with ForReplyEndTurn.
                    var next = action.Type == PlayerTaskType.END_TURN ? current.ForReplyEndTurn() : current.Apply(action);
                    if (next == null) break;
                    log.After(next.FingerprintGame, actionEvent);
                    current = next;
                }
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                // Keep the successfully replayed events. The beam's leaf is still the value sample.
            }
        }

        private double PlayReply(FairBotState state, AutoEventLog log)
        {
            int replySeat = 3 - actor;
            for (int step = 0; step < 12; step++)
            {
                var tasks = AutoSearchTasks(state, search.PlacementRule);
                if (tasks.Length == 0) break;
                var task = tasks[tasks.Length == 1 ? 0 : PickSimulation(state, log, tasks, 0, reply: true)];
                var actionEvent = log.Before(state.FingerprintGame, task);
                var next = TryV7Simulation(() => state.Apply(BotAction.From(task)));
                if (next == null) break;
                log.After(next.FingerprintGame, actionEvent);
                state = next;
                if (state.IsTerminal) return -V7TerminalScore(state, 1_000_000);
                if (task.PlayerTaskType == PlayerTaskType.END_TURN || state.CurrentPlayerId != replySeat) break;
            }
            return -model.EvaluateValues([SimulationSample(state, log, out _, reply: true, needPointers: false)], [log.Recent()])[0];
        }
    }

    private static double AutoLogProb(float[] logits, int chosen, double temperature)
    {
        double max = logits.Max();
        return (logits[chosen] - max) / temperature - Math.Log(logits.Sum(logit => Math.Exp((logit - max) / temperature)));
    }

    private static readonly JsonSerializerOptions PlainJson = new()
    {
        PropertyNameCaseInsensitive = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull
    };
    private static readonly JsonSerializerOptions AutoJson = new(PlainJson) { Converters = { new AutoFloats() } };

    // Writes the same bytes as the built-in float[] converter (AUTOSTONE_JSON_CHECK=1 compares whole records), one array at a
    // time instead of one number at a time: a game record holds about 200,000 floats. Most are 0 or 1, and the others repeat:
    // Texts keeps the last text per hash slot.
    private sealed class AutoFloats : JsonConverter<float[]>
    {
        private const int MaxFloat = 32; // digits, sign, point, exponent and the comma of any float
        private const int Slots = 4096, MaxText = 16;
        [ThreadStatic] private static byte[] scratch;
        [ThreadStatic] private static FloatTexts known;

        private sealed class FloatTexts
        {
            internal readonly int[] Bits = new int[Slots];
            internal readonly byte[] Lengths = new byte[Slots], Texts = new byte[Slots * MaxText];
        }

        public override float[] Read(ref Utf8JsonReader reader, System.Type type, JsonSerializerOptions options)
        {
            if (reader.TokenType != JsonTokenType.StartArray) throw new JsonException();
            var values = new List<float>();
            while (reader.Read() && reader.TokenType != JsonTokenType.EndArray) values.Add(reader.GetSingle());
            return values.ToArray();
        }

        public override void Write(Utf8JsonWriter writer, float[] values, JsonSerializerOptions options)
        {
            var texts = known ??= new FloatTexts();
            var text = scratch;
            if (text == null || text.Length < values.Length * MaxFloat + 2)
                scratch = text = new byte[Math.Max(16384, values.Length * MaxFloat + 2)];
            int length = 0;
            text[length++] = (byte)'[';
            foreach (float value in values)
            {
                int bits = BitConverter.SingleToInt32Bits(value);
                if (bits == 0) text[length++] = (byte)'0';
                else if (value == 1) text[length++] = (byte)'1';
                else
                {
                    int slot = (int)((uint)bits * 2654435769u >> 20);
                    if (texts.Bits[slot] == bits)
                    {
                        texts.Texts.AsSpan(slot * MaxText, MaxText).CopyTo(text.AsSpan(length));
                        length += texts.Lengths[slot];
                    }
                    else
                    {
                        if (!float.IsFinite(value)) throw new ArgumentException("JSON has no infinity or NaN.");
                        if (!value.TryFormat(text.AsSpan(length), out int written, default, CultureInfo.InvariantCulture))
                            throw new InvalidOperationException("Float buffer too small.");
                        if (written <= MaxText)
                        {
                            text.AsSpan(length, written).CopyTo(texts.Texts.AsSpan(slot * MaxText));
                            (texts.Bits[slot], texts.Lengths[slot]) = (bits, (byte)written);
                        }
                        length += written;
                    }
                }
                text[length++] = (byte)',';
            }
            if (values.Length == 0) length++;
            text[length - 1] = (byte)']';
            writer.WriteRawValue(text.AsSpan(0, length), skipInputValidation: true);
        }
    }

    private sealed class AutoRun
    {
        public readonly int First, Games, Workers;
        // deck_swap=1 (duels only): each seed is played 4 times, both seats with each side holding either deck,
        // so deck matchup luck cancels within a seed. Index order per seed: (seat 1, 2) as dealt, then swapped.
        public readonly bool DeckSwap;
        public readonly ExperimentMeta Meta;
        public readonly ImportedDeck[] Decks;
        public readonly BrainOptions Brain;
        public readonly AutoDeckPool Pool, InferencePool;
        private readonly ImportedDeck[] primarySubset;
        // deck_weights={"label": weight, ...}: rollouts deal decks in proportion to the weights instead of evenly.
        // With primary_decks the seat's own deck goes through that list in turn and the weights deal the opponent's.
        private readonly double[] deckWeights;
        // mirror_share=X: this share of the seeds deals both players the same deck.
        private readonly double mirrorShare;

        public AutoRun(Dictionary<string, string> options, int seeds)
        {
            First = V7Int(options, "first", 6800000);
            DeckSwap = options.GetValueOrDefault("deck_swap", "0") == "1";
            Games = checked(V7GameCount(First, V7Int(options, "seeds", seeds)) * (DeckSwap ? 2 : 1));
            Workers = V7Int(options, "workers", Math.Min(4, Environment.ProcessorCount));
            if (Workers < 1) throw new ArgumentException("Expected workers >= 1.");
            Meta = ExperimentMeta.Load("black-empire");
            bool strict = options.GetValueOrDefault("strict_decks", "0") == "1";
            Pool = AutoDeckPool.Load(options.GetValueOrDefault("decks", "standard-decks-top50.json"), Meta, strict);
            Decks = Pool.Decks;
            if (Decks.Length < 2) throw new ArgumentException("AutoStone requires at least two decks.");
            // The inference pool is the public deck population for hidden-card sampling. It may differ from the
            // decks actually played, so a fair search need not know the exact opponent list.
            InferencePool = options.TryGetValue("infer_decks", out var inferPath)
                ? AutoDeckPool.Load(inferPath, Meta, strict) : Pool;
            bool hasAlias = options.TryGetValue("primary_deck", out string alias);
            bool hasPlural = options.TryGetValue("primary_decks", out string plural);
            if (hasAlias && hasPlural)
                throw new ArgumentException("Use either primary_deck or primary_decks, not both.");
            primarySubset = ReadPrimaryDecks(Decks, hasAlias ? alias : plural, options.ContainsKey("deck_weights"));
            if (DeckSwap && primarySubset != null) throw new ArgumentException("deck_swap cannot be used with primary_decks.");
            if (options.TryGetValue("deck_weights", out var weights))
            {
                deckWeights = ReadDeckWeights(Decks, weights);
            }
            if (options.TryGetValue("mirror_share", out var mirrorText))
            {
                mirrorShare = double.Parse(mirrorText, CultureInfo.InvariantCulture);
                if (!(mirrorShare >= 0 && mirrorShare <= 1)) throw new ArgumentException("Expected mirror_share in 0..1.");
                // Both players hold the same deck, so the swapped game would be the same game again.
                if (DeckSwap && mirrorShare > 0) throw new ArgumentException("deck_swap cannot be used with mirror_share.");
            }
            Brain = V7SearchBrain(options);
            InstallPool(InferencePool.Decks);
            // Replays and other model-free runs name the layout their records were encoded with.
            if (options.TryGetValue("feature_layout", out var layout)) BindAutoFeatureLayout(int.Parse(layout, CultureInfo.InvariantCulture));
            Console.WriteLine("AUTOSTONE_DECKS " + JsonSerializer.Serialize(new
            {
                decks_path = Pool.Path, decks_sha256 = Pool.Sha256, deck_labels = Pool.Labels, skipped = Pool.Skipped,
                infer_decks_path = InferencePool.Path, infer_decks_sha256 = InferencePool.Sha256,
                primary_decks = primarySubset?.Select(d => d.Label).ToArray(),
                deck_weights = deckWeights == null ? null : Decks.Select((d, i) => (d.Label, deckWeights[i])).ToDictionary(p => p.Label, p => p.Item2),
                mirror_share = mirrorShare,
            }));
        }

        public void Play(int groupK, Action<int, int, int, int, ImportedDeck, ImportedDeck> play) =>
            Parallel.For(0, checked(Games * groupK), new ParallelOptions { MaxDegreeOfParallelism = Workers }, i =>
            {
                int pair = i / groupK, group = i % groupK;
                int seed = First + pair / (DeckSwap ? 4 : 2), seat = pair % 2 + 1;
                var (primary, opponent) = DeckPair(seed);
                if (IsSwapped(pair)) (primary, opponent) = (opponent, primary);
                play(i, seed, seat, group, primary, opponent);
            });

        public bool IsSwapped(int pair) => DeckSwap && pair / 2 % 2 == 1;

        /// <summary>The seed's two decks. mirror_share of the seeds give both players the primary deck; all other pairs
        /// have two different decks.</summary>
        public (ImportedDeck Primary, ImportedDeck Opponent) DeckPair(int seed)
        {
            var (primary, opponent) = DifferentDecks(seed);
            return mirrorShare > 0 && SeedUnit(seed, 0xA24BAED4963EE407UL) < mirrorShare ? (primary, primary) : (primary, opponent);
        }

        /// <summary>The seed a game is dealt and played with. From both seats, a self-play mirror would be the same game
        /// twice, so the second one gets a deal of its own; games against another model stay paired by deal.</summary>
        public static int DealSeed(int seed, int seat, ImportedDeck primary, ImportedDeck opponent, bool selfPlay) =>
            selfPlay && seat == 2 && primary == opponent ? seed ^ 0x40000000 : seed;

        /// <summary>A number in [0, 1) from the seed; the offset makes independent sequences.</summary>
        private static double SeedUnit(int seed, ulong offset)
        {
            ulong z = unchecked((ulong)seed * 0x9E3779B97F4A7C15UL + offset);
            z = unchecked((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL);
            z = unchecked((z ^ (z >> 27)) * 0x94D049BB133111EBUL);
            return ((z ^ (z >> 31)) >> 11) * (1.0 / (1UL << 53));
        }

        private (ImportedDeck Primary, ImportedDeck Opponent) DifferentDecks(int seed)
        {
            if (deckWeights != null)
                return WeightedDeckPair(Decks, deckWeights, seed, primarySubset == null ? -1
                    : Array.IndexOf(Decks, primarySubset[((seed % primarySubset.Length) + primarySubset.Length) % primarySubset.Length]));
            var (primary, opponent) = V7DeckPair(Decks, seed);
            if (primarySubset == null) return (primary, opponent);
            int pIdx = ((seed % primarySubset.Length) + primarySubset.Length) % primarySubset.Length;
            primary = primarySubset[pIdx];
            if (opponent.Label == primary.Label)
                opponent = Decks[(Array.IndexOf(Decks, opponent) + 1) % Decks.Length];
            return (primary, opponent);
        }

        private static double[] ReadDeckWeights(ImportedDeck[] decks, string json)
        {
            var given = JsonSerializer.Deserialize<Dictionary<string, double>>(json);
            if (given.Count != decks.Length || decks.Any(d => !given.TryGetValue(d.Label, out double w) || !double.IsFinite(w) || w <= 0))
                throw new ArgumentException("deck_weights needs one positive weight for every deck of the pool.");
            double sum = given.Values.Sum();
            return decks.Select(d => given[d.Label] / sum).ToArray();
        }

        /// <summary>
        /// The seat's own deck comes from a low-discrepancy sequence over the seeds, so any run of consecutive seeds has
        /// close to its exact share of every deck; the opponent is drawn from the other decks by weight. fixedOwn: the
        /// own deck is already chosen.
        /// </summary>
        private static (ImportedDeck Primary, ImportedDeck Opponent) WeightedDeckPair(ImportedDeck[] decks, double[] weights, int seed, int fixedOwn)
        {
            int Pick(double u, int skip)
            {
                double left = u * (skip < 0 ? 1 : 1 - weights[skip]);
                int last = -1;
                for (int i = 0; i < weights.Length; i++)
                {
                    if (i == skip) continue;
                    last = i;
                    left -= weights[i];
                    if (left < 0) break;
                }
                return last;
            }
            double golden = seed * 0.6180339887498949;
            int own = fixedOwn >= 0 ? fixedOwn : Pick(golden - Math.Floor(golden), -1);
            return (decks[own], decks[Pick(SeedUnit(seed, 0xD1B54A32D192ED03UL), own)]);
        }

        private static ImportedDeck[] ReadPrimaryDecks(ImportedDeck[] decks, string selection, bool mayRepeat)
        {
            if (string.IsNullOrWhiteSpace(selection)) return null;
            string content = selection.StartsWith('@') ? File.ReadAllText(V7Path(selection[1..])) : selection;
            string[] names = content.TrimStart().StartsWith('[') ? JsonSerializer.Deserialize<string[]>(content)
                : content.Split([',', '\r', '\n'], StringSplitOptions.TrimEntries | StringSplitOptions.RemoveEmptyEntries);
            if (names is not { Length: > 0 }) throw new ArgumentException("primary_decks contains no deck names.");
            var subset = names.Select(name => Array.Find(decks, d => d.Label == name)
                ?? (name == ClockMojibakeEgg ? Array.Find(decks, d => d.Label == ClockEgg) : null)
                ?? throw new ArgumentException($"Unknown primary_decks deck '{name}'. Use the exact deck label.")).ToArray();
            // Repeated names give archetypes with different numbers of lists the same share (weighted deals only).
            if (!mayRepeat && subset.Distinct().Count() != subset.Length)
                throw new ArgumentException("primary_decks contains duplicate deck names.");
            return subset;
        }
    }

    private static string AutoModelPaths(string paths) => string.Join("|", paths.Split('|').Select(V7Path));

    private static MetaPlaySettings AutoExpertSettings(Dictionary<string, string> options, BrainOptions brain)
    {
        string uni = AutoModelPaths(V7Required(options, "unistone"));
        options["unistone"] = uni;
        options.TryAdd("hmix", "0.35");
        options.TryAdd("nscale", "55");
        options.TryAdd("sreply", "minimax");
        options.TryAdd("tf_blend", "0.85");
        options.TryAdd("mull", "1");
        return ReadMetaPlaySettings(options, opponent: false, logSamples: false, brain, "fast");
    }

    private static MetaPlaySettings AutoOpponentSettings(Dictionary<string, string> options, BrainOptions brain, bool v5)
    {
        if (v5)
        {
            V5PathGuard.OnV5Entry("AutoOpponentSettings.v5");
            options.TryAdd("opp_meta_spec", V7Baseline("p3702-net-v5-full", "meta"));
            options.TryAdd("opp_tf", V7Baseline("p3702-tf-v5-full", "tf"));
        }
        else options["opp_unistone"] = AutoModelPaths(V7Required(options, "opp_unistone"));
        return V7SearchOpponent(options, brain, v5 ? "medium" : "fast");
    }

    private static MetaPlaySettings CreateTruncOppSettings(string oppMode, string budgetName,
        Dictionary<string, string> options, BrainOptions brain)
    {
        if (oppMode == "self") return null;
        var budget = ResolveSearchBudget(budgetName, brain);
        switch (oppMode)
        {
            case "v63fast":
                return new MetaPlaySettings(null, 0.35, 55.0, "minimax", true, null, 0.85, budget, null, null,
                    UniEns: UniStoneEnsemble.Load(AutoModelPaths(options.GetValueOrDefault("v63_unistone", DefaultV63UniStone))));
            case "v5fast":
                V5PathGuard.OnV5Entry("CreateTruncOppSettings.v5fast");
                return new MetaPlaySettings(MetaSearchEnsemble.Load(V7Baseline("p3702-net-v5-full", "meta")),
                    0.35, 55.0, "minimax", true, MetaTransformerEnsemble.Load(V7Baseline("p3702-tf-v5-full", "tf")),
                    0.85, budget, null, null);
            default:
                throw new ArgumentException("Expected trunc_opp=self, v63fast, or v5fast.");
        }
    }

    private static string ReadTruncOppBudget(Dictionary<string, string> options)
    {
        string budget = options.GetValueOrDefault("trunc_opp_budget", "trunc_fast").ToLowerInvariant();
        if (budget.Length == 0) throw new ArgumentException("Expected a named trunc_opp_budget.");
        _ = ResolveSearchBudget(budget, null);
        return budget;
    }

    private static int ReadTruncLethalK(Dictionary<string, string> options)
    {
        int lethalK = V7Int(options, "trunc_lethal_k", 0);
        if (lethalK is < 0 or > ushort.MaxValue)
            throw new ArgumentException("Expected trunc_lethal_k in 0..65535.");
        return lethalK;
    }

    internal static bool ShouldRunReply(string gate, double rootValue, int ownEffHp, int enemyBoardAtk,
        int enemyBoardCount, int enemyMana) => gate switch
        {
            "always" => true,
            "threat" => rootValue < 0.0 || enemyBoardAtk >= 5 || enemyBoardCount >= 2
                || ownEffHp <= (long)enemyBoardAtk + enemyMana + 6,
            _ => throw new ArgumentException("Invalid AutoStone reply_gate. Expected always or threat.")
        };

    private static AutoSearchOptions AutoSearch(Dictionary<string, string> options, bool duel = false)
    {
        bool Flag(string name, bool fallback = false) => V7Int(options, name, fallback ? 1 : 0) switch
        {
            0 => false,
            1 => true,
            _ => throw new ArgumentException($"Expected {name}=0 or 1.")
        };
        bool twoLayer = Flag("two_layer");
        int k = V7Int(options, "rollout_k", 1);
        string searchMode = options.GetValueOrDefault("search_mode", k > 1 ? "gumbel" : "legacy").ToLowerInvariant();
        bool beamEv = searchMode == "beam_ev";
        int evRerankTop = V7Int(options, "ev_rerank_top", 0);
        if (evRerankTop is < 0 or > 32)
            throw new ArgumentException("Expected ev_rerank_top in 0..32.");
        string evPick = options.GetValueOrDefault("ev_pick", "argmax").ToLowerInvariant();
        if (evPick is not ("argmax" or "softmax"))
            throw new ArgumentException("Expected ev_pick=argmax or softmax.");
        if (evPick == "softmax" && evRerankTop <= 0)
            throw new ArgumentException("ev_pick=softmax requires ev_rerank_top > 0.");
        double evPickTemp = 0.02;
        if (options.TryGetValue("ev_pick_temp", out var evPickTempText) &&
            !double.TryParse(evPickTempText, NumberStyles.Float, CultureInfo.InvariantCulture, out evPickTemp))
            throw new ArgumentException("Expected a number for ev_pick_temp.");
        if (evPick == "softmax" && (!double.IsFinite(evPickTemp) || evPickTemp <= 0))
            throw new ArgumentException("Expected finite ev_pick_temp > 0 for ev_pick=softmax.");
        int reuse = V7Int(options, "plan_reuse", duel && (beamEv || k > 1) ? 1 : 0);
        string qAgg = options.GetValueOrDefault("q_agg", "max").ToLowerInvariant();
        if (qAgg is not ("max" or "mean" or "world2max" or "world2max_lethal"))
            throw new ArgumentException("Invalid AutoStone q_agg. Expected max, mean, world2max, or world2max_lethal.");
        string eotEval = options.GetValueOrDefault("eot_eval", "neural");
        string clockMode = options.GetValueOrDefault("clock_mode", "off").ToLowerInvariant();
        double clockLambda = V7Double(options, "clock_lambda", 0);
        if (clockMode is not ("off" or "add" or "only") || !Nonnegative(clockLambda))
            throw new ArgumentException("Expected clock_mode=off, add, or only and a finite, nonnegative clock_lambda.");
        if (clockMode != "off" && eotEval != "delta")
            throw new ArgumentException("Active clock_mode requires eot_eval=delta.");
        if (beamEv && clockMode != "off")
            throw new ArgumentException("search_mode=beam_ev requires clock_mode=off.");
        if (clockMode != "off" && (searchMode != "gumbel" || k <= 1))
            throw new ArgumentException("Active clock_mode requires search_mode=gumbel and rollout_k > 1.");
        string qNorm = options.GetValueOrDefault("q_norm", eotEval == "delta" ? "minmax" : "none").ToLowerInvariant();
        if (eotEval == "delta" && qNorm == "none")
            throw new ArgumentException("eot_eval=delta requires q_norm=minmax.");
        double qNormEps = V7Double(options, "q_norm_eps", 0.01);
        if (qNorm is not ("none" or "minmax") || !double.IsFinite(qNormEps) || qNormEps <= 0)
            throw new ArgumentException("Expected q_norm=none or minmax and a finite, positive q_norm_eps.");
        double planScale = V7Double(options, "plan_scale", 0.40);
        if (!double.IsFinite(planScale) || planScale < 0)
            throw new ArgumentException("Expected a finite, nonnegative plan_scale.");
        int replyUpdateQ = V7Int(options, "reply_update_q", 0);
        string replyGate = options.GetValueOrDefault("reply_gate", "always");
        if (replyGate is not ("always" or "threat"))
            throw new ArgumentException("Invalid AutoStone reply_gate. Expected always or threat.");
        var search = new AutoSearchOptions(k, V7Double(options, "rollout_temp", 0.7),
            V7Int(options, "reply_top", 4), V7Int(options, "reply_w", 0),
            searchMode,
            Math.Max(1, V7Int(options, "gumbel_m", 8)), options.ContainsKey("gumbel_scale") ? V7Double(options, "gumbel_scale", 0) : null,
            V7Double(options, "gumbel_cvisit", 10), V7Double(options, "gumbel_cscale", 0.5),
            reuse == 1, V7Int(options, "lethal_k", k > 1 ? 64 : 0), qAgg,
            options.GetValueOrDefault("reply_mode", "neural"), V7Int(options, "reply_nodes", 48),
            V7Double(options, "reply_beta", 0.25), V7Double(options, "reply_blend", 1.0), replyUpdateQ == 1, replyGate,
            qNorm, qNormEps, eotEval,
            options.GetValueOrDefault("v63_unistone", DefaultV63UniStone), V7Double(options, "v63_hmix", 0.35),
            V7Double(options, "v63_nscale", 55.0), V7Double(options, "v63_tf_blend", 0.85),
            V7Double(options, "eot_h_lambda", 0.0), options.GetValueOrDefault("sibling_log", "off"),
            options.GetValueOrDefault("sibling_teacher", "none"), V7Double(options, "delta_v_beta", 0.0),
            TwoLayer: twoLayer, RootDedupePos: Flag("root_dedupe_pos", twoLayer), AntiOptimism: Flag("anti_optimism", twoLayer),
            IntentSearch: Flag("intent_search", twoLayer), PlanEval: Flag("plan_eval", twoLayer),
            ThreatEval: Flag("threat_eval", twoLayer), DefenseFallback: Flag("defense_fallback", twoLayer),
            DeckPlans: options.GetValueOrDefault("deck_plans", ""), ExplainLog: options.GetValueOrDefault("explain_log", ""),
            PlanScale: planScale, ExactLethal: Flag("exact_lethal", twoLayer),
            TrailingHp: Flag("trailing_hp", twoLayer), BlunderGuards: Flag("blunder_guards", twoLayer),
            ClockMode: clockMode, ClockLambda: clockLambda, ClockDisableDeckSetup: Flag("clock_disable_deck_setup"),
            BeamW: BeamOption("beam_w", 8), BeamBoostW: BeamOption("beam_boost_w", 12),
            BeamBranch: BeamOption("beam_branch", 4, 32), BeamTopK: BeamOption("beam_top_k", 8),
            EvWorlds: beamEv || evRerankTop > 0 ? BoundedEvOption("ev_worlds", 12, 64) : 12,
            EvRerankTop: evRerankTop, EvRerankRollout: Flag("ev_rerank_rollout"),
            EvPick: evPick, EvPickTemp: evPickTemp, EndTurnCompletion: Flag("end_turn_completion"),
            ChoiceCoverMax: Math.Max(0, V7Int(options, "choice_cover_max", 4)),
            EvPriorLambda: ReadEvPriorLambda(options, "ev_prior_lambda", 0.0),
            EvPriorSame: Math.Max(0, V7Int(options, "ev_prior_same", 0)), EvPriorSure: ReadEvPriorLambda(options, "ev_prior_sure", 0.0),
            EvPriorSmooth: ReadEvPriorLambda(options, "ev_prior_smooth", 0.0), OrderFix: ReadOrderFix(options, "order_fix"),
            // Enable the Gumbel fixes for per-step penalties and lines over 16 steps. Set to 0 for legacy behavior.
            SearchFixes: options.GetValueOrDefault("search_fixes", "1") switch { "1" => true, "0" => false,
                _ => throw new ArgumentException("Expected search_fixes=0 or 1.") },
            EvDiagLog: options.GetValueOrDefault("ev_diag_log", ""), DeterministicSearch: Flag("deterministic_search"),
            TurnSearch: V7Int(options, "turn_search", 0), TurnPrior: V7Double(options, "turn_prior", 0.02),
            TurnMinP: V7Double(options, "turn_minp", 0.02), TurnMargin: V7Double(options, "turn_margin", 0.10),
            TurnWorlds: V7Int(options, "turn_worlds", 3), TurnFinal: V7Int(options, "turn_final", 8),
            TurnHalving: V7Int(options, "turn_halving", 0) == 1, TurnAfter: V7Int(options, "turn_after", 1), TurnSwap: Math.Max(0, V7Int(options, "turn_swap", 0)),
            ReplyHands: ReadReplyHands(options), ReplyDraws: V7Int(options, "reply_draws", 4), ReplyLines: V7Int(options, "reply_lines", 4),
            ReplyShare: V7Double(options, "reply_share", 1), ReplyOwnView: options.GetValueOrDefault("reply_view", "enemy") switch
            {
                "own" => true, "enemy" => false, _ => throw new ArgumentException("Expected reply_view=own or enemy.")
            });
        if (search.ReplyHands != "" && (evRerankTop <= 0 || search.ReplyDraws < 1 || search.ReplyLines < 2 || !UnitInterval(search.ReplyShare)))
            throw new ArgumentException("reply_hands needs ev_rerank_top > 0, reply_draws >= 1, reply_lines >= 2 and reply_share in 0..1.");
        if (search.TurnSearch < 0 || search.TurnSearch > 0 && (evRerankTop <= 0 || search.TurnMinP <= 0 || search.TurnWorlds < 1 || search.TurnFinal < 1 || search.TurnAfter < 1))
            throw new ArgumentException("turn_search > 0 requires ev_rerank_top > 0 and positive turn_minp, turn_worlds and turn_final.");
        if (search.EvPriorSmooth > 0 && search.EvPriorLambda <= 0) throw new ArgumentException("ev_prior_smooth > 0 requires ev_prior_lambda > 0.");
        if (search.EvRerankRollout && search.EvRerankTop <= 0)
            throw new ArgumentException("ev_rerank_rollout=1 requires ev_rerank_top > 0.");
        if (evRerankTop > 0 && (searchMode != "gumbel" || search.SiblingLog != "off" || clockMode != "off" ||
            search.ReplyMode == "trunc_crn" || search.EotEval is not ("neural" or "delta")))
            throw new ArgumentException("Positive ev_rerank_top requires search_mode=gumbel, sibling_log=off, " +
                "clock_mode=off, eot_eval=neural or delta, and cannot use reply_mode=trunc_crn.");
        if (beamEv && (search.SiblingLog != "off" || search.ReplyMode == "trunc_crn" ||
            search.EotEval is not ("neural" or "delta")))
            throw new ArgumentException("search_mode=beam_ev requires sibling_log=off, eot_eval=neural or delta, and cannot use reply_mode=trunc_crn.");
        if (search.DeckPlans.Length > 0) _ = TwoLayerPlanBook.Load(search.DeckPlans);
        search = search with
        {
            // Defaults are the rules our models train with; an r12a opponent needs opp_placement_rule=0 opp_quest_keep=all.
            PlacementRule = ReadPlacementRule(options, "placement_rule", 1),
            QuestKeep = ReadQuestKeep(options, "quest_keep", "v2"),
            MullMode = ReadMullMode(options, "mull_mode", "policy"),
            // Value-mode games also record the chosen keep set as per-card steps (no OldLogProb): distillation targets.
            MullRecord = options.GetValueOrDefault("mull_record", "0") == "1",
            MullOpp = ReadMullOpp(options, "mull_opp", duel ? "bayes" : "true"),
            MullHide = V7Double(options, "mull_hide", 0),
        };
        if (search.ReplyMode == "trunc_crn")
        {
            search = search with
            {
                TruncPlies = V7Int(options, "trunc_plies", 2), TruncWorlds = V7Int(options, "trunc_worlds", 8),
                TruncRolloutK = V7Int(options, "trunc_rollout_k", 1), TruncTemp = V7Double(options, "trunc_temp", 0.0),
                TruncLethalK = ReadTruncLethalK(options),
                TruncOpp = options.GetValueOrDefault("trunc_opp", "self").ToLowerInvariant(),
                TruncOppBudget = ReadTruncOppBudget(options), TruncMargin = V7Double(options, "trunc_margin", 0.0)
            };
            if (search.TruncOpp is not ("self" or "v63fast" or "v5fast"))
                throw new ArgumentException("Expected trunc_opp=self, v63fast, or v5fast.");
            if (!UnitInterval(search.TruncMargin))
                throw new ArgumentException("Expected finite trunc_margin in 0..1.");
            if (search.TruncPlies < 1 || search.TruncWorlds < 1 || search.TruncRolloutK > ushort.MaxValue
                || !Nonnegative(search.TruncTemp) || (k > 1 && search.SearchMode != "gumbel"))
                throw new ArgumentException("Invalid trunc_crn options. Expected positive plies and worlds, finite nonnegative temperature, and Gumbel search.");
        }
        if (k is < 1 or > ushort.MaxValue || search.LethalK is < 0 or > ushort.MaxValue
            || search.SearchMode is not ("legacy" or "gumbel" or "beam_ev") || reuse is not (0 or 1)
            || !Nonnegative(search.RolloutTemp) || search.ReplyTop < 0 || search.ReplyWorlds < 0
            || !Nonnegative(search.GumbelScale ?? 0) || !Nonnegative(search.GumbelCVisit) || !Nonnegative(search.GumbelCScale))
            throw new ArgumentException("Invalid AutoStone search options.");
        double maxReplyBlend = search.ReplyMode == "neural_delta" ? 4 : 1;
        if (search.ReplyMode is not ("none" or "neural" or "beam" or "v63_minimax" or "neural_delta" or "trunc_crn")
            || search.ReplyNodes is < 1 or > 1000
            || !UnitInterval(search.ReplyBeta) || !Nonnegative(search.ReplyBlend) || search.ReplyBlend > maxReplyBlend
            || replyUpdateQ is not (0 or 1))
            throw new ArgumentException("Invalid AutoStone reply options.");
        if (search.EotEval is not ("neural" or "neural_h" or "v63_static" or "v63_fast" or "v63_deep" or "delta")
            || !double.IsFinite(search.EotHLambda)
            || !Nonnegative(search.V63HMix) || !Nonnegative(search.V63NnScale) || !Nonnegative(search.V63TfBlend))
            throw new ArgumentException("Invalid AutoStone v63 options.");
        if (search.SiblingLog is not ("off" or "first" or "all") ||
            search.SiblingTeacher is not ("none" or "h" or "v63_static" or "v63_deep" or "all" or "v63_minimax" or "all_minimax"
                or "neural_reply" or "all_neural_reply") ||
            !double.IsFinite(search.DeltaVBeta))
            throw new ArgumentException("Invalid sibling_log, sibling_teacher, or delta_v_beta.");
        if (k > 1 && search.SearchMode == "legacy" && (eotEval == "delta" || search.SiblingLog != "off"))
            throw new ArgumentException("Delta evaluation and sibling logging require search_mode=gumbel.");
        return search;

        int BeamOption(string name, int fallback, int max = 64) =>
            beamEv ? BoundedEvOption(name, fallback, max) : fallback;

        int BoundedEvOption(string name, int fallback, int max)
        {
            int value = V7Int(options, name, fallback);
            if (value < 1 || value > max) throw new ArgumentException($"Expected {name} in 1..{max}.");
            return value;
        }

        static bool Nonnegative(double value) => double.IsFinite(value) && value >= 0;
        static bool UnitInterval(double value) => value >= 0 && value <= 1;
    }

    private static double ReadEvPriorLambda(Dictionary<string, string> options, string key, double fallback)
    {
        string message = $"Expected a finite, nonnegative {key}.";
        double value;
        try { value = V7Double(options, key, fallback); }
        catch (FormatException error) { throw new ArgumentException(message, error); }
        if (!double.IsFinite(value) || value < 0) throw new ArgumentException(message);
        return value;
    }

    // Per-thread UTF-8 buffer: a game record is ~1 MB, and serialising it to a string put two copies (UTF-16 string,
    // then the encoded bytes) on the large-object heap per game, which drove frequent gen-2 collections.
    [ThreadStatic] private static System.Buffers.ArrayBufferWriter<byte> autoWriteBuffer;
    [ThreadStatic] private static Utf8JsonWriter autoWriteJson;
    private static readonly byte[] AutoNewLine = System.Text.Encoding.UTF8.GetBytes(Environment.NewLine);

    private static readonly bool AutoStringWrite = Environment.GetEnvironmentVariable("AUTOSTONE_STRING_WRITE") == "1";
    private static readonly bool AutoJsonCheck = Environment.GetEnvironmentVariable("AUTOSTONE_JSON_CHECK") == "1";
    private static long jsonChecks;

    // How often each check mode compared the fast way with the old one; a difference would have thrown. Silent without a check mode.
    private static void ReportChecks()
    {
        (string Name, long Count)[] checks = [("fair_view", FairViewChecks), ("hand_index", HandIndexChecks),
            ("own_ledger", OwnDeckLedger.Checks), ("deck_posterior", PosteriorChecks), ("json", jsonChecks),
            ("card_pools", OfflineCardPools.Checks)];
        if (checks.Any(c => c.Count > 0))
            Console.Error.WriteLine("checks without a difference: " + string.Join(" ", checks.Select(c => $"{c.Name}={c.Count}")));
    }
    private static readonly Lazy<JsonSerializerOptions> PlainCompactJson = new(() => CompactRolloutJson(PlainJson));

    // PPO still indexes events by cursor for Delta6 and the next-turn reply target.
    // Keep every event, its order and those labels. Only trim the serialized copy.
    private static JsonSerializerOptions CompactRolloutJson(JsonSerializerOptions plain = null)
    {
        var resolver = new DefaultJsonTypeInfoResolver();
        resolver.Modifiers.Add(info =>
        {
            if (info.Type != typeof(AutoEvent)) return;
            for (int i = info.Properties.Count - 1; i >= 0; i--)
                if (info.Properties[i].Name is nameof(AutoEvent.SourceCardId) or nameof(AutoEvent.TargetCardId)
                    or nameof(AutoEvent.TurnStep) or nameof(AutoEvent.TargetSide))
                    info.Properties.RemoveAt(i);
        });
        return new JsonSerializerOptions(plain ?? AutoJson) { TypeInfoResolver = resolver };
    }

    private static void AutoWrite<T>(StreamWriter output, T game, JsonSerializerOptions options = null)
    {
        options ??= AutoJson;
        if (AutoStringWrite)
        {
            string line = JsonSerializer.Serialize(game, options);
            lock (output)
            {
                output.WriteLine(line);
                output.Flush();
            }
            return;
        }
        var buffer = autoWriteBuffer ??= new System.Buffers.ArrayBufferWriter<byte>(1 << 20);
        buffer.ResetWrittenCount();
        var json = autoWriteJson ??= new Utf8JsonWriter(buffer);
        json.Reset(buffer);
        JsonSerializer.Serialize(json, game, options);
        json.Flush();
        if (AutoJsonCheck)
        {
            if (!buffer.WrittenSpan.SequenceEqual(JsonSerializer.SerializeToUtf8Bytes(game,
                    ReferenceEquals(options, AutoJson) ? PlainJson : PlainCompactJson.Value)))
                throw new InvalidOperationException("The float array writer changed a game record.");
            Interlocked.Increment(ref jsonChecks);
        }
        lock (output)
        {
            output.Flush();
            output.BaseStream.Write(buffer.WrittenSpan);
            output.BaseStream.Write(AutoNewLine);
            output.BaseStream.Flush();
        }
    }

    private static int AutoCollectExpert(Dictionary<string, string> options, AutoRun run, Action<AutoGame> collect)
    {
        var settings = AutoExpertSettings(options, run.Brain);
        bool privileged = options.GetValueOrDefault("include_privileged", "1") == "1";
        int completed = 0;
        run.Play(1, (_, seed, seat, _, primary, opponent) =>
        {
            try
            {
                var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
                var trace = new AutoMatchTrace(seed, deck1, deck2, run.Brain, captureOpening: true, privileged);
                var match = MetaPlayMatch(deck1, deck2, seed, run.Meta, settings, settings, 0, 0, false, false, run.Brain,
                    observeDecision: (game, legal, task) => { trace.BeforeEndTurn(game, legal, task); trace.BeforeTask(game, legal, task, record: true); },
                    beforeDecision: trace.BeforeDecision, afterTask: trace.AfterTask, observeCandidates: trace.Candidates);
                collect(new AutoGame(seed, seat, primary.Label, opponent.Label, match.Winner, match.Turns, trace.Openings,
                    trace.EotSamples.ToArray(), trace.Steps.ToArray(), trace.Log(1).All(), trace.Log(2).All(),
                    trace.SiblingGroups.Count > 0 ? trace.SiblingGroups.ToArray() : null,
                    trace.TurnsSeat1, trace.TurnsSeat2, trace.MissedFreeDamageSeat1, trace.MissedFreeDamageSeat2));
                Interlocked.Increment(ref completed);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"seed {seed} seat {seat}: {error.GetType().Name}: {error.Message}");
            }
        });
        return completed;
    }

    public static int AutoStoneExpertCollect(string[] args)
    {
        var options = V7Options(args);
        var run = new AutoRun(options, seeds: 1);
        using var output = V7Output(V7Required(options, "out"));
        int games = AutoCollectExpert(options, run, game => AutoWrite(output, game));
        Console.WriteLine(JsonSerializer.Serialize(new { games, errors = run.Games - games }));
        return games > 0 ? 0 : 1;
    }

    private static (int Winner, int Turns) AutoPlayMatch(AutoRun run, int seed, int seat,
        ImportedDeck primary, ImportedDeck opponent, AutoMatchTrace trace, AutoStoneSeatPolicy learner,
        AutoStoneSeatPolicy other, MetaPlaySettings settings, bool record, bool recordOther = false,
        AutoAutopsyTracker autopsy = null, Action<Game, List<PlayerTask>, PlayerTask> observeDecision = null,
        Func<Game, List<PlayerTask>, bool> stopBeforeDecision = null, Action<Game> observeAfterTask = null,
        AutoExternalSeat external = null)
    {
        if (settings != null)
        {
            var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
            var match = MetaPlayMatch(deck1, deck2, seed, run.Meta, seat == 1 ? null : settings,
                seat == 1 ? settings : null, 0, 0, false, false, run.Brain,
                (game, _, legal) => learner.Choose(game, legal, record), seat,
                (game, legal, task) =>
                {
                     trace.BeforeEndTurn(game, legal, task);
                    trace.BeforeTask(game, legal, task, record && task.Controller.PlayerId == seat);
                    autopsy?.ObserveDecision(game, legal, task);
                    observeDecision?.Invoke(game, legal, task);
                },
                trace.BeforeDecision, autopsy == null && observeAfterTask == null ? trace.AfterTask : game =>
                {
                    trace.AfterTask(game);
                    autopsy?.AfterTask(game);
                    observeAfterTask?.Invoke(game);
                }, allowSearchFallback: false, stopBeforeDecision: stopBeforeDecision);
            return (match.Winner, match.Turns);
        }

        var live = CreateGame(primary, opponent, seat, seed, run.Meta);
        for (int step = 0; live.State != State.COMPLETE; step++)
        {
            AutoWatchdog.Step(live, step);
            long t0 = AutoStoneProfile.Stamp();
            var legal = Legal(live, step);
            AutoStoneProfile.Add(ref AutoStoneProfile.LegalTicks, t0);
            t0 = AutoStoneProfile.Stamp();
            trace.BeforeDecision(live);
            AutoStoneProfile.Add(ref AutoStoneProfile.TraceDecisionTicks, t0);
            if (stopBeforeDecision?.Invoke(live, legal) == true) break;
            bool ours = legal[0].Controller.PlayerId == seat;
            bool capture = record && (ours || recordOther);
            var task = !ours && external != null ? external.Choose(live, legal) : (ours ? learner : other).Choose(live, legal, capture);
            external?.Observe(live, task);
            t0 = AutoStoneProfile.Stamp();
            trace.BeforeEndTurn(live, legal, task);
            AutoStoneProfile.Add(ref AutoStoneProfile.EndTurnTicks, t0);
            t0 = AutoStoneProfile.Stamp();
            trace.BeforeTask(live, legal, task, capture);
            AutoStoneProfile.Add(ref AutoStoneProfile.TraceBeforeTicks, t0);
            autopsy?.ObserveDecision(live, legal, task);
            observeDecision?.Invoke(live, legal, task);
            t0 = AutoStoneProfile.Stamp();
            Apply(live, task);
            AutoStoneProfile.Add(ref AutoStoneProfile.ApplyTicks, t0);
            t0 = AutoStoneProfile.Stamp();
            trace.AfterTask(live);
            AutoStoneProfile.Add(ref AutoStoneProfile.TraceAfterTicks, t0);
            autopsy?.AfterTask(live);
            observeAfterTask?.Invoke(live);
        }
        return (Winner(live), live.Turn);
    }

    private sealed class AutoDisposeAll(IEnumerable<IDisposable> items) : IDisposable
    {
        public void Dispose()
        {
            foreach (var item in items) item.Dispose();
        }
    }

    public static int AutoStoneRollout(string[] args)
    {
        var options = V7Options(args);
        int groups = V7Int(options, "group_k", 1), lethalMs = V7Int(options, "lethal_ms", 0);
        int mullDraws = V7Int(options, "mull_draws", 4);
        double temp = V7Double(options, "temp", 1);
        if (groups is < 1 or > 8 || lethalMs < 0 || !double.IsFinite(temp) || temp < 0)
            throw new ArgumentException("Expected group_k in 1..8 and nonnegative lethal_ms and temp.");
        if (mullDraws < 1) throw new ArgumentException("Expected mull_draws >= 1.");
        var search = AutoSearch(options);
        double oppEvPriorLambda = ReadEvPriorLambda(options, "opp_ev_prior_lambda", search.EvPriorLambda);
        string outPath = V7Required(options, "out");
        if (!string.IsNullOrEmpty(search.EvDiagLog)) AutopsyCheckOutputPaths(outPath, search.EvDiagLog);
        string spec = options.GetValueOrDefault("opp_model", "self");
        bool self = spec.Equals("self", StringComparison.OrdinalIgnoreCase);
        if (options.GetValueOrDefault("deck_swap", "0") == "1") throw new ArgumentException("deck_swap is for duels only.");
        var otherSearch = self ? search : search with { EvPriorLambda = oppEvPriorLambda, EvDiagLog = "",
            PlacementRule = ReadPlacementRule(options, "opp_placement_rule", search.PlacementRule),
            QuestKeep = ReadQuestKeep(options, "opp_quest_keep", search.QuestKeep),
            MullMode = ReadMullMode(options, "opp_mull_mode", search.MullMode), MullRecord = false };
        var run = new AutoRun(options, seeds: 1);
        var v63 = AutoV63Context.Create(search, run.Brain);
        var truncOpp = AutoTruncOppContext.Create(search, options, run);
        var teach = AutoTeachOptions.Read(options, search);
        var model = AutoRolloutModel(V7Required(options, "model"));
        using var modelScope = (IDisposable)model;
        bool v5 = spec.Equals("v5", StringComparison.OrdinalIgnoreCase);
        bool v6 = spec.Equals("v6fast", StringComparison.OrdinalIgnoreCase);
        var settings = v5 || v6 ? AutoOpponentSettings(options, run.Brain, v5) : null;
        if (search.DeterministicSearch && settings?.MctsCfg is { } mcts) mcts.MaxMs = 0;
        // opp_model may list several neural opponents ("gpu:...|gpu:..."); opp_schedule then names one per seed
        // (indices into that list, in seed order from first), so each seed meets its own historical checkpoint.
        var otherModels = self || settings != null ? []
            : spec.Split('|').Select(AutoOpponentModel).ToArray();
        using var otherModelsScope = new AutoDisposeAll(otherModels.OfType<IDisposable>());
        // Parallel to opp_model, not opp_schedule. Resolve once before starting any games.
        AutoSearchOptions[] opponentRules = null;
        if (options.TryGetValue("opp_rules", out var rulesText))
        {
            var rows = rulesText.Split(',');
            if (rows.Length != otherModels.Length)
                throw new ArgumentException("opp_rules needs one placement:quest:mull triple per opponent model.");
            opponentRules = rows.Select(row =>
            {
                var parts = row.Split(':');
                if (parts.Length != 3 || parts.Any(string.IsNullOrWhiteSpace))
                    throw new ArgumentException($"Invalid opp_rules entry '{row}', expected placement:quest:mull.");
                var fields = new Dictionary<string, string> {
                    ["placement"] = parts[0], ["quest"] = parts[1], ["mull"] = parts[2] };
                return otherSearch with {
                    PlacementRule = ReadPlacementRule(fields, "placement", otherSearch.PlacementRule),
                    QuestKeep = ReadQuestKeep(fields, "quest", otherSearch.QuestKeep),
                    MullMode = ReadMullMode(fields, "mull", otherSearch.MullMode) };
            }).ToArray();
        }
        int[] oppSchedule = options.TryGetValue("opp_schedule", out var scheduleText)
            ? scheduleText.Split(',').Select(t => int.Parse(t, CultureInfo.InvariantCulture)).ToArray() : null;
        search.RequireClockHead(model);
        foreach (var opp in otherModels) search.RequireClockHead(opp);
        if (search.MullOpp == "true" && (model.MullDecks > 0 || otherModels.Any(m => m.MullDecks > 0)))
            foreach (var deck in run.Decks) MullDecks.Table.Id(deck.Label);  // every deck needs a row
        if (otherModels.Length > 1 && oppSchedule == null)
            throw new ArgumentException("Several opp_model entries need opp_schedule.");
        if (oppSchedule != null && (oppSchedule.Length != run.Games / 2
            || oppSchedule.Any(i => i < 0 || i >= otherModels.Length)))
            throw new ArgumentException($"opp_schedule needs one index in 0..{otherModels.Length - 1} per seed.");
        var pbrs = options.TryGetValue("pbrs_unistone", out var pbrsSpec)
            ? UniStoneEnsemble.Load(AutoModelPaths(pbrsSpec)) : null;
        bool privileged = options.GetValueOrDefault("include_privileged", "1") == "1";
        bool recordReplay = options.GetValueOrDefault("replay", "1") == "1";
        bool recordOutcomes = options.GetValueOrDefault("outcomes", "0") == "1";
        bool compactEvents = options.GetValueOrDefault("compact_events", "0") == "1";
        var rolloutJson = compactEvents ? CompactRolloutJson() : AutoJson;
        bool measureMissedDamage = options.GetValueOrDefault("measure_missed_damage", "1") == "1";
        string modelTag = options.GetValueOrDefault("model_tag"), patchTag = options.GetValueOrDefault("patch");
        AutoHandSourceStats.Reset();
        using var output = V7Output(outPath);
        int games = 0;
        long steps = 0;
        long turnsSeat1 = 0, turnsSeat2 = 0, missedFreeDamageSeat1 = 0, missedFreeDamageSeat2 = 0;
        var rootCoverage = new int[checked(run.Games * groups)];
        AutoWatchdog watchdog = null;
        int Finish()
        {
            int errors = run.Games * groups - Volatile.Read(ref games);
            AutoStoneProfile.Write("autostone-rollout");
            ReportChecks();
            Console.WriteLine(JsonSerializer.Serialize(new { games = Volatile.Read(ref games), errors,
                steps = Interlocked.Read(ref steps), mull_draws = mullDraws,
                TurnsSeat1 = Interlocked.Read(ref turnsSeat1), TurnsSeat2 = Interlocked.Read(ref turnsSeat2),
                measured_missed_damage = measureMissedDamage,
                MissedFreeDamageSeat1 = Interlocked.Read(ref missedFreeDamageSeat1),
                MissedFreeDamageSeat2 = Interlocked.Read(ref missedFreeDamageSeat2),
                max_distinct_search_roots = rootCoverage.DefaultIfEmpty().Max(),
                limit_games = watchdog.Limited, stuck_games = watchdog.Hung,
                hand_sources = model.UsesHandTokens ? AutoHandSourceStats.Snapshot() : null }));
            return games > 0 ? 0 : 1;
        }
        using var watchdogScope = watchdog = new AutoWatchdog(options, outPath, run.Games * groups, Finish);
        run.Play(groups, (index, seed, seat, group, primary, opponent) =>
        {
            AutoStoneProfile.FirstGame();
            long gameStarted = AutoStoneProfile.Stamp();
            var slot = watchdog.Begin(seed, seat, group);
            try
            {
                var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
                bool handLabels = options.GetValueOrDefault("include_hand_labels", "0") == "1";
                int deal = AutoRun.DealSeed(seed, seat, primary, opponent, self);
                var trace = new AutoMatchTrace(deal, deck1, deck2, run.Brain, captureOpening: true, privileged, pbrs)
                {
                    UsesHandTokens = model.UsesHandTokens, HandLabels = handLabels,
                    MeasureMissedDamage = measureMissedDamage,
                    Replay = recordReplay ? new AutoReplayRecorder() : null, PlacementRule = search.PlacementRule,
                    Outcomes = recordOutcomes ? new AutoOutcomeRecorder() : null,
                };
                slot.Dump = reason => JsonSerializer.Serialize(new
                {
                    Seed = seed, Seat = seat, GroupId = group, Primary = primary.Label, Opponent = opponent.Label,
                    Reason = reason, Step = slot.Step, Turn = slot.Turn,
                    Replay = trace.Replay?.Build(run, modelTag, patchTag, model.UsesHandTokens, handLabels, privileged, self,
                        search.PlacementRule, deal == seed ? null : deal),
                }, AutoJson);
                var learner = new AutoStoneSeatPolicy(model, deal, seat, primary, temp, lethalMs, search, trace, group, mullDraws,
                    v63, truncOpp: truncOpp) { Teach = teach?.Create(model, deal, seat, primary, trace, group) };
                int opponentIndex = oppSchedule == null ? 0 : oppSchedule[seed - run.First];
                var otherModel = otherModels.Length == 0 ? null : otherModels[opponentIndex];
                var other = settings != null ? null : new AutoStoneSeatPolicy(otherModel ?? model, deal, 3 - seat, opponent,
                    temp, lethalMs, opponentRules?[opponentIndex] ?? otherSearch, trace, group, mullDraws, v63, truncOpp: truncOpp)
                    { Teach = self ? teach?.Create(model, deal, 3 - seat, opponent, trace, group) : null };
                var (winner, turns) = AutoPlayMatch(run, deal, seat, primary, opponent, trace, learner, other, settings,
                    record: true, recordOther: self);
                long writeStarted = AutoStoneProfile.Stamp();
                AutoWrite(output, new AutoRolloutGame(seed, seat, group, primary.Label, opponent.Label, winner, turns,
                    trace.Openings, trace.EotSamples.ToArray(), trace.Steps.ToArray(), trace.Log(1).All(), trace.Log(2).All(),
                    trace.SiblingGroups.Count > 0 ? trace.SiblingGroups.ToArray() : null,
                    trace.TurnsSeat1, trace.TurnsSeat2,
                    measureMissedDamage ? trace.MissedFreeDamageSeat1 : null,
                    measureMissedDamage ? trace.MissedFreeDamageSeat2 : null,
                    trace.Replay?.Build(run, modelTag, patchTag, model.UsesHandTokens, handLabels, privileged, self,
                        search.PlacementRule, deal == seed ? null : deal), RolloutOutcomes(trace), compactEvents ? true : null), rolloutJson);
                AutoStoneProfile.Add(ref AutoStoneProfile.WriteTicks, writeStarted);
                Interlocked.Increment(ref games);
                Interlocked.Add(ref steps, trace.Steps.Count);
                Interlocked.Add(ref turnsSeat1, trace.TurnsSeat1);
                Interlocked.Add(ref turnsSeat2, trace.TurnsSeat2);
                Interlocked.Add(ref missedFreeDamageSeat1, trace.MissedFreeDamageSeat1);
                Interlocked.Add(ref missedFreeDamageSeat2, trace.MissedFreeDamageSeat2);
                rootCoverage[index] = Math.Max(learner.MaxDistinctSearchRoots, other?.MaxDistinctSearchRoots ?? 0);
                AutoStoneProfile.Add(ref AutoStoneProfile.GameTicks, gameStarted);
                AutoStoneProfile.Count(ref AutoStoneProfile.Games);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine($"seed {seed} seat {seat} group {group}: {error.GetType().Name}: {error.Message}");
                // Always with the stack: failed games are rare and a GPU rerun seldom replays the same game.
                if (error is not AutoGameLimitException) Console.Error.WriteLine(error);
                watchdog.Failed(slot, error);
            }
            finally
            {
                watchdog.End(slot);
            }
        });
        return Finish();
    }

    private sealed record AutoDuelGame(int Seed, int Seat, string Primary, string Opponent, int Winner, int Turns,
        int Steps, double? AvgDecisionMs, int LethalHits, int PlanReuseHits, int PlanReuseMisses, int LethalBoostHits,
        [property: JsonIgnore] long DecisionTicks, double? MaxDecisionMs = null, double? MaxTurnMs = null,
        double? AvgTurnMs = null, int? TimedTurns = null,
        [property: JsonIgnore(Condition = JsonIgnoreCondition.WhenWritingNull)] string Error = null,
        int TurnsSeat1 = 0, int TurnsSeat2 = 0, int MissedFreeDamageSeat1 = 0, int MissedFreeDamageSeat2 = 0,
        int Swap = 0);

    public static int AutoStoneDuel(string[] args) => AutoStoneDuelCore(args, mineHpProbe: false);

    private static int AutoStoneDuelCore(string[] args, bool mineHpProbe)
    {
        var options = V7Options(args);
        string outPath = mineHpProbe ? V7Required(options, "out") : options.GetValueOrDefault("out", "games.jsonl");
        string turnLogPath = options.GetValueOrDefault("turn_log");
        bool logTurns = !string.IsNullOrWhiteSpace(turnLogPath);
        int lethalCap = logTurns ? V7Int(options, "autopsy_lethal_cap", 4000) : 0;
        int defenseCap = logTurns ? V7Int(options, "autopsy_defense_cap", 2500) : 0;
        if (logTurns)
        {
            AutopsyCheckOutputPaths(outPath, turnLogPath);
            if (lethalCap < 0 || defenseCap < 0)
                throw new ArgumentException("Expected nonnegative autopsy_lethal_cap and autopsy_defense_cap.");
        }
        var search = AutoSearch(options, duel: true);
        if (search.ExplainLog.Length > 0)
        {
            AutopsyCheckOutputPaths(outPath, search.ExplainLog);
            if (logTurns) AutopsyCheckOutputPaths(turnLogPath, search.ExplainLog);
        }
        if (!string.IsNullOrEmpty(search.EvDiagLog))
        {
            AutopsyCheckOutputPaths(outPath, search.EvDiagLog);
            if (logTurns) AutopsyCheckOutputPaths(turnLogPath, search.EvDiagLog);
            if (search.ExplainLog.Length > 0) AutopsyCheckOutputPaths(search.ExplainLog, search.EvDiagLog);
        }
        var run = new AutoRun(options, seeds: 50);
        var v63 = AutoV63Context.Create(search, run.Brain);
        var truncOpp = AutoTruncOppContext.Create(search, options, run);
        int lethalMs = V7Int(options, "lethal_ms", 15);
        int mullDraws = V7Int(options, "mull_draws", 16);
        if (lethalMs < 0) throw new ArgumentException("Expected lethal_ms >= 0.");
        if (mullDraws < 1) throw new ArgumentException("Expected mull_draws >= 1.");
        using var model = new AutoStoneGpuClient(V7Required(options, "model"));
        search.RequireClockHead(model);
        string opponentSpec = options.GetValueOrDefault("opp_model", "v5");
        int externalPort = V7Int(options, "opp_external", 0);  // a policy in another process plays the opponent
        bool heuristicOpponent = externalPort == 0 && opponentSpec.Equals("v5", StringComparison.OrdinalIgnoreCase);
        using var opponentModel = externalPort > 0 || heuristicOpponent ? null : new AutoStoneGpuClient(opponentSpec) { BindProcessLayout = false };
        var settings = heuristicOpponent ? AutoOpponentSettings(options, run.Brain, v5: true) : null;
        var opponentSearch = search with
        {
            EvPriorLambda = ReadEvPriorLambda(options, "opp_ev_prior_lambda", search.EvPriorLambda),
            ExplainLog = "",
            EvDiagLog = "",
            PlacementRule = ReadPlacementRule(options, "opp_placement_rule", search.PlacementRule),
            QuestKeep = ReadQuestKeep(options, "opp_quest_keep", search.QuestKeep),
            MullMode = ReadMullMode(options, "opp_mull_mode", search.MullMode),
            OrderFix = ReadOrderFix(options, "opp_order_fix"),
            MullOpp = ReadMullOpp(options, "opp_mull_opp", "bayes"),
        };
        // For same-checkpoint ablations, allow a standalone opponent search configuration.
        if (options.TryGetValue("opp_search_mode", out var oppMode))
        {
            if (opponentModel == null) throw new ArgumentException("opp_search_mode requires a neural opponent.");
            var independent = new Dictionary<string, string> { ["search_mode"] = oppMode };
            foreach (var key in new[] { "rollout_k", "gumbel_scale", "gumbel_m", "plan_reuse", "ev_prior_lambda", "ev_prior_same", "ev_prior_sure", "ev_prior_smooth", "ev_rerank_top", "search_fixes",
                "turn_search", "turn_prior", "turn_minp", "turn_margin", "turn_worlds", "turn_final", "turn_swap",
                "reply_hands", "reply_draws", "reply_lines", "reply_share", "reply_view",
                "ev_pick", "ev_pick_temp", "ev_worlds", "beam_w", "beam_boost_w", "beam_branch", "beam_top_k", "eot_eval", "q_norm", "q_norm_eps", "delta_v_beta" })
                if (options.TryGetValue("opp_" + key, out var value)) independent[key] = value;
            opponentSearch = AutoSearch(independent, duel: true) with
                { PlacementRule = opponentSearch.PlacementRule, QuestKeep = opponentSearch.QuestKeep, MullMode = opponentSearch.MullMode, OrderFix = opponentSearch.OrderFix, MullOpp = opponentSearch.MullOpp };
        }
        if (opponentModel != null) opponentSearch.RequireClockHead(opponentModel);
        var writers = logTurns ? AutopsyOpenOutputs(outPath, turnLogPath) : (V7Output(outPath), null);
        using var output = writers.Item1;
        using var turnOutput = writers.Item2;
        // One file per worker process: PATH.PID.
        using var lethalProbe = options.TryGetValue("lethal_probe", out var probePath) && opponentModel != null
            ? V7Output($"{probePath}.{Environment.ProcessId}") : null;
        var results = new AutoDuelGame[run.Games];
        int probeCount = 0;
        var timer = Stopwatch.StartNew();
        run.Play(1, (index, seed, seat, _, primary, opponent) =>
        {
            var (deck1, deck2) = seat == 1 ? (primary, opponent) : (opponent, primary);
            var trace = new AutoMatchTrace(seed, deck1, deck2, run.Brain, captureOpening: false, privileged: false);
            var learner = new AutoStoneSeatPolicy(model, seed, seat, primary, 0, lethalMs, search, trace, group: 0, mullDraws,
                v63, truncOpp: truncOpp);
            var autopsy = turnOutput == null ? null : new AutoAutopsyTracker(seed, seat, primary.Label, opponent.Label,
                trace, learner, lethalCap, defenseCap);
            int winner = -1, turns = 0;
            string errorMessage = null;
            try
            {
                var adversary = opponentModel == null ? null : new AutoStoneSeatPolicy(
                    opponentModel, seed, 3 - seat, opponent, 0, lethalMs, opponentSearch, trace,
                    group: 0, mullDraws, v63, truncOpp: truncOpp);
                using var external = externalPort > 0 ? new AutoExternalSeat(externalPort, 3 - seat, opponent) : null;
                (winner, turns) = AutoPlayMatch(run, seed, seat, primary, opponent, trace, learner, adversary, settings,
                    record: false, autopsy: autopsy, stopBeforeDecision: mineHpProbe ? CaptureProbe : lethalProbe == null ? null :
                    LethalProbe(lethalProbe, model, opponentModel, search, opponentSearch, trace, seed, seat, primary, opponent, lethalMs, mullDraws),
                    external: external);
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                errorMessage = $"{error.GetType().Name}: {error.Message}";
                Console.Error.WriteLine($"seed {seed} seat {seat}: {error}");
            }
            var result = new AutoDuelGame(seed, seat, primary.Label, opponent.Label, winner, turns, learner.DecisionCount,
                AutoLatency(learner.DecisionTicks, learner.DecisionCount), learner.LethalHits, learner.PlanReuseHits,
                learner.PlanReuseMisses, learner.LethalBoostHits, learner.DecisionTicks,
                AutoLatency(learner.MaxDecisionTicks, learner.DecisionCount > 0 ? 1 : 0),
                AutoLatency(learner.MaxTurnTicks, learner.TimedTurns > 0 ? 1 : 0),
                AutoLatency(learner.DecisionTicks, learner.TimedTurns), learner.TimedTurns, errorMessage,
                trace.TurnsSeat1, trace.TurnsSeat2, trace.MissedFreeDamageSeat1, trace.MissedFreeDamageSeat2,
                run.IsSwapped(index) ? 1 : 0);
            results[index] = result;
            if (!mineHpProbe) AutoWrite(output, result);
            if (winner >= 0 && autopsy != null)
                foreach (var turnRecord in autopsy.OnGameFinished(winner, turns))
                    AutoWrite(turnOutput, turnRecord);

            bool CaptureProbe(Game game, List<PlayerTask> legal)
            {
                var probe = learner.CaptureHpProbe(game, legal, opponent.Label);
                if (probe != null)
                {
                    AutoWrite(output, probe);
                    Interlocked.Increment(ref probeCount);
                }
                return false;
            }
        });
        var valid = results.Where(g => g.Winner >= 0).ToArray();
        if (mineHpProbe)
        {
            Console.WriteLine(JsonSerializer.Serialize(new
            {
                games = run.Games, valid = valid.Length, errors = run.Games - valid.Length,
                probes = probeCount, seconds = timer.Elapsed.TotalSeconds
            }));
            return valid.Length == run.Games ? 0 : 1;
        }
        var stats = Count(valid);
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            games = run.Games, valid = stats.games, errors = run.Games - stats.games, stats.wins, stats.draws, stats.winrate,
            S1 = SeatStats(1), S2 = SeatStats(2),
            avgDecisionMs = AutoLatency(valid.Sum(g => g.DecisionTicks), valid.Sum(g => (long)g.Steps)),
            avgSteps = valid.Length == 0 ? (double?)null : valid.Average(g => g.Steps),
            lethalHits = valid.Sum(g => g.LethalHits), lethalBoostHits = valid.Sum(g => g.LethalBoostHits),
            planReuseHits = valid.Sum(g => g.PlanReuseHits), planReuseMisses = valid.Sum(g => g.PlanReuseMisses),
            planReuseRate = AutoRate(valid.Sum(g => g.PlanReuseHits), valid.Sum(g => (long)g.PlanReuseHits + g.PlanReuseMisses)),
            TurnsSeat1 = valid.Sum(g => g.TurnsSeat1), TurnsSeat2 = valid.Sum(g => g.TurnsSeat2),
            MissedFreeDamageSeat1 = valid.Sum(g => g.MissedFreeDamageSeat1),
            MissedFreeDamageSeat2 = valid.Sum(g => g.MissedFreeDamageSeat2),
            seconds = timer.Elapsed.TotalSeconds
        }));
        if (search.ReplyHands != "" || opponentSearch.ReplyHands != "")
            Console.Error.WriteLine($"REPLY_STATS turns {ReplyTurns} lost {ReplyLost} capped {ReplyCapped} hands {ReplyPairedDraws} dropped {ReplyDroppedDraws} fallbacks {ReplyFallbacks} replayed {ReplyReplaySamples}");
        return valid.Length == run.Games ? 0 : 1;

        static (int games, int wins, int draws, double? winrate) Count(AutoDuelGame[] games)
        {
            int wins = games.Count(g => g.Winner == g.Seat);
            return (games.Length, wins, games.Count(g => g.Winner == 0), AutoRate(wins, games.Length));
        }

        object SeatStats(int seat)
        {
            var counts = Count(valid.Where(g => g.Seat == seat).ToArray());
            return new { counts.games, counts.wins, counts.draws, counts.winrate };
        }
    }

    private static double? AutoLatency(long ticks, long decisions) => AutoRate(1000.0 * ticks / Stopwatch.Frequency, decisions);
    private static double? AutoRate(double numerator, long denominator) => denominator == 0 ? null : numerator / denominator;

    public static int AutoStoneAudit(string[] args)
    {
        var optionArgs = new List<string>();
        for (int i = 0; i < args.Length; i++)
            if (args[i] == "--vocab")
                optionArgs.Add("vocab=" + (i + 1 < args.Length ? args[++i] :
                    throw new ArgumentException("Missing path after --vocab.")));
            else
                optionArgs.Add(args[i].StartsWith("--vocab=", StringComparison.Ordinal) ? args[i][2..] : args[i]);
        var options = V7Options(optionArgs.ToArray());
        HashSet<string> vocab = null;
        if (options.TryGetValue("vocab", out string vocabPath) || options.TryGetValue("emb", out vocabPath))
        {
            using var json = JsonDocument.Parse(File.ReadAllBytes(V7Path(vocabPath)));
            var entries = json.RootElement;
            if (entries.TryGetProperty("embeddings", out var embeddings)) entries = embeddings;
            else if (entries.TryGetProperty("vocab", out var vocabulary)) entries = vocabulary;
            vocab = entries.EnumerateObject()
                .Where(p => p.Value.ValueKind != JsonValueKind.Number || p.Value.GetInt32() > 0)
                .Select(p => p.Name).ToHashSet(StringComparer.Ordinal);
        }
        var games = new List<AutoGame>();
        int expected;
        if (options.TryGetValue("in", out string path))
        {
            foreach (string line in File.ReadLines(V7Path(path)))
                if (!string.IsNullOrWhiteSpace(line))
                    games.Add(JsonSerializer.Deserialize<AutoGame>(line, AutoJson)
                        ?? throw new InvalidDataException("Null AutoStone game record."));
            expected = games.Count;
        }
        else
        {
            options.TryAdd("include_privileged", "0");
            var run = new AutoRun(options, seeds: 5);
            expected = run.Games;
            AutoCollectExpert(options, run, game => { lock (games) games.Add(game); });
        }

        long total = 0, mulligan = 0, duplicate = 0, noSource = 0, noTarget = 0, tokenCount = 0, eventCount = 0;
        long secretLeaks = 0, hiddenChooseLeaks = 0, badCursors = 0;
        long actionCount = 0, turnStarts = 0, staleSoftTargets = 0;
        long startOfGameEvents = 0, invalidStartEvents = 0, tokensWithComponents = 0, totalComponents = 0;
        long effectTokens = 0, unkEffectTokens = 0, syntheticEffectTokens = 0;
        var unknownEffects = new SortedSet<string>(StringComparer.Ordinal);
        foreach (var game in games)
        {
            eventCount += game.EventsSeat1.Length + game.EventsSeat2.Length;
            foreach (var state in game.Steps.Select(s => s.State).Concat(game.EotSamples.Select(s => s.State))
                .Concat(game.Turn0Samples.Select(s => s.State)))
                foreach (var token in state.Tokens)
                {
                    if (token.CompIds is { Length: > 0 } ids)
                    {
                        tokensWithComponents++;
                        totalComponents += ids.Length;
                    }
                    if (token.Zone is not (6 or 7)) continue;
                    effectTokens++;
                    if (token.CardId.StartsWith("TAG_", StringComparison.Ordinal) ||
                        token.CardId.StartsWith("GLOBAL_", StringComparison.Ordinal))
                        syntheticEffectTokens++;
                    if (vocab != null && !vocab.Contains(token.CardId))
                    {
                        unkEffectTokens++;
                        unknownEffects.Add(token.CardId);
                    }
                }
            foreach (var ev in game.EventsSeat1.Concat(game.EventsSeat2))
            {
                if (ev.EventType == 0) turnStarts++;
                if (ev.EventType == AutoStartOfGameEventType)
                {
                    startOfGameEvents++;
                    if (ev.Turn != 0 || string.IsNullOrEmpty(ev.SourceCardId)) invalidStartEvents++;
                }
                if (ev.IsOwn) continue;
                if (ev.EventType == AutoPlay + 1 && (TryCard(ev.SourceCardId)?.IsSecret == true ||
                    ev.SourceCardId == "UNKNOWN_SECRET" && !string.IsNullOrEmpty(ev.TargetCardId)))
                    secretLeaks++;
                if (ev.EventType is AutoChoose + 1 or AutoTrade + 1 or AutoPrepare + 1 &&
                    (!string.IsNullOrEmpty(ev.SourceCardId) || !string.IsNullOrEmpty(ev.TargetCardId)))
                    hiddenChooseLeaks++;
            }
            foreach (var step in game.Steps)
            {
                total++;
                actionCount += step.Actions.Length;
                if (step.Turn == 0 || step.State.Turn == 0) mulligan++;
                tokenCount += step.State.Tokens.Length;
                var history = step.Seat == 1 ? game.EventsSeat1 : game.EventsSeat2;
                if (step.Seat is < 1 or > 2 || step.EventCursor < 0 || step.EventCursor >= history.Length
                    || history[step.EventCursor].EventType is < 1 or > 11 || !history[step.EventCursor].IsOwn
                    || history[step.EventCursor].Turn != step.Turn)
                    badCursors++;
                if (step.SoftProbs is { Length: > 0 } soft && Array.IndexOf(soft, soft.Max()) != step.ChosenIdx)
                    staleSoftTargets++;
                if (step.Actions.DistinctBy(a => (a.ActionType, a.SourceTokenIdx, a.TargetTokenIdx, a.Position, a.ChooseOne,
                        a.TargetIsOwnHero, a.TargetIsEnemyHero)).Count() < step.Actions.Length)
                    duplicate++;
                if (step.Actions.Any(a => a.SourceTokenIdx < 1 &&
                        (a.ActionType is 0 or 1 or 2 or 3 or 6 or 7 or 8 or 9 || !string.IsNullOrEmpty(a.SourceCardId))))
                    noSource++;
                if (step.Actions.Any(a => a.HasTarget && a.TargetTokenIdx < 1)) noTarget++;
            }
        }
        Console.WriteLine(JsonSerializer.Serialize(new
        {
            games = games.Count, errors = expected - games.Count, total_steps = total, mulligan_steps = mulligan,
            duplicate_action_encoding_steps = duplicate, rate = AutoRate(duplicate, total),
            unresolved_source_steps = noSource, unresolved_target_steps = noTarget,
            opp_secret_leaks = secretLeaks, opp_hidden_choose_leaks = hiddenChooseLeaks, bad_event_cursors = badCursors,
            turn_start_events = turnStarts, stale_soft_target_steps = staleSoftTargets,
            start_of_game_events = startOfGameEvents, invalid_start_of_game_events = invalidStartEvents,
            tokens_with_components = tokensWithComponents, total_components = totalComponents,
            effect_tokens = effectTokens, synthetic_effect_tokens = syntheticEffectTokens,
            unk_effect_tokens = vocab == null ? (long?)null : unkEffectTokens, unknown_effect_ids = unknownEffects,
            avg_events_per_game = AutoRate(eventCount, games.Count), avg_tokens_per_step = AutoRate(tokenCount, total),
            avg_actions_per_step = AutoRate(actionCount, total)
        }));
        return games.Count > 0 && games.Count == expected && mulligan == 0 && duplicate == 0 && secretLeaks == 0
            && hiddenChooseLeaks == 0 && badCursors == 0 && turnStarts == 0 && staleSoftTargets == 0
            && invalidStartEvents == 0 && unkEffectTokens == 0 ? 0 : 1;
    }
}
