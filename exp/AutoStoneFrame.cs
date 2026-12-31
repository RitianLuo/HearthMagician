using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

// Shared frame serialization and decision metadata for offline training.
internal static partial class TurnValueExperiment
{
    private static object PlayCard(IPlayable p) => p == null ? null : new
    {
        id = p.Card.Id, name = p.Card.Name, uid = p.Id, cost = p.Cost,
        atk = p is ICharacter c ? c.AttackDamage : p is Weapon w ? w.AttackDamage : (int?)null,
        hp = p is ICharacter h ? h.Health : p is Weapon v ? v.Durability : p is BoardObject loc ? loc.Durability : (int?)null,
        tags = p is Character a ? string.Join(" ", new[] { a.HasTaunt ? "嘲讽" : "", a.HasDivineShield ? "圣盾" : "",
            a.IsFrozen ? "冻结" : "", a.HasStealth ? "潜行" : "", a.IsImmune ? "免疫" : "", a.IsSilenced ? "沉默" : "",
            a.HasWindfury ? "风怒" : "", a.HasLifeSteal ? "吸血" : "", a is Minion m1 && m1.HasCharge ? "冲锋" : "",
            a is Minion m2 && m2.IsRush ? "突袭" : "", a.HasDeathrattle ? "亡语" : "", a is Minion m3 && m3.IsDormant ? "休眠" : "" }.Where(x => x != "")) : p is BoardObject l ? "地标" + (l[GameTag.LOCATION_ACTION_COOLDOWN] != 0 ? " 冷却中" : "") : "",
        canAttack = p is ICharacter ch && ch.CanAttack,
        gifts = PlayGifts(p),
        stored = PlayStored(p),
        parts = PlayParts(p),
        abilities = PlayAbilities(p),
        // In-hand progress text (e.g. Felwood Treant's "4 left") and the powered-up glow, as the client shows them.
        // The encoder reads the same values: hand attrs[3] (TAG_SCRIPT_DATA_NUM_1) and attrs[35] (PoweredUp.IsMet).
        progress = p.Zone?.Type == Zone.HAND && p.Card.HasHandHistoryDisplays ? p[GameTag.TAG_SCRIPT_DATA_NUM_1] : (int?)null,
        powered = p.Zone?.Type == Zone.HAND && PoweredUp.HasCondition(p.Card) && PlayPowered(p),
    };

    /// <summary>What a composed card is made of (Elise's location, Assembled cards), in order.</summary>
    private static string[] PlayParts(IPlayable p)
    {
        var parts = new[] { GameTag.MODULAR_ENTITY_PART_1, GameTag.MODULAR_ENTITY_PART_2 }.Select(tag => p.Card[tag])
            .Where(dbf => dbf != 0).Select(dbf => Cards.FromAssetId(dbf)?.Id).Where(id => id != null).ToArray();
        return parts.Length > 0 ? parts : null;
    }

    /// <summary>The four abilities of an Old God. On the board: used by this one. C'Thun elsewhere: triggered this game.</summary>
    private static object PlayAbilities(IPlayable p)
    {
        var catalog = OldGodRules.Catalog(p.Card.Id);
        if (catalog.Length == 0) return null;
        int used = p is Minion body && p.Zone?.Type == Zone.PLAY ? OldGodRules.UsedAbilities(body)
            : p.Card.Id == "BE_013" ? CthunRules.Progress(p.Controller) : 0;
        return catalog.Select((id, i) => new { id, used = (used & (1 << i)) != 0 }).ToArray();
    }

    /// <summary>C'Thun's abilities a player has triggered this game: chosen in the open, so both players know them.</summary>
    private static object PlayCthun(Controller p) => CthunRules.Progress(p) == 0 ? null
        : OldGodRules.Catalog("BE_013").Select((id, i) => new { id, used = (CthunRules.Progress(p) & (1 << i)) != 0 }).ToArray();

    /// <summary>Quests, rituals, Sigils and the like in play. They are public, unlike the Secrets of the same zone.</summary>
    private static object[] PlayOpen(Controller p)
    {
        var zone = p.SecretZone;
        return zone.Where(c => !c.IsSecret).Concat(zone.Waiting).Concat(zone.Auras).Concat(zone.ModernQuests).Append(zone.Quest).Where(c => c != null).Distinct()
            .Select(c => (object)new
            {
                card = PlayCard(c),
                left = ObjectiveRules.IsObjective(c) ? ObjectiveRules.Remaining(c) : c is Spell { IsAura: true } aura ? AuraSpellRules.Remaining(aura) : (int?)null,
                done = c.IsQuest ? c[GameTag.QUEST_PROGRESS] : (int?)null, total = c.IsQuest ? c[GameTag.QUEST_PROGRESS_TOTAL] : (int?)null,
            }).ToArray();
    }

    /// <summary>The spells cast after record `before` without a player playing them. viewer != 0: the other side's Secrets stay hidden.</summary>
    private static List<object> PlayCasts(Game game, long before, int viewer) =>
        game.HistoryFacts.Query.Casts().Where(c => c.Sequence > before && c.Outcome == HistoryCastOutcome.Started
                && c.CasterKind != HistoryCastKind.Player && c.DefinitionKnown)
            .Select(c =>
            {
                int player = c.ControllerId == game.Player1.Id ? 1 : 2;
                var card = Cards.FromAssetId(c.DbfId);
                bool hide = viewer != 0 && viewer != player && card.IsSecret;
                return (object)new { player, id = hide ? null : card.Id, name = hide ? null : card.Name };
            }).ToList();

    /// <summary>The card of the chosen option of a Choose One card; 0 / 1 / 2: which side an either-side card goes to.</summary>
    private static string PlayOption(PlayCardTask play) => play == null || play.ChooseOne <= 0 || PlaySide(play) != 0 ? null  // -1: both options, or none
        : play.Source.ChooseOnePlayables is { } options && play.ChooseOne <= options.Length ? options[play.ChooseOne - 1].Card.Id : null;

    private static int PlaySide(PlayCardTask play) => play != null && EitherSideRules.Supports(play.Source.Card) ? play.ChooseOne : 0;

    /// <summary>A choice made in the open: an Old God's ability, or something on the board. Discover picks are private.</summary>
    private static bool PlayPublicChoice(Game game, PlayerTask task) => task is ChooseTask && game.Step != Step.BEGIN_MULLIGAN
        && task.Controller.Choice is { } choice && choice.Choices.Select(id => game.IdEntityDic[id]).ToArray() is { Length: > 0 } offers
        && (offers.All(o => PlayAbilityIds.Contains(o.Card.Id)) || offers.All(o => o.Zone?.Type == Zone.PLAY));

    private static readonly HashSet<string> PlayAbilityIds =
        [.. new[] { "BE_009", "BE_013", "BE_017", "BE_784" }.SelectMany(OldGodRules.Catalog), "BE_013t3"];

    private static bool PlayPowered(IPlayable p)
    {
        try { return PoweredUp.IsMet(p); }
        catch (Exception error) when (error is NotSupportedException or InvalidOperationException) { return false; }
    }

    /// <summary>The spell a card carries (Bashana's Treant MEND_046t, weapons with a stored spell), as the encoder reads it.</summary>
    private static string PlayStored(IPlayable p)
    {
        if (p.Card.Id == "MEND_046t") return SabberStoneCore.Actions.PayloadRules.Entries(p, 1).FirstOrDefault()?.Card?.Id;
        int dbf = p is Weapon ? SabberStoneCore.Actions.PayloadRules.WeaponSpellDbfId(p) : 0;
        return dbf != 0 ? SabberStoneCore.Model.Cards.FromAssetId(dbf)?.Id : null;
    }

    /// <summary>Dark Gift spell ids: those attached, else the one a pending discover offer carries (DARK_GIFT_ENTITY).</summary>
    private static string[] PlayGifts(IPlayable p)
    {
        var applied = DarkGifts.GiftsOf(p)
            .Select(e => DarkGifts.Registry.FirstOrDefault(g => g.EnchantmentId == e.Card.Id)?.SpellId ?? e.Card.Id).ToArray();
        if (applied.Length > 0) return applied;
        // The engine leaves the link on the offers that were not picked (they stay in the deck), so it only means
        // something while this card is offered by an open Dark Gift choice, whose source is the executor EDR_102t.
        var choice = p.Controller.Choice;
        if (choice == null || !choice.Choices.Contains(p.Id) ||
            !p.Game.IdEntityDic.TryGetValue(choice.SourceId, out var executor) || executor.Card.Id != "EDR_102t") return null;
        int link = p[GameTag.DARK_GIFT_ENTITY];
        return link != 0 && p.Game.IdEntityDic.TryGetValue(link, out var spell) ? [spell.Card.Id] : null;
    }

    /// <summary>A viewer frame. viewer = 0 shows everything; viewer = 1 or 2 hides the other side's hand and secrets.</summary>
    private static object PlayFrame(Game game, PlayerTask task, int viewer, object policy = null, bool mulliganDone = false,
        List<object> casts = null)
    {
        object Hidden(IPlayable p) => new { id = "", name = "?", uid = p.Id, cost = (int?)null, atk = (int?)null, hp = (int?)null, tags = "", hidden = true };
        object Side(Controller p)
        {
            bool hide = viewer != 0 && p.PlayerId != viewer;
            return new
            {
                hero = PlayCard(p.Hero), armor = p.Hero.Armor, mana = p.RemainingMana, max = p.BaseMana,
                overload = p.OverloadLocked, weapon = PlayCard(p.Hero.Weapon), power = PlayCard(p.Hero.HeroPower),
                powerUsed = p.Hero.HeroPower.IsExhausted, deck = p.DeckZone.Count,
                hand = p.HandZone.Select(c => hide ? Hidden(c) : PlayCard(c)).ToArray(),
                board = p.BoardZone.Slots.Select(PlayCard).ToArray(),
                secrets = p.SecretZone.Where(c => c.IsSecret).Select(c => hide ? Hidden(c) : PlayCard(c)).ToArray(),
                open = PlayOpen(p), cthun = PlayCthun(p),
            };
        }
        bool hideTask = task != null && viewer != 0 && task.Controller.PlayerId != viewer;
        var (source, target) = task == null ? (null, null) : AutoEntities(task, AutoActionType(task.PlayerTaskType));
        bool mulligan = task is ChooseTask && (mulliganDone || game.Step == Step.BEGIN_MULLIGAN);
        // The opponent's mulligan and discover options are private; a played card is public once it resolves.
        bool hidePick = hideTask && task is ChooseTask && !PlayPublicChoice(game, task);
        // Only playing a card reveals it; other actions on a card in the hidden hand (trade, prepare) do not.
        bool hideSource = hidePick || hideTask && task.PlayerTaskType != PlayerTaskType.PLAY_CARD && source?.Zone?.Type == Zone.HAND
            || hideTask && source?.Card.IsSecret == true;  // a secret is played face down
        return new
        {
            turn = game.Turn, actor = task?.Controller.PlayerId, action = task?.PlayerTaskType.ToString(), mulligan,
            source = hideSource ? null : PlayCard(source), target = hidePick ? null : PlayCard(target),
            detail = hideTask ? null : task?.FullPrint(),
            options = task is ChooseTask && !hidePick ? task.Controller.Choice?.Choices.Select(i => PlayCard(game.IdEntityDic[i])).ToArray() : null,
            picks = hidePick ? null : (task as ChooseTask)?.Choices.ToArray(),
            // Both players mulligan at once: no count while the viewer still has to choose.
            kept = mulligan && !(hideTask && Seat(game, viewer).Choice != null && !mulliganDone) ? (task as ChooseTask)?.Choices.Count : null,
            current = game.CurrentPlayer?.PlayerId,
            players = new[] { Side(game.Player1), Side(game.Player2) },
            option = PlayOption(task as PlayCardTask), casts,
            policy,
        };
    }

    private static object PlayAction(PlayerTask task, int index)
    {
        var (source, target) = AutoEntities(task, AutoActionType(task.PlayerTaskType));
        var play = task as PlayCardTask;
        return new
        {
            i = index, type = task.PlayerTaskType.ToString(), src = source?.Id, tgt = target?.Id,
            pos = play?.ZonePosition ?? -1, choose = play?.ChooseOne ?? 0, opt = PlayOption(play), side = PlaySide(play),
            picks = (task as ChooseTask)?.Choices.ToArray(), text = task.FullPrint(),
        };
    }
}

internal static partial class TurnValueExperiment
{
    /// <summary>How the last Choose decided (policy, reuse, single, lethal, search) and its search result, if any.</summary>
    private sealed record AutoDecisionNote(string Kind, PlayerTask[] Tasks, AutoSearchResult Search);

    private sealed partial class AutoStoneSeatPolicy
    {
        public AutoDecisionNote LastDecision { get; private set; }

        /// <summary>
        /// Review of a mulligan already decided (keep = the kept entity ids): for each card, in the policy mulligan's
        /// order, P(replace) given the earlier cards' actual decisions, plus the value before the first card.
        /// Read-only: no trace records, no sampling.
        /// </summary>
        public object MulliganReview(Game game, Controller ctrl, IReadOnlyCollection<int> keep)
        {
            Func<string, bool> forceKeep = search.QuestKeep == "v2" ? AutoV2QuestKeep : QuestValue.IsQuest;
            var toggleable = ctrl.Choice.Choices.Select(id => game.IdEntityDic[id])
                .Where(c => c.Card.Id != "GAME_005").OrderBy(c => c.Id).ToArray();
            var forced = toggleable.Where(c => forceKeep(c.Card.Id)).GroupBy(c => c.Card.Id).Select(g => g.First().Id).ToHashSet();
            var status = forced.ToDictionary(id => id, _ => AutoMullKeptAttr);
            var facts = trace.Facts(game, ctrl);
            var root = EncodeRoot(game, ctrl, facts, out var pointers, out var recent);
            double? firstValue = null;
            var cards = new List<object>();
            foreach (var card in toggleable)
            {
                bool kept = keep.Contains(card.Id);
                if (forced.Contains(card.Id))
                {
                    cards.Add(new { id = card.Card.Id, uid = card.Id, pReplace = (double?)null, kept, forced = true });
                    continue;
                }
                var state = WithMulliganStatus(root, pointers, status);
                int source = pointers.GetValueOrDefault(card.Id, -1);
                AutoAction[] actions = [
                    new(AutoMulliganAction, source, -1, card.Card.Id, null, -1, 0, false, false, false, false),
                    new(AutoMulliganAction, source, -1, card.Card.Id, null, -1, 1, false, false, false, false)];
                var (value, logits) = model.EvaluateStep(state, recent, actions);
                firstValue ??= value;
                double pReplace = 1 / (1 + Math.Exp(logits[0] - logits[1]));
                cards.Add(new { id = card.Card.Id, uid = card.Id, pReplace = (double?)pReplace, kept, forced = false });
                status[card.Id] = kept ? AutoMullKeptAttr : AutoMullReplacedAttr;
            }
            return new
            {
                mulligan = true,
                v = firstValue is { } a ? 1 / (1 + Math.Exp(-a)) : (double?)null,
                vCal = firstValue is { } b ? 1 / (1 + Math.Exp(-b / 1.85)) : (double?)null,
                cards,
            };
        }
    }
}
