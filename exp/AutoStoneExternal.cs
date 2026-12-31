using System.Net.Sockets;
using System.Text;
using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

// autostone-duel opp_external=PORT: the opponent is a policy in another process (exp/external_policy_server.py).
// Each of its decisions sends the state in the JSON format of HearthstoneAI-Research's bridge (EngineProtocol.cs) and
// reads back an action index. The other side's hand and secrets are never sent, only their counts.
internal static partial class TurnValueExperiment
{
    private sealed class AutoExternalSeat : IDisposable
    {
        private readonly TcpClient client;
        private readonly StreamReader reader;
        private readonly NetworkStream stream;
        private readonly int seat;
        private readonly string[] deck;
        private readonly List<object> events = [];

        public AutoExternalSeat(int port, int seat, ImportedDeck deck)
        {
            this.seat = seat;
            this.deck = deck.Main.Select(card => card.Id).ToArray();
            client = new TcpClient("127.0.0.1", port) { NoDelay = true, ReceiveTimeout = 60000 };
            stream = client.GetStream();
            reader = new StreamReader(stream, Encoding.UTF8);
        }

        public void Observe(Game game, PlayerTask task)
        {
            var view = ActionView(task);
            string kind = (string)view["kind"];
            // Discover picks, mulligans, trades and preparations carry no card in the source format either.
            bool named = kind is not ("choice" or "mulligan" or "trade" or "prepare");
            bool hidden = task.Source is Spell { IsSecret: true } && task.Controller.PlayerId != seat;
            events.Add(new { turn = game.Turn, kind, player = task.Controller.Id, card = named && !hidden ? view["card"] : null });
            if (events.Count > 30) events.RemoveAt(0);
        }

        public PlayerTask Choose(Game game, List<PlayerTask> legal)
        {
            var actor = legal[0].Controller;
            var choice = actor.Choice;
            var request = new
            {
                deck, turn = game.Turn, current = actor.Id, turnOwner = game.CurrentPlayer.Id, actions = legal.Select(ActionView), events,
                choice = choice == null || choice.ChoiceType == ChoiceType.MULLIGAN ? null
                    : new { cards = choice.Choices.Select(id => CardView(game.IdEntityDic[id])) },
                players = new[] { game.Player1, game.Player2 }.Select(p => new
                {
                    entity = p.Id, hero = CardView(p.Hero), power = CardView(p.Hero.HeroPower),
                    secondaryPower = CardView(p.SecondaryHeroPower), weapon = CardView(p.Hero.Weapon),
                    mana = p.RemainingMana, maxMana = p.BaseMana, deck = p.DeckZone.Count, handCount = p.HandZone.Count,
                    hand = p == actor ? p.HandZone.Select(CardView).ToArray() : [],
                    field = p.BoardZone.Slots.Select(CardView),
                    secretCount = p.SecretZone.Count, secrets = p == actor ? p.SecretZone.Select(CardView).ToArray() : [],
                    corpses = CorpseRules.Available(p), overloadPending = p.OverloadOwed, overloadLocked = p.OverloadLocked,
                }),
            };
            stream.Write(JsonSerializer.SerializeToUtf8Bytes(request));
            stream.WriteByte((byte)'\n');
            string line = reader.ReadLine() ?? throw new IOException("The external policy closed the connection.");
            if (!int.TryParse(line, out int index) || (uint)index >= (uint)legal.Count)
                throw new InvalidOperationException($"External policy: {line}");
            return legal[index];
        }

        public void Dispose() => client.Dispose();

        private static Dictionary<string, object> ActionView(PlayerTask a)
        {
            bool mulligan = a.Controller.Choice?.ChoiceType == ChoiceType.MULLIGAN;
            var source = a.PlayerTaskType == PlayerTaskType.HERO_ATTACK ? a.Controller.Hero
                : a.PlayerTaskType == PlayerTaskType.HERO_POWER ? a.Source ?? a.Controller.Hero.HeroPower : a.Source;
            var view = new Dictionary<string, object>
            {
                ["kind"] = a.PlayerTaskType switch
                {
                    PlayerTaskType.CHOOSE => mulligan ? "mulligan" : "choice",
                    PlayerTaskType.END_TURN => "end",
                    PlayerTaskType.HERO_ATTACK or PlayerTaskType.MINION_ATTACK => "attack",
                    PlayerTaskType.HERO_POWER => "power",
                    PlayerTaskType.PLAY_CARD => "play",
                    PlayerTaskType.TRADE_CARD => "trade",
                    PlayerTaskType.PREPARE_CARD => "prepare",
                    _ => "activate",
                },
                ["source"] = source?.Id, ["target"] = a.ActionTarget?.Id, ["card"] = source?.Card.Id,
                ["index"] = a is PlayCardTask play ? play.ZonePosition : null,
            };
            if (a is ChooseTask choose)
            {
                if (mulligan) view["replace"] = a.Controller.Choice.Choices.Except(choose.Choices).ToArray();
                else view["option"] = choose.Choices.Select(id => (int?)id).FirstOrDefault();
            }
            if (a.ChooseOne > 0 && a.Source?.ChooseOnePlayables is { } branches && branches.Length >= a.ChooseOne
                && branches[a.ChooseOne - 1]?.Card is { } branch) view["choose"] = branch.Id;
            return view;
        }

        private static object CardView(IPlayable c)
        {
            if (c == null) return null;
            var character = c as ICharacter;
            bool dormant = c is Minion { IsDormant: true };
            bool maskedGift = dormant && c.AppliedEnchantments?.Any(e => e.Card.Id == "EDR_100t13e") == true;
            return new
            {
                entity = c.Id, id = c.Card.Id, cost = c.Cost, type = c.Card.Type.ToString(),
                atk = character?.AttackDamage ?? (c is Weapon w ? w.AttackDamage : 0),
                health = character?.Health, maxHealth = character == null ? (int?)null : character.Health + character.Damage,
                damage = character?.Damage ?? c[GameTag.DAMAGE],
                armor = c is Hero h ? h.Zone?.Type == Zone.HAND ? h.Card[GameTag.ARMOR] : h.Armor : 0,
                durability = c is Weapon weapon ? weapon.Durability : c is BoardObject b ? b.Durability : (int?)null,
                taunt = !dormant && (character?.HasTaunt ?? false), frozen = character?.IsFrozen ?? false,
                shield = !maskedGift && c is Character { HasDivineShield: true }, dormant,
                exhausted = c.IsExhausted, attacksThisTurn = c[GameTag.NUM_ATTACKS_THIS_TURN],
                rush = c[GameTag.RUSH] > 0, charge = c[GameTag.CHARGE] > 0,
                windfury = !maskedGift && (c[GameTag.WINDFURY] > 0 || c[GameTag.MEGA_WINDFURY] > 0),
                lifesteal = c[GameTag.LIFESTEAL] > 0, poisonous = c[GameTag.POISONOUS] > 0, reborn = c[GameTag.REBORN] > 0,
                silenced = c[GameTag.SILENCED] > 0, spellpower = c[GameTag.SPELLPOWER],
                effects = c.AppliedEnchantments?.Select(e => new { id = e.Card.Id, untilEndOfTurn = e.IsOneTurnActive }),
                elusive = character != null && character.CantBeTargetedBySpells && character.CantBeTargetedByHeroPowers,
                passive = c is HeroPower { IsPassiveHeroPower: true }, secret = c is Spell { IsSecret: true },
                assembled = c.Card[AssembleRules.FirstHalf] != 0,
                assembleRecipe = new[] { c.Card.AssetId, c.Card[AssembleRules.FirstHalf], c.Card[AssembleRules.SecondHalf] },
            };
        }
    }
}
