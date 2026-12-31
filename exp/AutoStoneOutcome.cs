using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

// V2 P0.3: rule outcome labels. For every recorded decision, compare the engine before and after the chosen task and
// label what happened to each entity the actor can see. Labels are written by the replayer as a sidecar file, so the
// rollout files stay unchanged and the labels can be regenerated from the replay record.
internal static partial class TurnValueExperiment
{
    // Version 2: frozen and silenced mark a change (newly frozen / newly silenced), not the state after the task.
    internal const int AutoOutcomeVersion = 2;

    // One row per visible entity, addressed by the same 1-based token pointer that AutoAction uses:
    //   0 pointer, 1 kind (0 hero, 1 minion, 2 own hand card), 2 side (0 actor, 1 opponent),
    //   3 died (-1 for hand cards), 4 deathrattle triggered (-1 unless a minion with an active deathrattle),
    //   5 divine shield kept (-1 unless the minion had one and is still in play),
    //   6 newly frozen (-1 unless still in play and not frozen before),
    //   7 newly silenced (-1 unless a minion still in play and not silenced before),
    //   8 attack change, 9 health change (heroes: health + armor), 10 cost change (hand cards),
    //   11 present (1 if still in the same zone, so the changes and 5-7 are defined).
    // Counts (actor, then opponent): cards drawn, discarded, summoned, burned.
    internal sealed record AutoOutcome(int[][] Entities, int[] Counts, bool EndTurn, bool SecretChanged, bool GameOver);

    internal sealed class AutoOutcomeRecorder
    {
        private sealed record Before(int Id, int Pointer, int Kind, int Side, int Attack, int Health, int Cost,
            bool Shield, bool Frozen, bool Silenced, bool Deathrattle);

        public readonly List<AutoOutcome> Outcomes = [];
        private readonly List<Before> entities = [];
        private readonly HashSet<int>[] deck = [[], []], hand = [[], []], board = [[], []];
        private int pending = -1, actor, source, secrets;
        private bool endTurn;

        public void BeforeTask(Game game, Controller ctrl, PlayerTask task, IReadOnlyDictionary<int, int> pointers, int step)
        {
            while (Outcomes.Count <= step) Outcomes.Add(null);
            pending = step;
            actor = ctrl.PlayerId;
            source = task.Source?.Id ?? 0;
            endTurn = task.PlayerTaskType == PlayerTaskType.END_TURN;
            secrets = ctrl.Opponent.SecretZone.Count;
            entities.Clear();
            for (int side = 0; side < 2; side++)
            {
                var player = side == 0 ? ctrl : ctrl.Opponent;
                Fill(deck[side], player.DeckZone);
                Fill(hand[side], player.HandZone);
                Fill(board[side], player.BoardZone);
                Add(player.Hero, 0, side);
                foreach (var minion in player.BoardZone) Add(minion, 1, side);
            }
            foreach (var card in ctrl.HandZone) Add(card, 2, 0);

            void Add(IPlayable entity, int kind, int side)
            {
                if (!pointers.TryGetValue(entity.Id, out int pointer)) return;
                var character = entity as Character;
                var minion = entity as Minion;
                entities.Add(new Before(entity.Id, pointer, kind, side, character?.AttackDamage ?? 0,
                    character == null ? 0 : character.Health + (kind == 0 ? character.Armor : 0), entity.Cost,
                    minion?.HasDivineShield == true, character?.IsFrozen == true, minion?.IsSilenced == true,
                    minion?.HasDeathrattle == true));
            }
        }

        public void AfterTask(Game game)
        {
            if (pending < 0) return;
            var ctrl = game.Player1.PlayerId == actor ? game.Player1 : game.Player2;
            var rows = new int[entities.Count][];
            for (int i = 0; i < entities.Count; i++)
            {
                var b = entities[i];
                var entity = ReadEntity(game, b.Id);
                var zone = entity?.Zone?.Type ?? Zone.INVALID;
                var owner = entity?.Controller?.PlayerId == actor ? 0 : 1;
                // Heroes live outside the zones; a hero is present while it is still its player's hero.
                bool present = b.Kind == 0
                    ? (b.Side == 0 ? ctrl : ctrl.Opponent).Hero?.Id == b.Id
                    : entity != null && owner == b.Side && zone == (b.Kind == 2 ? Zone.HAND : Zone.PLAY);
                var character = entity as Character;
                var minion = entity as Minion;
                int died = b.Kind == 2 ? -1 : zone == Zone.GRAVEYARD || character?.IsDead == true ? 1 : 0;
                int health = character == null ? 0 : character.Health + (b.Kind == 0 ? character.Armor : 0);
                rows[i] =
                [
                    b.Pointer, b.Kind, b.Side, died,
                    b.Kind == 1 && b.Deathrattle ? died : -1,
                    present && b.Kind == 1 && b.Shield ? Bit(minion.HasDivineShield) : -1,
                    present && b.Kind < 2 && !b.Frozen ? Bit(character.IsFrozen) : -1,
                    present && b.Kind == 1 && !b.Silenced ? Bit(minion.IsSilenced) : -1,
                    present && b.Kind < 2 ? character.AttackDamage - b.Attack : 0,
                    present && b.Kind < 2 ? health - b.Health : 0,
                    present && b.Kind == 2 ? entity.Cost - b.Cost : 0,
                    Bit(present),
                ];
            }
            var counts = new int[8];
            for (int side = 0; side < 2; side++)
            {
                var player = side == 0 ? ctrl : ctrl.Opponent;
                int o = side * 4;
                foreach (int id in deck[side])
                {
                    var zone = ReadEntity(game, id)?.Zone?.Type;
                    if (zone == Zone.HAND) counts[o]++;
                    else if (zone == Zone.GRAVEYARD) counts[o + 3]++;
                }
                foreach (int id in hand[side])
                    if (id != source && ReadEntity(game, id)?.Zone?.Type == Zone.GRAVEYARD) counts[o + 1]++;
                foreach (var minion in player.BoardZone)
                    if (minion.Id != source && !board[side].Contains(minion.Id)) counts[o + 2]++;
            }
            bool over = game.State == State.COMPLETE;
            Outcomes[pending] = new AutoOutcome(rows, counts, endTurn, ctrl.Opponent.SecretZone.Count != secrets, over);
            pending = -1;

            static int Bit(bool value) => value ? 1 : 0;
        }

        private static void Fill<T>(HashSet<int> ids, IEnumerable<T> zone) where T : IPlayable
        {
            ids.Clear();
            foreach (var entity in zone) ids.Add(entity.Id);
        }
    }
}
