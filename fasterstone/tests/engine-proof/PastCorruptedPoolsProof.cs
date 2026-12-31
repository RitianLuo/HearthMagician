using System.Text;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Model.Zones;
using SabberStoneCore.Tasks.PlayerTasks;
using static Core2026Proof;

// Two corrupted past spells sampled an offline pool their card never declared: EffectContext.ResolvePoolFilter threw and
// the game ended (182 of the 6.2M games of the first two training runs). --cast-sweep-only plays every implemented card
// once and reports each exception, to find others of the kind.
internal static class PastCorruptedPoolsProof
{
    internal static void Run()
    {
        var game = DeathKnightC1Proof.NewGame(37, CardClass.PRIEST);
        var p = game.CurrentPlayer;
        Play(game, p, "DMF_186a");
        Core2026Proof.Check(p.BoardZone.Count == 1 && p.BoardZone[0].Card.Cost == 7, "corrupted Auspicious Spirits summons a 7-Cost minion");

        game = DeathKnightC1Proof.NewGame(38, CardClass.MAGE);
        p = game.CurrentPlayer;
        Play(game, p, "DMF_105t");
        for (int cast = 1; cast <= 2; cast++)
        {
            Core2026Proof.Check(p.Choice != null && p.Choice.Choices.Count == 3
                && p.Choice.Choices.All(id => game.IdEntityDic[id].Card[GameTag.SECRET] == 1), $"discover {cast} offers three Secrets");
            var decision = game.GetPendingDecisions().Single();
            Core2026Proof.Check(game.TryAnswer(new(decision.Id, decision.ControllerId, new[] { decision.Options[0].OptionId }), out var error),
                $"pick {cast}: {error}");
            Core2026Proof.Check(p.SecretZone.Count == cast, $"Secret {cast} is in play");
        }
        Core2026Proof.Check(p.Choice == null && p.HandZone.Count == 0, "the spell is finished and nothing reached the hand");
        Console.WriteLine("PASS corrupted past spells: Auspicious Spirits and Ring Toss resolve their declared pools");
    }

    internal static void CastSweep()
    {
        int cards = 0, played = 0;
        var failures = new SortedDictionary<string, List<string>>(StringComparer.Ordinal);
        foreach (var card in Cards.All.Where(c => c.Implemented && c.Type is CardType.SPELL or CardType.MINION or CardType.WEAPON
                     or CardType.HERO or CardType.LOCATION).OrderBy(c => c.Id, StringComparer.Ordinal))
        {
            cards++;
            var stage = "setup";
            try
            {
                var game = DeathKnightC1Proof.NewGame(41 + cards);
                var p = game.CurrentPlayer;
                Summon(p, "CS2_182"); Summon(p, "CORE_EX1_162"); Summon(p.Opponent, "CS2_182"); Summon(p.Opponent, "CORE_EX1_162");
                var played1 = Generic.DrawCard(p, card);
                if (played1 == null) continue;
                played1.Cost = 0;
                game.AuraUpdate();
                var task = p.Options().Where(t => t.PlayerTaskType == PlayerTaskType.PLAY_CARD && t.Source?.Id == played1.Id)
                    .OrderByDescending(t => t.Target is Minion).FirstOrDefault();
                if (task == null) continue;
                played++; stage = "play";
                game.Process(task);
                for (int i = 0; i < 12 && game.CurrentPlayer.Choice != null; i++)
                {
                    stage = "choice " + i;
                    var chooser = game.CurrentPlayer;
                    game.Process(ChooseTask.Pick(chooser, chooser.Choice.Choices[0]));
                }
                stage = "end turn";
                if (game.State != State.COMPLETE && game.CurrentPlayer.Choice == null) game.Process(EndTurnTask.Any(game.CurrentPlayer));
            }
            catch (Exception e)
            {
                var root = e.GetBaseException();
                var where = root.StackTrace?.Split('\n').Select(line => line.Trim()).FirstOrDefault(line => line.Contains("SabberStone"));
                string key = $"{root.GetType().Name}: {root.Message.Split('\n')[0]} [{stage}] {where}";
                if (!failures.TryGetValue(key, out var ids)) failures[key] = ids = new();
                ids.Add(card.Id + " " + card.Name);
            }
        }
        var text = new StringBuilder($"cast sweep: {cards} implemented cards, {played} played, {failures.Sum(f => f.Value.Count)} threw\n");
        foreach (var (key, ids) in failures.OrderByDescending(f => f.Value.Count))
            text.Append($"{ids.Count,4}  {key[..Math.Min(key.Length, 330)]}\n      {string.Join("; ", ids.Take(12))}\n");
        Console.WriteLine(text);
    }
}
