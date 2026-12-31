using System.Diagnostics;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Tasks.PlayerTasks;

internal static partial class TurnValueExperiment
{
    // One line per own turn in which lethal looked possible (LethalBound) at some decision. Simple: attacks alone win.
    // Otherwise the same position was played to the end of the turn twice, with the larger search (lethal_k) and with the normal one.
    // Later*: the turn was won by only one of them; the other one's game played to its end (0/1, own win).
    private sealed record AutoLethalProbe(int Seed, int Seat, int Turn, string Primary, string Opponent, bool Simple, bool WinMore, bool WinLess,
        int StepsMore, int StepsLess, double MsMore, double MsLess, int EnemyLife, long Bound, double? LaterMore = null, double? LaterLess = null);

    // autostone-duel lethal_probe=PATH: what the extra rollouts for a possible lethal are worth. The games are not changed.
    private static Func<Game, List<PlayerTask>, bool> LethalProbe(StreamWriter output, AutoStoneGpuClient model, AutoStoneGpuClient other,
        AutoSearchOptions search, AutoSearchOptions otherSearch, AutoMatchTrace trace, int seed, int seat, ImportedDeck primary,
        ImportedDeck opponent, int lethalMs, int mullDraws)
    {
        int probedTurn = -1;
        return (game, legal) =>
        {
            var ctrl = legal[0].Controller;
            if (ctrl.PlayerId != seat || game.Step == Step.BEGIN_MULLIGAN || game.Turn == probedTurn) return false;
            var facts = trace.Facts(game, ctrl);
            var tasks = AutoFilterActions(legal, facts, ctrl.Choice != null, search.PlacementRule);
            if (tasks.Length < 2 || !LethalBound.Plausible(facts)) return false;
            probedTurn = game.Turn;
            int life = facts.Opponent.Hero.Health + facts.Opponent.Hero.Armor;
            long bound = LethalBound.UpperBound(facts);
            if (V7Lethal(game, seat, tasks, lethalMs) >= 0)
            {
                AutoWrite(output, new AutoLethalProbe(seed, seat, game.Turn, primary.Label, opponent.Label, true, true, true, 0, 0, 0, 0, life, bound));
                return false;
            }
            var more = Play(search.LethalK);
            var less = Play(0);
            double? laterMore = null, laterLess = null;
            if (more.Win != less.Win)
            {
                if (more.Win) laterLess = Finish(less.Game, less.Trace, less.Policy);
                else laterMore = Finish(more.Game, more.Trace, more.Policy);
            }
            AutoWrite(output, new AutoLethalProbe(seed, seat, game.Turn, primary.Label, opponent.Label, false, more.Win, less.Win,
                more.Steps, less.Steps, more.Ms, less.Ms, life, bound, laterMore, laterLess));
            return false;

            (bool Win, int Steps, double Ms, Game Game, AutoMatchTrace Trace, AutoStoneSeatPolicy Policy) Play(int lethalK)
            {
                var copy = game.CloneExact(history: true);
                var fork = trace.ForkReplay();
                var policy = new AutoStoneSeatPolicy(model, seed, seat, primary, 0, lethalMs, search with { LethalK = lethalK }, fork, group: 0, mullDraws);
                long started = Stopwatch.GetTimestamp();
                int steps = 0;
                for (; copy.State != State.COMPLETE && copy.Turn == game.Turn && steps < 200; steps++) Move(copy, fork, steps, policy, null);
                return (copy.State == State.COMPLETE && Winner(copy) == seat, steps, Stopwatch.GetElapsedTime(started).TotalMilliseconds, copy, fork, policy);
            }

            double Finish(Game copy, AutoMatchTrace fork, AutoStoneSeatPolicy policy)
            {
                var enemy = new AutoStoneSeatPolicy(other, seed, 3 - seat, opponent, 0, lethalMs, otherSearch, fork, group: 0, mullDraws);
                for (int step = 0; copy.State != State.COMPLETE; step++) Move(copy, fork, step, policy, enemy);
                int winner = Winner(copy);
                return winner == 0 ? .5 : winner == seat ? 1 : 0;
            }

            void Move(Game copy, AutoMatchTrace fork, int step, AutoStoneSeatPolicy policy, AutoStoneSeatPolicy enemy)
            {
                var options = Legal(copy, step);
                fork.BeforeDecision(copy);
                var task = (options[0].Controller.PlayerId == seat ? policy : enemy).Choose(copy, options, recordPolicy: false);
                fork.BeforeEndTurn(copy, options, task);
                fork.BeforeTask(copy, options, task, record: false);
                Apply(copy, task);
                fork.AfterTask(copy);
            }
        };
    }
}
