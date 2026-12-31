internal static partial class TurnValueExperiment
{
    // The first move after a random outcome may also request a lower-ranked branch.
    private static int ReplayPolicyMove(AutoAction[] actions, float[] raw, int rank, double minProbability)
    {
        var cards = CollapseSlots(actions, raw);
        if (rank <= 0) return V7Select(cards, 0, null);
        if (rank >= cards.Length) return -1;
        int move = Enumerable.Range(0, cards.Length).OrderByDescending(i => cards[i]).ElementAt(rank);
        return AutoLogProb(cards, move, 1) < Math.Log(minProbability) ? -1 : move;
    }
}
