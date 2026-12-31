// The enemy's archetype as input of the mulligan head alone (checkpoint config mull_decks). Nothing else of the model sees it.
//   mull_opp=true   self-play: the true archetype; mull_hide of the seats are told nothing (id 0), as for decks without a row
//   mull_opp=bayes  evaluation and real games: only the enemy's class is known. The keep chance is the average over the archetypes of the
//                   class, weighted by their ladder share; ladder decks without a row count as id 0
//   mull_opp=off    id 0 always
// The id travels in the position field of the mulligan action, which has no other use there: -1 - id. Table: exp/make_archetypes.py.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.Json;
using SabberStoneCore.Enums;

internal static partial class TurnValueExperiment
{
    private sealed class MullDecks
    {
        private sealed record Row(int id, string card_class, double share);
        private readonly Dictionary<string, Row> rows;
        private readonly Dictionary<string, double> other;

        private static readonly Lazy<MullDecks> table = new(() => new MullDecks(
            Environment.GetEnvironmentVariable("AUTOSTONE_ARCHETYPES") is { Length: > 0 } path ? path : V7Path("decks/archetypes.json")));
        public static MullDecks Table => table.Value;

        public MullDecks(string path)
        {
            using var json = JsonDocument.Parse(File.ReadAllText(path));
            rows = json.RootElement.GetProperty("archetypes").Deserialize<Dictionary<string, Row>>();
            other = json.RootElement.GetProperty("other").Deserialize<Dictionary<string, double>>();
            if (rows.Values.Any(r => r.id < 1 || !(r.share >= 0)) || rows.Values.Select(r => r.id).Distinct().Count() != rows.Count)
                throw new InvalidDataException($"{path}: ids must be positive and different, shares not negative.");
        }

        public static string Archetype(string label) => label.LastIndexOf(" #", StringComparison.Ordinal) is > 0 and var at &&
            label[(at + 2)..].All(char.IsAsciiDigit) ? label[..at] : label;

        public int Id(string label) => rows.TryGetValue(Archetype(label), out var row) ? row.id
            : throw new InvalidDataException($"No archetype row for the deck '{label}': run exp/make_archetypes.py --decks.");

        /// <summary>What the enemy may play, by its class: ids and chances that sum to 1.</summary>
        public (int Id, double Weight)[] Prior(CardClass enemy)
        {
            string name = enemy.ToString();
            var known = rows.Values.Where(r => r.card_class == name && r.share > 0).OrderBy(r => r.id).Select(r => (r.id, r.share)).ToList();
            double rest = other.GetValueOrDefault(name);
            if (rest > 0 || known.Count == 0) known.Add((0, rest > 0 ? rest : 1));
            double sum = known.Sum(k => k.Item2);
            return [.. known.Select(k => (k.Item1, k.Item2 / sum))];
        }
    }

    private static string ReadMullOpp(Dictionary<string, string> options, string key, string fallback)
    {
        string mode = options.GetValueOrDefault(key, fallback).ToLowerInvariant();
        return mode is "true" or "bayes" or "off" ? mode : throw new ArgumentException($"Expected {key}=true, bayes or off.");
    }
}
