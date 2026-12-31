using System.Text.Json;
using SabberStoneCore.Model;

internal static partial class TurnValueExperiment
{
    private static Card TryCard(string cardId)
    {
        if (string.IsNullOrEmpty(cardId)) return null;
        try { return Cards.FromId(cardId); }
        catch (KeyNotFoundException) { return null; }
        catch (ArgumentException) { return null; }
    }

    // validate-decks <raw.json>
    public static int ValidateDecks(string[] args)
    {
        if (args.Length < 1) { Console.Error.WriteLine("Usage: Experiment validate-decks <raw.json>"); return 2; }
        var meta = ExperimentMeta.Load("black-empire");
        using var doc = JsonDocument.Parse(File.ReadAllText(args[0]));
        var results = new List<object>();
        foreach (var el in doc.RootElement.EnumerateArray())
        {
            int rank = el.GetProperty("rank").GetInt32();
            string arch = el.GetProperty("arch").GetString() ?? "";
            string title = el.GetProperty("title").GetString() ?? "";
            string date = el.GetProperty("date").GetString() ?? "";
            string code = el.GetProperty("code").GetString() ?? "";
            try
            {
                var d = ImportedDeck.Parse(arch, code, meta);
                results.Add(new
                {
                    ok = true, rank, arch, title, date, code,
                    heroClass = d.Hero.Class.ToString(),
                    cards = d.Main.Select(c => c.Id).OrderBy(x => x, StringComparer.Ordinal).ToArray()
                });
            }
            catch (Exception ex)
            {
                results.Add(new { ok = false, rank, arch, title, date, code, error = ex.Message });
            }
        }
        Console.WriteLine(JsonSerializer.Serialize(results));
        return 0;
    }
}
