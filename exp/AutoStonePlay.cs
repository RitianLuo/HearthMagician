using System.Net;
using System.Text;
using System.Text.Json;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;
using SabberStoneCore.Model;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks.PlayerTasks;

// The browser controls a local simulator session. Never accept an external game state.
internal static partial class TurnValueExperiment
{
    private sealed class PlaySession
    {
        public Game Live;
        public AutoMatchTrace Trace;
        public AutoStoneSeatPolicy Ai;
        public PlayerTask AiMulligan;  // answered before the human was done: its count is shown afterwards
        public int Human, Seed, Step;
        public ImportedDeck HumanDeck, AiDeck;
        public List<PlayerTask> Legal;
        public string Id, Difficulty;
    }

    // Index only known card IDs. HTTP requests never supply filesystem paths.
    private static Dictionary<string, (FileInfo File, string Mime)> PlayArt(string root, byte[] catalog)
    {
        var images = new Dictionary<string, (FileInfo, string)>();
        if (!Directory.Exists(root)) return images;
        using var cards = JsonDocument.Parse(catalog);
        var ids = cards.RootElement.EnumerateObject().Select(c => c.Name).ToHashSet();
        var scan = new EnumerationOptions { AttributesToSkip = FileAttributes.ReparsePoint | FileAttributes.Hidden };
        foreach (string locale in new[] { "shared", "zhCN", "enUS" })
        {
            var folder = new DirectoryInfo(locale == "shared" ? root : Path.Combine(root, locale));
            if (!folder.Exists || folder.Attributes.HasFlag(FileAttributes.ReparsePoint)) continue;
            foreach (var file in folder.EnumerateFiles("*", scan))
            {
                string id = Path.GetFileNameWithoutExtension(file.Name);
                if (!ids.Contains(id) || file.Length is <= 0 or > 8388608) continue;
                string mime = file.Extension.ToLowerInvariant() switch
                {
                    ".png" => "image/png", ".jpg" or ".jpeg" => "image/jpeg", ".webp" => "image/webp", _ => null
                };
                if (mime != null) images[$"/art/{locale}/{id}"] = (file, mime);
            }
        }
        return images;
    }

    public static int AutoStonePlay(string[] args)
    {
        var options = V7Options(args);

        var page = File.ReadAllBytes(V7Required(options, "page"));
        var catalog = File.ReadAllBytes(V7Required(options, "catalog"));
        var art = PlayArt(options.GetValueOrDefault("art_dir"), catalog);
        var banner = File.ReadAllBytes(V7Required(options, "banner"));
        int http = V7Int(options, "http", 8766);
        var run = new AutoRun(options, seeds: 1);
        bool allowLegend = V7Int(options, "hand_prediction", 0) == 1;
        int mullDraws = V7Int(options, "mull_draws", 16);
        using var model = new AutoStoneGpuClient(V7Required(options, "model"));
        // One game per page: every call names its session id, so two tabs (or a test script) never share a game.
        var sessions = new Dictionary<string, PlaySession>(StringComparer.Ordinal);
        var rng = new Random();

        PlaySession Start(string humanDeck, string aiDeck, int seat, string difficulty)
        {
            // Only the preset name comes from the page. Each game keeps its own policy.
            if (difficulty is not ("normal" or "hard" or "legend"))
                throw new ArgumentException("Unknown difficulty.");
            if (difficulty == "legend" && !allowLegend)
                throw new ArgumentException("Legend requires a compatible hand prediction head.");
            var settings = new Dictionary<string, string>(options)
            {
                ["rollout_k"] = difficulty == "normal" ? "1" : "16",
                ["gumbel_scale"] = "0",
                ["ev_rerank_top"] = difficulty == "normal" ? "0" : "16",
                ["ev_prior_lambda"] = difficulty == "normal" ? "0" : "0.015",
                ["turn_search"] = difficulty == "legend" ? "32" : "0",
                ["reply_hands"] = difficulty == "legend" ? "head" : "",
            };
            if (difficulty == "legend")
            {
                settings["turn_prior"] = "0.02";
                settings["turn_minp"] = "0.005";
                settings["turn_final"] = "16";
                settings["reply_draws"] = "16";
                settings["reply_view"] = "own";
            }
            var search = AutoSearch(settings, duel: true);
            search.RequireClockHead(model);
            var v63 = AutoV63Context.Create(search, run.Brain);
            var truncOpp = AutoTruncOppContext.Create(search, settings, run);
            int lethalMs = difficulty == "normal" ? 0 : 15;
            ImportedDeck Pick(string label) => string.IsNullOrEmpty(label) ? run.Decks[rng.Next(run.Decks.Length)]
                : Array.Find(run.Decks, d => d.Label == label) ?? throw new ArgumentException($"Unknown deck {label}.");
            var s = new PlaySession { HumanDeck = Pick(humanDeck), AiDeck = Pick(aiDeck), Seed = rng.Next(1, int.MaxValue), Difficulty = difficulty };
            s.Human = seat is 1 or 2 ? seat : rng.Next(1, 3);
            int aiSeat = 3 - s.Human;
            // CreateGame(primary, opponent, seat): primary sits in `seat`. The AI is the primary, as in a duel.
            var (deck1, deck2) = aiSeat == 1 ? (s.AiDeck, s.HumanDeck) : (s.HumanDeck, s.AiDeck);
            s.Trace = new AutoMatchTrace(s.Seed, deck1, deck2, run.Brain, captureOpening: false, privileged: false)
                { UsesHandTokens = model.UsesHandTokens, PlacementRule = search.PlacementRule };
            s.Ai = new AutoStoneSeatPolicy(model, s.Seed, aiSeat, s.AiDeck, 0, lethalMs, search, s.Trace, group: 0, mullDraws,
                v63, truncOpp: truncOpp);
            s.Live = CreateGame(s.AiDeck, s.HumanDeck, aiSeat, s.Seed, run.Meta);
            return s;
        }
        // Plays AI decisions until the human must act or the game ends; returns the human-view frames of the AI moves.
        List<object> Advance(PlaySession s)
        {
            var frames = new List<object>();
            // The AI answered its mulligan first: the human learns how many cards it kept only now that both are done.
            if (s.AiMulligan != null && s.Live.Step != Step.BEGIN_MULLIGAN)
            {
                frames.Add(PlayFrame(s.Live, s.AiMulligan, s.Human, mulliganDone: true));
                s.AiMulligan = null;
            }
            while (s.Live.State != State.COMPLETE)
            {
                var legal = Legal(s.Live, s.Step);
                s.Trace.BeforeDecision(s.Live);
                if (legal[0].Controller.PlayerId == s.Human) { s.Legal = legal; return frames; }

                var task = s.Ai.Choose(s.Live, legal, false);
                bool mulligan = s.Live.Step == Step.BEGIN_MULLIGAN;
                var casts = new List<object>();  // filled by Do: the frame shows the board before the action
                if (mulligan && Seat(s.Live, s.Human).Choice != null)
                    s.AiMulligan = task;
                else
                    frames.Add(PlayFrame(s.Live, task, s.Human, casts: casts));

                casts.AddRange(Do(s, legal, task));
            }
            s.Legal = null;
            return frames;
        }

        List<object> Do(PlaySession s, List<PlayerTask> legal, PlayerTask task)
        {
            long before = s.Live.HistoryFacts.Query.Casts().Select(c => c.Sequence).DefaultIfEmpty(-1).Max();
            s.Trace.BeforeEndTurn(s.Live, legal, task);
            s.Trace.BeforeTask(s.Live, legal, task, false);
            Apply(s.Live, task);
            s.Trace.AfterTask(s.Live);
            s.Step++;
            return PlayCasts(s.Live, before, s.Human);
        }

        object Snapshot(PlaySession s, List<object> aiFrames, List<object> casts = null) => new
        {
            sid = s.Id, human = s.Human, humanDeck = s.HumanDeck.Label, aiDeck = s.AiDeck.Label,
            over = s.Live.State == State.COMPLETE, step = s.Step, winner = Winner(s.Live), aiFrames,
            casts, ai = options.GetValueOrDefault("ai_name"), difficulty = s.Difficulty,
            frame = PlayFrame(s.Live, null, s.Human),
            mulligan = s.Live.Step == Step.BEGIN_MULLIGAN,
            choice = s.Legal != null && s.Legal[0] is ChooseTask && s.Live.Step != Step.BEGIN_MULLIGAN
                ? s.Legal[0].Controller.Choice?.Choices.Select(id => PlayCard(s.Live.IdEntityDic[id])).ToArray() : null,
            legal = s.Legal?.Select((t, i) => PlayAction(t, i)).ToArray(),
        };

        string origin = $"http://127.0.0.1:{http}";
        using var listener = new HttpListener();
        listener.Prefixes.Add(origin + "/");
        listener.Start();
        Console.WriteLine($"AUTOSTONE_PLAY {origin}/");
        while (true)
        {
            var context = listener.GetContext();
            var request = context.Request;
            var response = context.Response;
            try
            {
                string path = request.Url!.AbsolutePath;

                if (request.HttpMethod == "GET")
                {
                    if (art.TryGetValue(path, out var image))
                    {
                        response.Headers["Cross-Origin-Resource-Policy"] = "same-origin";
                        image.File.Refresh();
                        if (!image.File.Exists || image.File.Attributes.HasFlag(FileAttributes.ReparsePoint)
                            || image.File.Length > 8388608)
                            Send(response, 404, "text/plain", []);
                        else Send(response, 200, image.Mime, File.ReadAllBytes(image.File.FullName));
                        continue;
                    }
                    switch (path)
                    {
                        case "/":
                        case "/play.html": Send(response, 200, "text/html; charset=utf-8", page); break;
                        case "/cards.json": Send(response, 200, "application/json", catalog); break;
                        case "/banner.webp": Send(response, 200, "image/webp", banner); break;
                        default: Send(response, 404, "text/plain", []); break;
                    }
                    continue;
                }
                if (request.HttpMethod != "POST" || request.Headers["Origin"] != origin ||
                    request.Headers["X-HearthMagician"] != "play" || request.ContentLength64 is < 0 or > 8192)
                {
                    Send(response, 403, "text/plain", []);
                    continue;
                }
                using var body = new StreamReader(request.InputStream, Encoding.UTF8);
                using var json = JsonDocument.Parse(body.ReadToEnd());
                var root = json.RootElement;
                string Str(string key) => root.TryGetProperty(key, out var v) ? v.GetString() : null;
                int Int(string key) => root.GetProperty(key).GetInt32();
                string sid = Str("sid") ?? "";
                sessions.TryGetValue(sid, out var current);
                object result;
                switch (path)
                {
                    case "/api/config":
                        result = new { allowLegend, device = options.GetValueOrDefault("device"), ai = options.GetValueOrDefault("ai_name"), art = art.Keys };
                        break;
                    case "/api/decks":
                        result = run.Decks.Select(d => new { label = d.Label, hero = d.Hero.Class.ToString() }).ToArray();
                        break;
                    case "/api/new":
                    {
                        var game = Start(Str("deck"), Str("aiDeck"), Int("seat"), Str("difficulty") ?? "hard");
                        game.Id = Guid.NewGuid().ToString("N");
                        result = Snapshot(game, Advance(game));
                        sessions.Remove(sid);
                        if (sessions.Count >= 16) sessions.Remove(sessions.Keys.First());
                        sessions.Add(game.Id, game);
                        break;
                    }
                    case "/api/state":
                        result = current == null ? new { none = true } : Snapshot(current, []);
                        break;
                    case "/api/act":
                    {
                        if (current?.Legal == null || current.Step != Int("step"))
                            throw new InvalidOperationException("Stale decision");
                        int i = Int("i");
                        if ((uint)i >= (uint)current.Legal.Count) throw new ArgumentException("Invalid action");
                        var legal = current.Legal;
                        current.Legal = null;
                        var casts = Do(current, legal, legal[i]);
                        result = Snapshot(current, Advance(current), casts);
                        break;
                    }
                    case "/api/concede":
                        sessions.Remove(sid);
                        result = new { ok = true };
                        break;
                    default: Send(response, 404, "text/plain", []); continue;
                }
                Send(response, 200, "application/json; charset=utf-8", JsonSerializer.SerializeToUtf8Bytes(result));
            }
            catch (Exception error) when (error is not OutOfMemoryException)
            {
                Console.Error.WriteLine(error);
                try { Send(response, 400, "application/json", JsonSerializer.SerializeToUtf8Bytes(new { error = error.Message })); }
                catch (Exception e) when (e is HttpListenerException or ObjectDisposedException or IOException) { }
            }
        }
    }

    private static void Send(HttpListenerResponse response, int status, string type, byte[] bytes)
    {
        response.Headers["Content-Security-Policy"] = "default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'unsafe-inline'; img-src 'self' blob:; frame-ancestors 'none'; base-uri 'none'";
        response.Headers["X-Content-Type-Options"] = "nosniff";
        response.StatusCode = status;
        response.ContentType = type;
        response.Headers["Cache-Control"] = "no-store";
        response.ContentLength64 = bytes.Length;
        response.OutputStream.Write(bytes);
        response.Close();
    }
}
