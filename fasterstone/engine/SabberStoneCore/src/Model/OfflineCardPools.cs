using SabberStoneCore.Identity;
using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Linq;
using SabberStoneCore.Actions;
using SabberStoneCore.Enums;

namespace SabberStoneCore.Model
{
    public static class OfflineCardPools
    {
        private static readonly CardClass[] PlayableClasses = PoolRequirement.PlayableClasses.Select(PoolRequirement.HeroClass).ToArray();
        private static readonly int PlayableClassMask = PlayableClasses.Aggregate(0, (mask, c) => mask | 1 << ((int)c - 1));
        private static readonly ConcurrentDictionary<(string, CardClass, OfflinePoolFilter, int, PoolDestination, bool, int), IReadOnlyList<Card>> Cache =
            new ConcurrentDictionary<(string, CardClass, OfflinePoolFilter, int, PoolDestination, bool, int), IReadOnlyList<Card>>();

        // The members a filter admits for a hero class (or, under AnyClass, for any class), before a source card and its
        // reprints are taken out: the same for every source, so only the first of them scans the catalogue. Threads that start
        // together wait for one scan.
        private static readonly ConcurrentDictionary<(string, CardClass, OfflinePoolFilter, PoolDestination), Lazy<OfflinePoolPolicy.Member[]>> Pools =
            new ConcurrentDictionary<(string, CardClass, OfflinePoolFilter, PoolDestination), Lazy<OfflinePoolPolicy.Member[]>>();
        // POOL_SCAN_MODE=check: also scan as before 12-23 and compare (pools here, reachable cards in PayloadRules.CaptureTracking).
        internal static readonly bool Check = Environment.GetEnvironmentVariable("POOL_SCAN_MODE") == "check";
        internal static long Checks;

        private const CardClass AnyClass = (CardClass)(-1);
        internal static OfflinePoolPolicy.Member[] Pool(OfflinePoolManifest manifest, CardClass heroClass, OfflinePoolFilter filter, PoolDestination destination) =>
            Pools.GetOrAdd((manifest.Hash, heroClass, filter, destination), _ => new Lazy<OfflinePoolPolicy.Member[]>(() =>
                // Without branches only the class term reads the hero class: test the other terms once for all classes.
                filter.AnyOf.Count != 0 ? Admitted(manifest, filter, destination).Where(m => Matches(m, heroClass, filter)).ToArray()
                : heroClass == AnyClass ? Admitted(manifest, filter, destination).Where(m => MatchesCard(m, heroClass, filter)).ToArray()
                : Pool(manifest, AnyClass, filter, destination).Where(m => MatchesClass(m, heroClass, filter)).ToArray())).Value;

        private static IEnumerable<OfflinePoolPolicy.Member> Admitted(OfflinePoolManifest manifest, OfflinePoolFilter filter, PoolDestination destination) =>
            (filter.Scope == PoolScope.Wild ? manifest.Standard.Concat(manifest.Past).OrderBy(m => m.DbfId)
                : filter.Scope == PoolScope.Standard ? (IEnumerable<OfflinePoolPolicy.Member>)manifest.Standard : manifest.Past)
            // Colossal bodies may be generated off-board, never selected for a direct summon/transform.
            // Tag 2247 marks a Colossal body. Tag 4538 marks a Herald Colossal, which is rejected from every pool.
            .Where(m => !m.Tags.TryGetValue(2247, out int colossal) || colossal <= 0 ||
                (destination == PoolDestination.Hand || destination == PoolDestination.Deck) &&
                (!m.Tags.TryGetValue(4538, out int herald) || herald <= 0));

        public static int PrintedClassMask(Card source)
        {
            if (source == null || source.Class == CardClass.NEUTRAL && source[GameTag.MULTIPLE_CLASSES] == 0 && source.MultiClassGroup == 0)
                return 0;
            int mask = 0;
            foreach (var c in PlayableClasses)
                if (CardClassRules.IsAllowedInDeck(source, c)) mask |= 1 << ((int)c - 1);
            return mask;
        }

        public static IReadOnlyList<Card> Candidates(OfflinePoolManifest manifest, CardClass heroClass,
            OfflinePoolFilter filter, int sourceDbfId, PoolDestination destination = PoolDestination.Hand, int? sourceClassMask = null) =>
            Candidates(manifest, heroClass, filter, sourceDbfId, destination, true, sourceClassMask);

        private static IReadOnlyList<Card> Candidates(OfflinePoolManifest manifest, CardClass heroClass,
            OfflinePoolFilter filter, int sourceDbfId, PoolDestination destination, bool allowDiscoverFallback, int? sourceClassMask = null)
        {
            if (manifest == null) throw new ArgumentNullException(nameof(manifest));
            if (!Enum.IsDefined(typeof(PoolDestination), destination)) throw new ArgumentOutOfRangeException(nameof(destination));
            // Runtime definitions may keep another card's class under a neutral generated-token ID.
            int classes = allowDiscoverFallback && filter.DiscoverFallback && filter.ClassMode == PoolClassMode.ControllerAndNeutral
                ? (sourceClassMask ?? PrintedClassMask(Cards.FromAssetId(sourceDbfId))) & PlayableClassMask : 0;
            return Cache.GetOrAdd((manifest.Hash, heroClass, filter, sourceDbfId, destination, allowDiscoverFallback, classes), _ => {
                int sourceIdentity = Cards.FromAssetId(sourceDbfId)?.Identity ?? sourceDbfId;
                // The source's reprints are the source too (#225).
                var eligible = Admitted(manifest, filter, destination).Where(m => !IsSource(m.DbfId, sourceDbfId, sourceIdentity));
                var selected = Pool(manifest, heroClass, filter, destination).Where(m => !IsSource(m.DbfId, sourceDbfId, sourceIdentity)).ToArray();
                if (Check)
                {
                    if (!selected.SequenceEqual(eligible.Where(m => Matches(m, heroClass, filter))))
                        throw new InvalidOperationException("The shared pool differs from a scan for source " + sourceDbfId);
                    System.Threading.Interlocked.Increment(ref Checks);
                }
                if (selected.Length == 0 && allowDiscoverFallback && filter.DiscoverFallback &&
                    filter.ClassMode == PoolClassMode.ControllerAndNeutral)
                {
                    // Unpinned empty-pool fallback; never fill a nonempty hero pool with source-class cards.
                    selected = eligible.Where(m => PlayableClasses.Any(c => (classes & 1 << ((int)c - 1)) != 0 && Matches(m, c, filter))).ToArray();
                }
                return Array.AsReadOnly(selected.Select(OfflinePoolManifest.Definition).ToArray());
            });
        }

        internal static OfflinePoolManifest Manifest(Game game)
        {
            if (game == null) throw new ArgumentNullException(nameof(game));
            if (game.LegacyPoolReplay) throw new InvalidOperationException("Offline pools are unavailable in schema-2 legacy replay mode.");
            return game.OfflinePools ?? throw new InvalidOperationException("Offline pools require StartGame.");
        }

        private static bool IsSource(int dbfId, int sourceDbfId, int sourceIdentity) =>
            dbfId == sourceDbfId || sourceDbfId != 0 && Cards.FromAssetId(dbfId)?.Identity == sourceIdentity;

        public static IReadOnlyList<Card> Candidates(Game game, CardClass heroClass,
            OfflinePoolFilter filter, int sourceDbfId, PoolDestination destination = PoolDestination.Hand, int? sourceClassMask = null) =>
            Candidates(Manifest(game), heroClass, filter, sourceDbfId, destination, sourceClassMask);

        public static Card[] SampleDistinct(Game game, OfflinePoolFilter filter, CardClass heroClass, int sourceDbfId, PoolDestination destination = PoolDestination.Hand, int? sourceClassMask = null) =>
            SampleDistinct(Manifest(game), game.Random, filter, heroClass, sourceDbfId, destination, sourceClassMask);

        public static Card Pick(Game game, OfflinePoolFilter filter, CardClass heroClass, int sourceDbfId, PoolDestination destination = PoolDestination.Hand) =>
            Pick(Manifest(game), game.Random, filter, heroClass, sourceDbfId, destination);

        // A card may explicitly generate noncollectible Past forms without admitting them to ordinary pools.
        internal static Card[] SamplePastDependencies(Game game, int sourceDbfId, GameTag keyword,
            IEnumerable<string> excludedCardIds = null)
        {
            var manifest = Manifest(game);
            var source = manifest.Standard.Concat(manifest.Past).FirstOrDefault(member => member.DbfId == sourceDbfId);
            if (source == null) return Array.Empty<Card>();
            var excluded = excludedCardIds == null ? new HashSet<string>(StringComparer.Ordinal) :
                new HashSet<string>(excludedCardIds, StringComparer.Ordinal);
            var candidates = CardIdentity.Distinct(source.DependencyIds.Select(Cards.FromId)
                .Where(card => card.Implemented && !card.Collectible && card[keyword] != 0)
                .Where(card => !excluded.Contains(card.Id))
                .OrderBy(card => card.AssetId).ToArray());
            return candidates.ChooseNElements(3, game.Random);
        }

        // Pool scans can visit thousands of members. Do not box the same enum for every candidate.
        private static class Names<T> where T : struct, Enum
        {
            private static readonly Dictionary<T, string> Values = Enum.GetValues(typeof(T)).Cast<T>()
                .Distinct().ToDictionary(v => v, v => v.ToString());
            internal static string Get(T value) => Values.TryGetValue(value, out var text) ? text : value.ToString();
        }

        private static bool MatchesAny(OfflinePoolPolicy.Member m, CardClass heroClass, IReadOnlyList<OfflinePoolFilter> branches)
        {
            for (int i = 0; i < branches.Count; ++i)
                if (Matches(m, heroClass, branches[i])) return true;
            return branches.Count == 0;
        }

        private static bool Matches(OfflinePoolPolicy.Member m, CardClass heroClass, OfflinePoolFilter f) =>
            MatchesCard(m, heroClass, f) && MatchesClass(m, heroClass, f);

        private static bool MatchesClass(OfflinePoolPolicy.Member m, CardClass heroClass, OfflinePoolFilter f)
        {
            if (f.ClassMode == PoolClassMode.Any) return true;
            string hero = ClassName(heroClass);
            return f.ClassMode == PoolClassMode.ControllerAndNeutral && (m.Classes.Contains(hero) || m.Classes.Contains("NEUTRAL")) ||
                f.ClassMode == PoolClassMode.OtherClass && !m.Classes.Contains(hero) && !m.Classes.Contains("NEUTRAL") ||
                f.ClassMode == PoolClassMode.Exact && m.Classes.Contains(ClassName(f.ExactClass.Value));
        }

        private static bool MatchesCard(OfflinePoolPolicy.Member m, CardClass heroClass, OfflinePoolFilter f)
        {
            // Tag 4754 marks an Old God. Old Gods are left out of ordinary pools; they appear only when the
            // filter asks for the tag itself or names the card.
            bool oldGod = m.Tags.TryGetValue(4754,out int oldGodTag) && oldGodTag > 0;
            return (!f.ExactAttack.HasValue || m.Attack == f.ExactAttack.Value) &&
                (!f.AttackParity.HasValue || m.Attack % 2 == f.AttackParity.Value) &&
                (!f.CostParity.HasValue || m.Cost % 2 == f.CostParity.Value) &&
                (f.CardIds == null || f.CardIds.Contains(m.CardId)) &&
                MatchesAny(m, heroClass, f.AnyOf) && (!oldGod || f.Keyword == (GameTag)4754 || f.CardIds?.Contains(m.CardId) == true) && (!f.Type.HasValue || m.Type == Names<CardType>.Get(f.Type.Value)) &&
                (!f.MinCost.HasValue || m.Cost >= f.MinCost.Value) && (!f.MaxCost.HasValue || m.Cost <= f.MaxCost.Value) &&
                (!f.Race.HasValue || IsRace(m, f.Race.Value)) &&
                (!f.MultipleMinionTypes || m.Races.Count > 1 || m.Races.Contains("ALL")) &&
                (!f.SpellSchool.HasValue || School(m.SpellSchool) == f.SpellSchool.Value) &&
                (!f.Rarity.HasValue || m.Rarity == Names<Rarity>.Get(f.Rarity.Value)) &&
                (!f.Keyword.HasValue || (m.Tags.TryGetValue((int)f.Keyword.Value, out int value) && value > 0));
        }

        // Native class 14 has no named value in the legacy engine enum.
        internal static string ClassName(CardClass value) => (int)value == 14 ? "DEMONHUNTER" : Names<CardClass>.Get(value);
        private static int School(string school)
        {
            switch (school)
            {
                case "NONE": return 0; case "ARCANE": return 1; case "FIRE": return 2;
                case "FROST": return 3; case "NATURE": return 4; case "HOLY": return 5;
                case "SHADOW": return 6; case "FEL": return 7;
                default: throw new InvalidOperationException("Unknown catalog spell school: " + school);
            }
        }
        private static bool IsRace(OfflinePoolPolicy.Member member, Race race)
        {
            // Same ALL/minion-type semantics as Card.IsRace, using pinned catalog metadata.
            if (race == Race.ALL) return member.Races.Contains("ALL");
            switch (race)
            {
                case Race.DRAENEI: case Race.UNDEAD: case Race.MURLOC: case Race.DEMON:
                case Race.MECHANICAL: case Race.ELEMENTAL: case Race.BEAST: case Race.TOTEM:
                case Race.PIRATE: case Race.DRAGON: case Race.QUILBOAR: case Race.NAGA:
                    return member.Races.Contains("ALL") || member.Races.Contains(race.ToString());
                default: return false;
            }
        }

        internal static Card[] SampleDistinct(OfflinePoolManifest manifest, Util.DeepCloneableRandom random,
            OfflinePoolFilter filter, CardClass heroClass, int sourceDbfId, PoolDestination destination = PoolDestination.Hand, int? sourceClassMask = null)
        {
            if (random == null) throw new ArgumentNullException(nameof(random));
            var candidates = Candidates(manifest, heroClass, filter, sourceDbfId, destination, sourceClassMask);
            // Two printings of one card are one choice (#225): a pick that repeats a chosen card is dropped and redrawn, so a pool
            // without reprints consumes exactly the draws it always did.
            if (candidates.Count <= 3) return CardIdentity.Distinct(candidates.ToArray());
            var indices = Enumerable.Range(0, candidates.Count).ToArray();
            var result = new Card[3];
            int live = indices.Length;
            for (int i = 0; i < result.Length; i++)
            {
                if (live - i <= 0) return result.Take(i).ToArray();
                // Existing Game.Random API: Next(bound) consumes exactly one primitive draw.
                int j = i + random.Next(live - i);
                int swap = indices[i]; indices[i] = indices[j]; indices[j] = swap;
                Card pick = candidates[indices[i]];
                bool repeated = false;
                for (int k = 0; k < i; k++) if (result[k].IsSameCardAs(pick)) { repeated = true; break; }
                if (repeated)
                {
                    live--;
                    int tail = indices[live]; indices[live] = indices[i]; indices[i] = tail;
                    i--;
                    continue;
                }
                result[i] = pick;
            }
            return result;
        }

        internal static Card Pick(OfflinePoolManifest manifest, Util.DeepCloneableRandom random,
            OfflinePoolFilter filter, CardClass heroClass, int sourceDbfId, PoolDestination destination = PoolDestination.Hand)
        {
            if (random == null) throw new ArgumentNullException(nameof(random));
            var candidates = Candidates(manifest, heroClass, filter, sourceDbfId, destination, false);
            return candidates.Count == 0 ? null : candidates[random.Next(candidates.Count)];
        }

        /// <summary>Pick with rejected cards left out first: the same pool and empty-pool fallback setting (off) as Pick, one Next(count) draw.</summary>
        internal static Card Pick(Game game, OfflinePoolFilter filter, CardClass heroClass, int sourceDbfId, PoolDestination destination, Func<Card, bool> exclude)
        {
            var candidates = Candidates(Manifest(game), heroClass, filter, sourceDbfId, destination, false).Where(card => !exclude(card)).ToArray();
            return candidates.Length == 0 ? null : candidates[game.Random.Next(candidates.Length)];
        }
    }
}
