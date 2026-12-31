using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Collections.ObjectModel;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.Serialization;
using System.Text;
using SabberStoneCore.Config;
using SabberStoneCore.Kettle;
using SabberStoneCore.Model.Entities;
using SabberStoneCore.Tasks;

namespace SabberStoneCore.Model.Snapshots
{
    // A bounded, reference-preserving field codec for the closed legacy schema. Materialization
    // uses only collection/empty-manager constructors, never gameplay tasks or aura activations.
    // Collections store logical contents (including order), never CLR hash tables/capacities.
    internal sealed class SnapshotCodec
    {
        private const int MaxItems = 1000000;
        internal const int MaxBytes = 64 * 1024 * 1024;
        private Dictionary<object, int> _written = new Dictionary<object, int>(ReferenceEquality.Instance);
        private List<object> _read = new List<object>();
        // Working storage of this thread's last snapshot. A Rewind game takes several of about the same size, and growing
        // new tables for each fills the large-object heap.
        [ThreadStatic] private static MemoryStream _spareStream;
        [ThreadStatic] private static Dictionary<object, int> _spareWritten;
        [ThreadStatic] private static List<object> _spareRead;
        private readonly ContinuationRegistry _continuations = ContinuationRegistry.Instance.Value;
        // 0: historical; 1: batch-13; 2: Health cost; 3: displays; 4: held forms/pools; 5: targeting; 6: listener trigger predicates; 7: Discover fallback.
        private const byte LatestDefinition = 7;
        private byte _definitionVersion = LatestDefinition;
        private bool _definitionNeedsUpgrade;
        private bool _definitionNeedsTargetingUpgrade;
        private bool _definitionNeedsTriggerUpgrade;
        private bool _definitionNeedsDiscoverUpgrade;
        private BinaryWriter _writer;
        private BinaryReader _reader;
        private Game _restoreRoot;
        private readonly Dictionary<Type, object> _runtimeServices;
        private readonly bool? _runtimeLogging;
        private enum Kind : byte { Null, Scalar, Reference, Object, Collection, Callback, CardDefinition, TaskRecipe, Bytes }

        internal SnapshotCodec(Game rewindRuntime = null)
        {
            if (rewindRuntime == null) return;
            _runtimeLogging = rewindRuntime.Logging;
            _runtimeServices = new Dictionary<Type, object> {
                [typeof(PowerHistory)] = rewindRuntime.PowerHistory,
                [typeof(Util.DeepCloneableRandom)] = rewindRuntime.Random,
                [typeof(Queue<LogEntry>)] = rewindRuntime.Logs
            };
        }

        internal static string EncodeDefinition(Card card, bool detached = false)
        {
            byte version = card.HasBoardHistoryDisplays ? (byte)3 : card.HealthCostCondition != null ? (byte)2 :
                card.Dormant == null && card.Shatter == null && card.HandProgress == null
                && !card.CopyHandTrigger && !card.ExpiresOnHandExit && card.Power?.LocationActivation?.TargetCondition == null ? (byte)0 : (byte)1;
            return EncodeDefinition(detached ? card.Clone() : card, version);
        }

        private static string EncodeDefinition(Card card, byte version)
        {
            var codec = new SnapshotCodec { _definitionVersion = version };
            using (var stream = new MemoryStream())
            using (codec._writer = new BinaryWriter(stream, Encoding.UTF8, true))
            {
                // Preserve both published layouts. FF FF <version> cannot be an old root record kind.
                if (codec._definitionVersion > 0) codec._writer.Write((byte)255);
                if (codec._definitionVersion > 1) { codec._writer.Write((byte)255); codec._writer.Write(codec._definitionVersion); }
                codec.Write(card, 0);
                // Detect extensions throughout nested recipes; retain old bytes when all new fields are default.
                if (codec._definitionNeedsDiscoverUpgrade) return EncodeDefinition(card, (byte)7);
                if (codec._definitionNeedsTriggerUpgrade) return EncodeDefinition(card, (byte)6);
                if (codec._definitionNeedsTargetingUpgrade) return EncodeDefinition(card, (byte)5);
                if (codec._definitionNeedsUpgrade) return EncodeDefinition(card, (byte)4);
                return Convert.ToBase64String(stream.ToArray());
            }
        }
        internal static Card DecodeDefinition(string data)
        {
            var bytes = Convert.FromBase64String(data);
            if (bytes.Length > MaxBytes) throw new SerializationException("History definition exceeds size limit.");
            var codec = new SnapshotCodec { _definitionVersion = bytes.Length > 0 && bytes[0] == 255 ? (byte)1 : (byte)0 };
            using (var stream = new MemoryStream(bytes, false))
            using (codec._reader = new BinaryReader(stream, Encoding.UTF8, true))
            {
                if (codec._definitionVersion > 0)
                {
                    codec._reader.ReadByte();
                    if (bytes.Length > 1 && bytes[1] == 255)
                    {
                        codec._reader.ReadByte();
                        if (bytes.Length < 3 || (codec._definitionVersion = codec._reader.ReadByte()) < 2 || codec._definitionVersion > 7)
                            throw new SerializationException("Unsupported history definition version.");
                    }
                }
                var card = codec.Read(0) as Card;
                if (card == null || stream.Position != stream.Length) throw new SerializationException("Invalid history definition.");
                return card;
            }
        }

        internal byte[] Save(Game game)
        {
            var stream = _spareStream ?? new MemoryStream();
            if (_spareWritten != null) _written = _spareWritten;
            _spareStream = null; _spareWritten = null;
            try
            {
                stream.SetLength(0);
                return Save(game, stream);
            }
            finally
            {
                _written.Clear();
                if (stream.Capacity <= 1 << 24) { _spareStream = stream; _spareWritten = _written; }
            }
        }

        private byte[] Save(Game game, MemoryStream stream)
        {
            using (_writer = new BinaryWriter(stream, Encoding.UTF8, true))
            {
                _writer.Write("SabberStone/decision-snapshot");
                var reveals = game.PowerHistory?.SnapshotHandReveals();
                bool hasReveals = reveals != null && reveals.Count != 0;
                bool legacyBoardTransformAge = game.LegacyBoardTransformAgeReplay;
                // Only legacy replays need v5. Other snapshots keep their layout and schema fingerprint.
                _writer.Write(legacyBoardTransformAge ? 5 : hasReveals ? 4 : game.EnableCorpses ? 3 : 2);
                _writer.Write(SnapshotSchema.Fingerprint);
                _writer.Write(typeof(Game).Module.ModuleVersionId.ToString("N"));
                if (legacyBoardTransformAge)
                    _writer.Write((byte)((game.EnableCorpses ? 1 : 0) | (hasReveals ? 2 : 0)));
                else if (hasReveals || game.EnableCorpses)
                    _writer.Write(game.EnableCorpses);
                var manifest = game.OfflinePools ?? throw new SerializationException("Missing snapshot offline pool manifest.");
                _writer.Write(manifest.PolicyVersion);
                _writer.Write(manifest.Hash);
                Write(game, 0);
                if (hasReveals) Write(reveals, 0);
                if (stream.Length > MaxBytes) throw new NotSupportedException("Snapshot exceeds size limit.");
                return stream.ToArray();
            }
        }

        internal Game Load(byte[] data, Game restoreRoot = null, OfflinePoolManifest pools = null)
        {
            if (_spareRead != null) _read = _spareRead;
            _spareRead = null;
            try { return LoadGame(data, restoreRoot, pools); }
            finally
            {
                _read.Clear();
                if (_read.Capacity <= 1 << 20) _spareRead = _read;
            }
        }

        private Game LoadGame(byte[] data, Game restoreRoot, OfflinePoolManifest pools)
        {
            _restoreRoot = restoreRoot;
            if (data == null) throw new ArgumentNullException(nameof(data));
            if (data.Length > MaxBytes) throw new SerializationException("Snapshot exceeds size limit.");
            try
            {
                using (var stream = new MemoryStream(data, false))
                using (_reader = new BinaryReader(stream, Encoding.UTF8, true))
                {
                    if (_reader.ReadString() != "SabberStone/decision-snapshot")
                        throw new SerializationException("Unsupported snapshot format.");
                    int version = _reader.ReadInt32();
                    if (version < 2 || version > 5 || _reader.ReadString() != SnapshotSchema.Fingerprint ||
                        _reader.ReadString() != typeof(Game).Module.ModuleVersionId.ToString("N"))
                        throw new SerializationException("Unsupported snapshot format or engine schema.");
                    bool legacyBoardTransformAge = version == 5;
                    byte flags = version >= 3 ? _reader.ReadByte() : (byte)0;
                    if (flags > (legacyBoardTransformAge ? 3 : 1))
                        throw new SerializationException("Invalid snapshot configuration flags.");
                    string policyVersion = _reader.ReadString();
                    string manifestHash = _reader.ReadString();
                    var manifest = pools ?? restoreRoot?.OfflinePools ?? OfflinePoolManifest.ValidateInstalled(policyVersion, manifestHash);
                    if (manifest.PolicyVersion != policyVersion || manifest.Hash != manifestHash)
                        throw new SerializationException("Snapshot offline pool policy/hash missing or mismatched.");
                    var game = Read(0) as Game ?? throw new SerializationException("Snapshot root must be a game.");
                    if (version == 4 || legacyBoardTransformAge && (flags & 2) != 0) {
                        var reveals = Read(0) as Dictionary<int, PowerHistoryEntity>
                            ?? throw new SerializationException("Missing public hand observations.");
                        if (_runtimeServices == null) game.PowerHistory.RestoreHandReveals(reveals);
                    }
                    if (stream.Position != stream.Length) throw new SerializationException("Trailing snapshot data.");
                    game.RestoreSnapshotConfiguration((flags & 1) != 0, legacyBoardTransformAge);
                    game.RestoreOfflinePools(manifest);
                    return game;
                }
            }
            catch (Exception e) when (e is EndOfStreamException || e is ArgumentException || e is InvalidCastException || e is TargetInvocationException)
            {
                throw new SerializationException("Invalid snapshot data.", e);
            }
        }

        // What the codec asks reflection about a type, kept per type: a snapshot holds tens of thousands of values of a few
        // hundred types.
        private sealed class Shape
        {
            private static readonly ConcurrentDictionary<Type, Shape> Known = new ConcurrentDictionary<Type, Shape>();
            private static readonly Func<Type, Shape> Read = type => new Shape(type);
            internal static Shape Of(Type type) => Known.GetOrAdd(type, Read);

            private readonly Type _type;
            private readonly FieldInfo[][] _fields = new FieldInfo[LatestDefinition + 1][];
            private byte[] _key;
            private Filler _filler;
            internal readonly bool Scalar, Collection, Stack;
            private Shape(Type type)
            {
                _type = type;
                Scalar = SnapshotCodec.Scalar(type);
                Collection = SnapshotCodec.Collection(type);
                Stack = type.IsGenericType && type.GetGenericTypeDefinition() == typeof(Stack<>);
            }
            internal byte[] Key => _key ??= TypeKey(_type);
            internal Filler Filler => _filler ??= Filler.For(_type);
            internal FieldInfo[] Fields(byte definitionVersion) =>
                _fields[definitionVersion] ??= SnapshotSchema.Fields(_type).Where(field => Saved(field, definitionVersion)).ToArray();
        }

        // Creates and fills a collection of one type without a reflection call per item.
        private abstract class Filler
        {
            internal abstract object Create(int count);
            // items: what Create returned, or what a read-only wrapper wraps.
            internal abstract void Add(object items, int index, object item);
            internal virtual object Finish(object items) => items;

            internal static Filler For(Type type)
            {
                Type generic = type.IsArray ? typeof(ArrayFiller<>) : FillerOf(type.GetGenericTypeDefinition());
                return (Filler)Activator.CreateInstance(generic.MakeGenericType(type.IsArray ? new[] { type.GetElementType() } : type.GetGenericArguments()));
            }
            private static Type FillerOf(Type definition) =>
                definition == typeof(List<>) ? typeof(ListFiller<>) : definition == typeof(Dictionary<,>) ? typeof(DictionaryFiller<,>) :
                definition == typeof(Queue<>) ? typeof(QueueFiller<>) : definition == typeof(Stack<>) ? typeof(StackFiller<>) :
                definition == typeof(HashSet<>) ? typeof(HashSetFiller<>) : definition == typeof(ReadOnlyCollection<>) ? typeof(ReadOnlyFiller<>) :
                definition == typeof(ReadOnlyDictionary<,>) ? typeof(ReadOnlyDictionaryFiller<,>) :
                throw new SerializationException("Unsupported snapshot collection: " + definition.FullName);
            protected static T Cast<T>(object item) => item == null ? default : (T)item;
        }
        private sealed class ArrayFiller<T> : Filler
        {
            internal override object Create(int count) => new T[count];
            internal override void Add(object items, int index, object item) => ((T[])items)[index] = Cast<T>(item);
        }
        private class ListFiller<T> : Filler
        {
            internal override object Create(int count) => new List<T>(count);
            internal override void Add(object items, int index, object item) => ((List<T>)items).Add(Cast<T>(item));
        }
        private sealed class ReadOnlyFiller<T> : ListFiller<T>
        {
            internal override object Finish(object items) => new ReadOnlyCollection<T>((List<T>)items);
        }
        private sealed class QueueFiller<T> : Filler
        {
            internal override object Create(int count) => new Queue<T>(count);
            internal override void Add(object items, int index, object item) => ((Queue<T>)items).Enqueue(Cast<T>(item));
        }
        private sealed class StackFiller<T> : Filler
        {
            internal override object Create(int count) => new Stack<T>(count);
            internal override void Add(object items, int index, object item) => ((Stack<T>)items).Push(Cast<T>(item));
        }
        private sealed class HashSetFiller<T> : Filler
        {
            internal override object Create(int count) => new HashSet<T>(count);
            internal override void Add(object items, int index, object item) => ((HashSet<T>)items).Add(Cast<T>(item));
        }
        private class DictionaryFiller<TKey, TValue> : Filler
        {
            internal override object Create(int count) => new Dictionary<TKey, TValue>(count);
            internal override void Add(object items, int index, object item)
            {
                var pair = (KeyValuePair<TKey, TValue>)item;
                ((Dictionary<TKey, TValue>)items).Add(pair.Key, pair.Value);
            }
        }
        private sealed class ReadOnlyDictionaryFiller<TKey, TValue> : DictionaryFiller<TKey, TValue>
        {
            internal override object Finish(object items) => new ReadOnlyDictionary<TKey, TValue>((Dictionary<TKey, TValue>)items);
        }

        private void WriteType(Shape shape) => _writer.Write(shape.Key);

        private static byte[] TypeKey(Type type)
        {
            using (var stream = new MemoryStream())
            using (var writer = new BinaryWriter(stream))
            {
                WriteType(writer, type);
                writer.Flush();
                return stream.ToArray();
            }
        }

        private static void WriteType(BinaryWriter writer, Type type)
        {
            if (type.IsArray) { writer.Write(-1); WriteType(writer, type.GetElementType()); return; }
            writer.Write(SnapshotSchema.Id(type.IsGenericType ? type.GetGenericTypeDefinition() : type));
            if (type.IsGenericType)
                foreach (Type argument in type.GetGenericArguments()) WriteType(writer, argument);
        }

        private static readonly ConcurrentDictionary<Type, Type> ArrayTypes = new ConcurrentDictionary<Type, Type>();
        private static readonly ConcurrentDictionary<Type, int> GenericArguments = new ConcurrentDictionary<Type, int>();
        private static readonly ConcurrentDictionary<(Type, Type, Type, Type), Type> GenericTypes = new ConcurrentDictionary<(Type, Type, Type, Type), Type>();

        private Type ReadType(int depth = 0)
        {
            if (depth > 20) throw new SerializationException("Snapshot type nesting limit.");
            int id = _reader.ReadInt32();
            if (id == -1) return ArrayTypes.GetOrAdd(ReadType(depth + 1), element => element.MakeArrayType());
            Type type = SnapshotSchema.Type(id);
            // No generic type of the schema has more than three arguments (ValueTuple).
            int arguments = GenericArguments.GetOrAdd(type, t => t.IsGenericTypeDefinition ? t.GetGenericArguments().Length : 0);
            if (arguments == 0) return type;
            Type first = ReadType(depth + 1), second = arguments > 1 ? ReadType(depth + 1) : null, third = arguments > 2 ? ReadType(depth + 1) : null;
            return GenericTypes.GetOrAdd((type, first, second, third), key => key.Item1.MakeGenericType(
                new[] { key.Item2, key.Item3, key.Item4 }.Where(argument => argument != null).ToArray()));
        }

        private static bool Scalar(Type type) => type.IsPrimitive || type.IsEnum || type == typeof(string) ||
            type == typeof(DateTime) || type == typeof(TimeSpan);

        private static bool Collection(Type type) => type.IsArray || type.IsGenericType && new[] {
            typeof(List<>), typeof(Dictionary<,>), typeof(Queue<>), typeof(Stack<>), typeof(HashSet<>),
            typeof(ReadOnlyCollection<>), typeof(ReadOnlyDictionary<,>) }.Contains(type.GetGenericTypeDefinition());

        private void Write(object value, int depth)
        {
            if (depth > 256 || _written.Count > MaxItems) throw new NotSupportedException("Snapshot state exceeds graph limits.");
            if (value == null) { _writer.Write((byte)Kind.Null); return; }
            Type type = value.GetType();
            var shape = Shape.Of(type);
            // Legacy card scripts use reference equality (notably Kazakus exclusion sampling).
            // Only generated cards are materialized; catalogue identities must stay canonical.
            if (value is Card card && (ReferenceEquals(card, Card.CardGame) || ReferenceEquals(card, Card.CardPlayer) ||
                ReferenceEquals(card, Cards.FromId(card.Id))))
            {
                _writer.Write((byte)Kind.CardDefinition);
                _writer.Write(ReferenceEquals(card, Card.CardGame) ? "$game" : ReferenceEquals(card, Card.CardPlayer) ? "$player" : card.Id);
                return;
            }
            if (shape.Scalar)
            {
                _writer.Write((byte)Kind.Scalar);
                WriteType(shape);
                if (type == typeof(int)) _writer.Write((long)(int)value);
                else if (type == typeof(string)) _writer.Write((string)value);
                else if (type == typeof(bool)) _writer.Write((bool)value);
                else if (type == typeof(float)) _writer.Write((float)value);
                else if (type == typeof(double)) _writer.Write((double)value);
                else if (type == typeof(ulong)) _writer.Write((ulong)value);
                else if (type == typeof(DateTime)) _writer.Write(((DateTime)value).ToBinary());
                else if (type == typeof(TimeSpan)) _writer.Write(((TimeSpan)value).Ticks);
                else _writer.Write(Convert.ToInt64(value));
                return;
            }
            if (value is Delegate callbacks)
            {
                _writer.Write((byte)Kind.Callback);
                Delegate[] list = _continuations.IsDefinition(callbacks) ? new[] { callbacks } : callbacks.GetInvocationList();
                _writer.Write(list.Length);
                foreach (Delegate callback in list)
                {
                    string key = _continuations.Key(callback);
                    _writer.Write(key);
                    Write(_continuations.IsDefinition(key) ? null : callback.Target, depth + 1);
                }
                return;
            }
            if (!_written.TryAdd(value, _written.Count))
            {
                _writer.Write((byte)Kind.Reference);
                _writer.Write(_written[value]);
                return;
            }
            if (value is byte[] bytes)
            {
                _writer.Write((byte)Kind.Bytes);
                _writer.Write(bytes.Length);
                _writer.Write(bytes);
                return;
            }
            _writer.Write((byte)(value is ISimpleTask ? Kind.TaskRecipe : shape.Collection ? Kind.Collection : Kind.Object));
            if (value is ISimpleTask) _writer.Write(_continuations.TaskKey(type));
            else WriteType(shape);
            if (shape.Collection)
            {
                object[] items = ((IEnumerable)value).Cast<object>().ToArray();
                // Stack enumeration is top-first; loading pushes bottom-first.
                if (shape.Stack) Array.Reverse(items);
                _writer.Write(items.Length);
                foreach (object item in items) Write(item, depth + 1);
            }
            else
            {
                if (_definitionVersion < 7 && SnapshotSchema.Fields(type).Where(DiscoverDefinitionField)
                    .Any(field => Equals(field.GetValue(value), true))) _definitionNeedsDiscoverUpgrade = true;
                if (_definitionVersion < 6 && SnapshotSchema.Fields(type).Where(TriggerDefinitionField)
                    .Any(field => field.GetValue(value) != null)) _definitionNeedsTriggerUpgrade = true;
                if (_definitionVersion < 5 && SnapshotSchema.Fields(type).Where(Batch17DefinitionField)
                    .Any(field => field.GetValue(value) != null)) _definitionNeedsTargetingUpgrade = true;
                if (_definitionVersion < 4)
                    foreach (FieldInfo field in SnapshotSchema.Fields(type).Where(Batch15DefinitionField))
                    {
                        object extension = field.GetValue(value);
                        if (extension != null && !Equals(extension, field.FieldType.IsValueType ? Activator.CreateInstance(field.FieldType) : null))
                            _definitionNeedsUpgrade = true;
                    }
                if (value is EntityData entityData) entityData.MaterializeOverrides();
                if (value is HistoryFacts history) history.NormalizeSnapshotTail();
                foreach (FieldInfo field in shape.Fields(_definitionVersion)) Write(field.GetValue(value), depth + 1);
            }
        }

        private static bool Batch15DefinitionField(FieldInfo field) =>
            field.DeclaringType == typeof(Enchants.Power) &&
                (field.Name == "<HandEntryTask>k__BackingField" || field.Name == "<RetainInHeldForm>k__BackingField") ||
            field.DeclaringType == typeof(OfflinePoolFilter) &&
                (field.Name == "<ExactAttack>k__BackingField" || field.Name == "<AttackParity>k__BackingField" ||
                 field.Name == "<CostParity>k__BackingField" || field.Name == "_cardIds" || field.Name == "_anyOf") ||
            field.DeclaringType == typeof(Tasks.SimpleTasks.MoveToGraveYard) && field.Name == "_destroy";

        private static bool Batch17DefinitionField(FieldInfo field) =>
            field.DeclaringType == typeof(Card) && field.Name == "<SourceTargetingPredicate>k__BackingField" ||
            field.DeclaringType == typeof(DormantDefinition) && field.Name == "<AwakenCondition>k__BackingField";

        private static bool TriggerDefinitionField(FieldInfo field) =>
            field.DeclaringType == typeof(Triggers.Trigger) && field.Name == nameof(Triggers.Trigger.OwnerCondition);

        private static bool DiscoverDefinitionField(FieldInfo field) =>
            field.DeclaringType == typeof(OfflinePoolFilter) && field.Name == "<DiscoverFallback>k__BackingField";

        private static bool Saved(FieldInfo field, byte definitionVersion) =>
            !(definitionVersion < 7 && DiscoverDefinitionField(field)) &&
            !(definitionVersion < 6 && TriggerDefinitionField(field)) &&
            !(definitionVersion < 5 && Batch17DefinitionField(field)) &&
            !(definitionVersion < 4 && Batch15DefinitionField(field)) &&
            !(definitionVersion < 3 && field.DeclaringType == typeof(Card) && field.Name == "_boardHistoryDisplays") &&
            !(definitionVersion < 2 && field.DeclaringType == typeof(Card) && field.Name == "<HealthCostCondition>k__BackingField") &&
            (definitionVersion > 0 || !(field.DeclaringType == typeof(Card) &&
                (field.FieldType == typeof(DormantDefinition) || field.FieldType == typeof(Actions.ShatterDefinition)
                    || field.FieldType == typeof(Actions.HandProgressDefinition)
                    || field.Name == "<CopyHandTrigger>k__BackingField" || field.Name == "<ExpiresOnHandExit>k__BackingField")
                || field.DeclaringType == typeof(SabberStoneCore.Enchants.LocationActivation) && field.Name == "TargetCondition"));

        // Runtime-only state a fresh load leaves unset.
        private static readonly Lazy<FieldInfo[]> RuntimeOnlyGameFields = new Lazy<FieldInfo[]>(() => {
            var fields = new List<FieldInfo>();
            for (Type owner = typeof(Game); owner != null; owner = owner.BaseType)
                fields.AddRange(owner.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly)
                    .Where(f => f.IsDefined(typeof(NonSerializedAttribute))));
            return fields.ToArray();
        });

        private int Count()
        {
            int count = _reader.ReadInt32();
            if (count < 0 || count > MaxItems || count > _reader.BaseStream.Length - _reader.BaseStream.Position)
                throw new SerializationException("Invalid snapshot count.");
            return count;
        }

        private object Read(int depth)
        {
            if (depth > 256 || _read.Count > MaxItems) throw new SerializationException("Snapshot graph limit.");
            Kind kind = (Kind)_reader.ReadByte();
            if (kind == Kind.Null) return null;
            if (kind == Kind.CardDefinition)
            {
                string id = _reader.ReadString();
                return id == "$game" ? Card.CardGame : id == "$player" ? Card.CardPlayer :
                    Cards.FromId(id) ?? throw new SerializationException("Unknown snapshot card definition: " + id);
            }
            if (kind == Kind.Reference)
            {
                int id = _reader.ReadInt32();
                if (id < 0 || id >= _read.Count) throw new SerializationException("Invalid snapshot reference.");
                return _read[id];
            }
            if (kind == Kind.Bytes)
            {
                int length = _reader.ReadInt32();
                if (length < 0 || length > MaxBytes || length > _reader.BaseStream.Length - _reader.BaseStream.Position)
                    throw new SerializationException("Invalid snapshot byte blob length.");
                byte[] bytes = _reader.ReadBytes(length);
                _read.Add(bytes);
                return bytes;
            }
            if (kind == Kind.Callback)
            {
                int count = Count();
                if (count == 0) throw new SerializationException("Empty snapshot subscription.");
                Delegate result = null;
                for (int i = 0; i < count; i++)
                {
                    string key = _reader.ReadString();
                    result = Delegate.Combine(result, _continuations.Resolve(key, Read(depth + 1)));
                }
                return result;
            }
            if (kind != Kind.Scalar && kind != Kind.Object && kind != Kind.Collection && kind != Kind.TaskRecipe)
                throw new SerializationException("Invalid snapshot record kind.");
            Type type = kind == Kind.TaskRecipe ? _continuations.TaskType(_reader.ReadString()) : ReadType();
            var shape = Shape.Of(type);
            if (kind == Kind.Scalar)
            {
                if (!shape.Scalar) throw new SerializationException("Invalid snapshot scalar.");
                if (type == typeof(string)) return _reader.ReadString();
                if (type == typeof(bool)) return _reader.ReadBoolean();
                if (type == typeof(float)) return _reader.ReadSingle();
                if (type == typeof(double)) return _reader.ReadDouble();
                if (type == typeof(ulong)) return _reader.ReadUInt64();
                if (type == typeof(DateTime)) return DateTime.FromBinary(_reader.ReadInt64());
                if (type == typeof(TimeSpan)) return TimeSpan.FromTicks(_reader.ReadInt64());
                long value = _reader.ReadInt64();
                if (type == typeof(int)) return checked((int)value);
                return type.IsEnum ? Enum.ToObject(type, value) : Convert.ChangeType(value, type, System.Globalization.CultureInfo.InvariantCulture);
            }
            if ((kind == Kind.Collection) != shape.Collection || shape.Scalar || type.IsAbstract || type.IsInterface)
                throw new SerializationException("Invalid snapshot object recipe.");
            if (kind == Kind.Collection)
            {
                int count = Count();
                var filler = shape.Filler;
                object collection = filler.Create(count);
                object result = filler.Finish(collection);
                // Decode into scratch storage; every alias/callback sees the carried service instead.
                object bound = _runtimeServices != null && _runtimeServices.TryGetValue(type, out var live) ? live : result;
                _read.Add(bound);
                for (int i = 0; i < count; i++) filler.Add(collection, i, Read(depth + 1));
                return bound;
            }
#pragma warning disable SYSLIB0050 // Closed, fingerprinted field schema; no runtime type resolution or serialization callbacks.
            object instance;
            if (depth == 0 && _restoreRoot != null)
            {
                if (type != typeof(Game)) throw new SerializationException("Snapshot root must be a game.");
                instance = _restoreRoot;
                // Fresh Load allocates an uninitialized root; discard the same runtime-only state here.
                foreach (var field in RuntimeOnlyGameFields.Value)
                    field.SetValue(instance, field.FieldType.IsValueType ? Activator.CreateInstance(field.FieldType) : null);
            }
            else instance = FormatterServices.GetUninitializedObject(type);
#pragma warning restore SYSLIB0050
            object binding = _runtimeServices != null && _runtimeServices.TryGetValue(type, out var runtime) ? runtime : instance;
            _read.Add(binding);
            foreach (FieldInfo field in shape.Fields(_definitionVersion))
            {
                object value = Read(depth + 1);
                if (_runtimeLogging.HasValue)
                {
                    if (field.Name == "_logging" && (instance is Entity || instance is Enchantment)) value = _runtimeLogging.Value;
                    // A baseline may have no log queue even when its receiving game enables logging.
                    if (instance is Game && field.FieldType == typeof(Queue<LogEntry>)) value = _runtimeServices[typeof(Queue<LogEntry>)];
                }
                field.SetValue(instance, value);
            }
            if (instance is GameConfig config && _runtimeLogging.HasValue) config.Logging = _runtimeLogging.Value;
            return binding;
        }
    }
}
