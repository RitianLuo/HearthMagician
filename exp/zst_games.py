"""Compressed rollout shards: one zstd frame per game line, so any game can still be read on its own.

`rollout-X.jsonl` becomes `rollout-X.zst` (and `rollout-X.outcomes.jsonl` becomes `rollout-X.outcomes.zst`). The
frames are independent, so the file is also a valid zstd stream: `zstd -d rollout-X.zst -o rollout-X.jsonl` gives
the original JSONL back. Each compressed file has an index (`<name>.index.json`) written at compression time with
the frame offsets; training seeks to a frame and decompresses only that game, keeping global random shuffling.
"""
import json
from pathlib import Path

import zstandard

LEVEL = 6
INDEX_VERSION = 1
_CHUNK = 1 << 18


def is_compressed(path):
    return Path(path).suffix == ".zst"


def read_frame(stream, offset):
    """Decompress the single frame starting at offset."""
    stream.seek(offset)
    decoder = zstandard.ZstdDecompressor().decompressobj()
    parts = []
    while not decoder.eof:
        chunk = stream.read(_CHUNK)
        if not chunk:
            raise ValueError(f"Truncated zstd frame at offset {offset} in {stream.name}")
        parts.append(decoder.decompress(chunk))
    return b"".join(parts)


def frames(path):
    """(offset, decompressed bytes) for every frame of a compressed file, in order."""
    with open(path, "rb") as stream:
        size = stream.seek(0, 2)
        offset = 0
        while offset < size:
            stream.seek(offset)
            decoder = zstandard.ZstdDecompressor().decompressobj()
            parts, used = [], 0
            while not decoder.eof:
                chunk = stream.read(_CHUNK)
                if not chunk:
                    raise ValueError(f"Truncated zstd frame at offset {offset} in {path}")
                parts.append(decoder.decompress(chunk))
                used += len(chunk)
            yield offset, b"".join(parts)
            offset += used - len(decoder.unused_data)


def _index_key(path):
    stat = Path(path).stat()
    return dict(version=INDEX_VERSION, size=stat.st_size, mtime_ns=stat.st_mtime_ns)


def index_path(path):
    path = Path(path)
    return path.with_name(path.name + ".index.json")


def read_index(path, build):
    """Rows cached next to a compressed file; build(path) rebuilds them when missing or stale."""
    cache, key = index_path(path), _index_key(path)
    try:
        stored = json.loads(cache.read_text(encoding="utf-8"))
        if all(stored.get(k) == v for k, v in key.items()):
            return [tuple(row) for row in stored["rows"]]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    rows = build(path)
    write_index(path, rows)
    return rows


def write_index(path, rows):
    cache = index_path(path)
    temporary = cache.with_name(cache.name + ".tmp")
    temporary.write_text(json.dumps(dict(_index_key(path), rows=rows)), encoding="utf-8")
    temporary.replace(cache)


def game_row(offset, game):
    """The rollout index row of train_autostone.scan_rollout_shard."""
    return (offset, game.get("Seed"), game.get("Seat"), game.get("GroupId", 0), game.get("Primary"),
            game.get("Opponent"), game.get("Winner"), bool(game.get("EotSamples")))


def outcome_row(offset, record):
    return (offset, record["Seed"], record["Seat"], record.get("GroupId", 0), record["Primary"], record["Opponent"])


def build_game_rows(path):
    rows = []
    for offset, data in frames(path):
        game = json.loads(data.decode("utf-8-sig"))
        if isinstance(game, dict):
            rows.append(game_row(offset, game))
    return rows


def build_outcome_rows(path):
    return [outcome_row(offset, json.loads(data.decode("utf-8-sig"))) for offset, data in frames(path)]


def _compress_lines(source, target, row, level):
    """Write every non-empty line of source as one frame; returns the index rows."""
    encoder = zstandard.ZstdCompressor(level=level, write_content_size=True)
    rows = []
    temporary = target.with_name(target.name + ".tmp")
    with open(source, "rb") as reader, open(temporary, "wb") as writer:
        for number, raw in enumerate(reader):
            text = raw.decode("utf-8-sig" if number == 0 else "utf-8")
            if not text.strip():
                continue
            offset = writer.tell()
            writer.write(encoder.compress(text.rstrip("\r\n").encode("utf-8") + b"\n"))
            parsed = json.loads(text)
            if isinstance(parsed, dict):
                rows.append(row(offset, parsed))
    return temporary, rows


def zst_copy_ready(path):
    """Whether gz_to_zst already made the zst copy (and index) of rollout-X.jsonl.gz."""
    target = Path(path).with_suffix("").with_suffix(".zst")
    return target.is_file() and index_path(target).is_file()


def gz_to_zst(path, level=LEVEL):
    """rollout-X.jsonl.gz (and rollout-X.outcomes.jsonl.gz, if present) -> rollout-X.zst with its index, kept next
    to the .gz, which stays. gzip cannot seek to one game, so value-ft reads the zst copy. Reuses an existing copy.

    The work happens in a private subfolder: an interrupted run (or a second one converting the same shard) never
    leaves a partial rollout-X.jsonl where the next run would read it as a shard of its own."""
    import gzip
    import shutil
    import tempfile
    path = Path(path)
    jsonl = path.with_suffix("")  # rollout-X.jsonl
    target = jsonl.with_suffix(".zst")
    if zst_copy_ready(path):
        return target
    with tempfile.TemporaryDirectory(prefix=".gz-to-zst-", dir=path.parent) as folder:
        for source in (path, jsonl.with_suffix(".outcomes.jsonl.gz")):
            if source.is_file():
                with gzip.open(source, "rb") as reader, (Path(folder) / source.with_suffix("").name).open("wb") as writer:
                    shutil.copyfileobj(reader, writer, _CHUNK)
        compress_shard(Path(folder) / jsonl.name, level=level, delete=True)
        # The labels first and the games' index last: zst_copy_ready is true only once everything is in place.
        made = sorted(Path(folder).iterdir(), key=lambda file: (".outcomes." not in file.name, file.suffix == ".json"))
        for file in made:
            file.replace(path.parent / file.name)
    return target


def compress_shard(path, level=LEVEL, delete=True):
    """Compress rollout-X.jsonl and its rule labels; verify every frame; then (by default) remove the originals.

    Returns dict(games, outcomes, raw_bytes, zst_bytes)."""
    path = Path(path)
    target = path.with_suffix(".zst")
    labels = path.with_suffix(".outcomes.jsonl")
    done = []
    for source, out, row in ((path, target, game_row), (labels, labels.with_suffix(".zst"), outcome_row)):
        if not source.is_file():
            continue
        temporary, rows = _compress_lines(source, out, row, level)
        check = [offset for offset, _ in frames(temporary)]
        if check != [r[0] for r in rows]:
            temporary.unlink()
            raise ValueError(f"{out}: {len(check)} frames read back, {len(rows)} written")
        temporary.replace(out)
        write_index(out, rows)
        done.append((source, out, len(rows)))
    if not done or done[0][0] != path:
        raise FileNotFoundError(path)
    games = done[0][2]
    outcomes = done[1][2] if len(done) > 1 else 0
    if len(done) > 1 and outcomes != games:
        raise ValueError(f"{path}: {games} games but {outcomes} rule labels")
    report = dict(games=games, outcomes=outcomes, raw_bytes=sum(s.stat().st_size for s, _, _ in done),
                  zst_bytes=sum(o.stat().st_size for _, o, _ in done))
    if delete:
        for source, _, _ in done:
            source.unlink()
            stale = source.with_name(source.name + ".index.json")
            if stale.is_file():
                stale.unlink()
    return report


class LazyOutcomes:
    """Rule labels of compressed shards, read on demand: {outcome key: (labels file, frame offset)}."""

    def __init__(self, memory=None):
        self.locations = {}
        self.memory = dict(memory or {})  # labels of uncompressed shards, already parsed

    def add(self, path):
        for offset, *key in read_index(path, build_outcome_rows):
            self.locations[tuple(key)] = (str(path), offset)

    def __contains__(self, key):
        return key in self.locations or key in self.memory

    def __len__(self):
        return len(self.locations) + len(self.memory)

    def __getitem__(self, key):
        if key in self.memory:
            return self.memory[key]
        path, offset = self.locations[key]
        with open(path, "rb") as stream:
            return json.loads(read_frame(stream, offset).decode("utf-8-sig"))

    def get(self, key, default=None):
        return self[key] if key in self else default

    def values_for(self, keys):
        """Records for keys, compressed ones read in file order."""
        keys = list(keys)
        for key in keys:
            if key in self.memory:
                yield self.memory[key]
        for key in sorted((k for k in keys if k not in self.memory), key=self.locations.__getitem__):
            yield self[key]
