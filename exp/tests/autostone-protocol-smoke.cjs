// node exp/tests/autostone-protocol-smoke.cjs <dotnet> [DLL] [--opponents]
const assert = require('node:assert/strict');
const { spawn } = require('node:child_process');
const { once } = require('node:events');
const fs = require('node:fs');
const net = require('node:net');
const os = require('node:os');
const path = require('node:path');

const cwd = path.resolve(__dirname, '..');
const dotnet = process.argv[2] || 'dotnet';
const extra = process.argv.slice(3);
const snapshot = extra.find(arg => !arg.startsWith('--'));
const dll = snapshot ? path.resolve(snapshot) : path.join(cwd, 'bin/Release/net10.0/Experiment.dll');
const slot = 7;
const seen = { vocab: 0, mulligan: 0, step: 0, steps: 0, maxStepBatch: 0, batch: 0, multipleEndpoints: 0, singleEndpoints: 0, retries: 0 };
const sockets = new Set();
let failure;

function decode(body) {
    let offset = 0;
    const byte = () => body.readUInt8(offset++);
    const i16 = () => { const x = body.readInt16LE(offset); offset += 2; return x; };
    const i32 = () => { const x = body.readInt32LE(offset); offset += 4; return x; };
    const float = () => {
        const x = body.readFloatLE(offset);
        offset += 4;
        assert(Number.isFinite(x));
        return x;
    };
    const count = (limit) => {
        const n = i32();
        assert(n >= 0 && n <= limit);
        return n;
    };
    const ids = (n) => {
        for (let i = 0; i < n; i++) assert(i32() >= 0);
    };
    const floats = (n) => {
        for (let i = 0; i < n; i++) float();
    };

    function state() {
        assert.equal(float(), 1);
        const turn = float();
        const dense = [1, turn, ...Array.from({ length: 126 }, float)];
        for (let j = 0; j < 2; j++) {
            const n = count(256);
            ids(n);
            floats(n);
        }
        const tokens = count(128);
        assert(tokens >= 2);
        ids(tokens);
        assert.equal(byte(), 1);
        assert.equal(byte(), 2);
        for (let i = 2; i < tokens; i++) assert(byte() >= 3 && body[offset - 1] <= 8);
        assert.equal(byte(), 0);
        assert.equal(byte(), 0);
        for (let i = 2; i < tokens; i++) assert(byte() <= 23);
        floats(tokens * 44);
        ids(tokens * 6);
        for (let i = 0; i < tokens * 6; i++) assert(byte() < 8);
        const events = count(256);
        const sources = Array.from({ length: events }, i32);
        const targets = Array.from({ length: events }, i32);
        const history = [];
        let seenAction = false;
        for (let i = 0; i < events; i++) {
            const type = byte(), own = byte();
            const target = byte(), step = byte(), eventTurn = byte();
            assert(type > 0 && type <= 15 && own <= 1 && target <= 6 && step <= 15 && eventTurn <= 63);
            if (type === 12) assert(!seenAction && eventTurn === 0);
            else seenAction = true;
            history.push({ type, own, target, step, eventTurn, source: sources[i], card: targets[i] });
        }
        for (const ev of history) ev.delta = Array.from({ length: 6 }, float);
        return { tokens, events, turn, dense, history };
    }

    const op = byte();
    if (op === 0) {
        assert.deepEqual(JSON.parse(body.subarray(offset)), { op: 'vocab', slot });
        seen.vocab++;
        return Buffer.concat([Buffer.of(0), Buffer.from(JSON.stringify({
            vocab: { '<UNK>': 0, GAME_005: 1 },
            arch_version: 3, dense_dim: 128, tok_attr_dim: 44, max_comp: 6,
        }))]);
    }
    assert.equal(byte(), slot);
    const header = i16();
    function stepRow() {
        const { tokens } = state();
        const n = count(4096);
        const result = Buffer.alloc(8 + n * 4);
        result.writeInt32LE(n, 4);
        for (let i = 0; i < n; i++) {
            const type = i16(), source = i16(), target = i16(), position = i16(), chooseOne = i16();
            assert(type >= 0 && type <= 10 && source >= -1 && source <= tokens && target >= -1 && target <= tokens);
            assert(position >= -1 && position <= 7 && chooseOne >= -1 && chooseOne <= 3);
            const logit = type === 5 ? 0 : type === 0 ? 1 : 0.5;
            result.writeFloatLE(logit, 8 + i * 4);
        }
        ids(n * 2);
        for (let i = 0; i < n * 4; i++) assert([0, 1].includes(float()));
        return result;
    }
    if (op === 1) {
        assert.equal(header, 0);
        const result = stepRow();
        assert.equal(offset, body.length);
        if (seen.retries === 0) {
            seen.retries++;
            return null;
        }
        seen.step++;
        return Buffer.concat([Buffer.of(0), result]);
    }
    if (op === 3) {
        assert(header > 0);
        const prefix = Buffer.alloc(5);
        prefix.writeInt32LE(header, 1);
        const rows = Array.from({ length: header }, stepRow);
        assert.equal(offset, body.length);
        seen.steps++;
        seen.maxStepBatch = Math.max(seen.maxStepBatch, header);
        return Buffer.concat([prefix, ...rows]);
    }
    assert.equal(op, 2);
    assert(header > 0);
    const first = state();
    for (let i = 1; i < header; i++) state();
    assert.equal(offset, body.length);
    if (first.turn === 0) {
        assert.equal(first.events, 0);
        assert(header >= 32);
        seen.mulligan++;
    } else {
        assert(first.events > 0);
        seen.batch++;
        if (header > 1) seen.multipleEndpoints++;
        if (header === 1) seen.singleEndpoints++;
    }
    const result = Buffer.alloc(5 + header * 4);
    result.writeInt32LE(header, 1);
    return result;
}

const server = net.createServer((socket) => {
    sockets.add(socket);
    socket.on('close', () => sockets.delete(socket));
    socket.on('error', () => {});
    let pending = Buffer.alloc(0);
    socket.on('data', (chunk) => {
        try {
            pending = Buffer.concat([pending, chunk]);
            while (pending.length >= 4) {
                const size = pending.readUInt32BE();
                assert(size > 0 && size <= 64 * 1024 * 1024);
                if (pending.length < 4 + size) break;
                const reply = decode(pending.subarray(4, 4 + size));
                pending = pending.subarray(4 + size);
                if (reply === null) return socket.destroy();
                const prefix = Buffer.alloc(4);
                prefix.writeUInt32BE(reply.length);
                socket.write(prefix);
                socket.write(reply);
            }
        } catch (error) {
            failure = error;
            socket.destroy();
        }
    });
});

async function run() {
    const dir = fs.mkdtempSync(path.join(os.tmpdir(), 'autostone-'));
    const out = path.join(dir, 'rollout.jsonl');
    const duelOut = path.join(dir, 'duel.jsonl');
    const v6Out = path.join(dir, 'v6.jsonl');
    try {
        server.listen(0, '127.0.0.1');
        await once(server, 'listening');
        const model = `model=gpu:127.0.0.1:${server.address().port}/${slot}`;
        const unistone = path.join(cwd, 'runs/v63-unistone-g4/unistone-s0.json');
        const pbrs = fs.existsSync(unistone) ? [`pbrs_unistone=${unistone}`] : [];
        async function play(cmd, args) {
            const child = spawn(dotnet, [dll, cmd, model, 'first=6800000', 'seeds=1', 'workers=2', 'mull_mode=value', 'mull_record=0', ...args],
                { cwd, stdio: 'inherit' });
            const [code] = await once(child, 'exit');
            if (failure) throw failure;
            assert.equal(code, 0);
        }
        await play('autostone-rollout', ['group_k=2', 'rollout_k=2', 'reply_w=1', 'search_mode=legacy',
            'include_privileged=0', ...pbrs, `out=${out}`]);
        assert.equal(seen.vocab, 1);
        assert(seen.step > 0 && seen.mulligan > 0 && seen.batch > 0 &&
            seen.multipleEndpoints > 0 && seen.singleEndpoints > 0, JSON.stringify(seen));
        const games = fs.readFileSync(out, 'utf8').trim().split(/\r?\n/).map(JSON.parse);
        assert.equal(games.length, 4);
        for (const seat of [1, 2]) {
            const [a, b] = games.filter(g => g.Seat === seat).sort((l, r) => l.GroupId - r.GroupId);
            assert.deepEqual([a.GroupId, b.GroupId], [0, 1]);
            assert.deepEqual([a.Seed, a.Primary, a.Opponent, a.Turn0Samples], [b.Seed, b.Primary, b.Opponent, b.Turn0Samples]);
            for (const game of [a, b]) {
                const endings = game.Steps.filter(s => s.Actions[s.ChosenIdx].ActionType === 5);
                assert(endings.length > 0);
                if (pbrs.length) assert(endings.some(s => Number.isFinite(s.PbrsEotValue)));
                for (const step of game.Steps) {
                    assert(step.Turn > 0 && !('OppHandIds' in step) && !('OppDeckCounts' in step));
                    const event = game[`EventsSeat${step.Seat}`][step.EventCursor];
                    assert(event.IsOwn && event.Turn === step.Turn);
                    assert.equal(event.EventType, step.Actions[step.ChosenIdx].ActionType + 1);
                }
            }
        }
        await play('autostone-rollout', ['rollout_k=8', 'search_mode=gumbel', 'gumbel_m=4', 'lethal_k=0', `out=${out}`]);
        const searched = fs.readFileSync(out, 'utf8').trim().split(/\r?\n/).map(JSON.parse).flatMap(g => g.Steps)
            .filter(s => s.SearchQ);
        assert(seen.steps > 0 && seen.maxStepBatch > 1 && searched.length > 0, JSON.stringify(seen));
        for (const step of searched) {
            assert.equal(step.SearchQ.length, step.Actions.length);
            assert.equal(step.SearchVisits.length, step.Actions.length);
            assert(step.SearchQ.every(Number.isFinite) && Number.isFinite(step.RootValueLogit));
            assert.equal(step.OldLogProb, 0);
        }
        console.log(JSON.stringify({ ...seen, games: games.length }));
        if (extra.includes('--opponents')) {
            await play('autostone-rollout', ['opp_model=v6fast', `opp_unistone=${unistone}`, `out=${v6Out}`]);
            await play('autostone-duel', [`out=${duelOut}`]);
            for (const file of [v6Out, duelOut]) {
                const games = fs.readFileSync(file, 'utf8').trim().split(/\r?\n/).map(JSON.parse);
                assert.deepEqual(games.map(g => g.Seat).sort(), [1, 2]);
                assert(games.every(g => g.Winner >= 0));
            }
            assert.equal(seen.vocab, 4);
        }
    } finally {
        for (const socket of sockets) socket.destroy();
        server.close();
        for (const file of [out, duelOut, v6Out])
            if (fs.existsSync(file)) fs.unlinkSync(file);
        if (fs.readdirSync(dir).length === 0) fs.rmdirSync(dir);
    }
}

run().catch(error => { console.error(error); process.exitCode = 1; });
