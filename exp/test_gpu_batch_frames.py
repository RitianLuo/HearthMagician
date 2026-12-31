"""Opcode-6 batch frames (AutoStoneGpuClient's per-process multiplexer) and several inference server processes."""

import json
import os
from pathlib import Path
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
from threading import Thread
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

EXP = Path(__file__).resolve().parent
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

import autostone_gpu_server as server  # noqa: E402
from test_autostone_fast_server import config, payload, state  # noqa: E402


def batch_frame(parts, *, flags=0, count=None):
    head = server.REQUEST_HEADER.pack(server.BATCH_OPCODE, flags, len(parts) if count is None else count)
    return head + b"".join(server.PART_LENGTH.pack(len(part)) + part for part in parts)


def split_batch(response):
    opcode, flags, count = server.REQUEST_HEADER.unpack_from(response)
    assert (opcode, flags) == (server.BATCH_OPCODE, 0)
    offset, parts = server.REQUEST_HEADER.size, []
    for _ in range(count):
        size, = server.PART_LENGTH.unpack_from(response, offset)
        offset += server.PART_LENGTH.size
        parts.append(bytes(response[offset:offset + size]))
        offset += size
    assert offset == len(response)
    return parts


def rpc(port, request):
    with socket.create_connection(("127.0.0.1", int(port)), timeout=30) as client, client.makefile("rb") as stream:
        client.sendall(server.frame(request))
        return server.read_frame(stream)


class BatchFrameTests(unittest.TestCase):
    def worker(self, **kwargs):
        worker = server.InferenceWorker("cpu", False, False, **kwargs)
        self.addCleanup(worker.close)
        # The standard path groups by model config, which must hash like AutoConfig (a frozen dataclass).
        hashable = type("HashableConfig", (SimpleNamespace,), {"__hash__": object.__hash__})
        worker.slots[0] = (object(), {"TAG_406": 1}, hashable(**vars(config())), 1)
        self.calls = []

        def predict(model, vocab_size, cfg, opcode, rows, **_):
            self.calls.append((opcode, len(rows)))
            values = [float(row["dense"][0]) + 0.5 for row in rows]
            if opcode == 2:
                return values
            return [(value, np.full(len(row["act_info"]), value, dtype="<f4")) for value, row in zip(values, rows)]

        worker.predict = predict
        return worker

    def handler(self, worker):
        rpc_server = server.AutoServer(("127.0.0.1", 0), worker)
        self.addCleanup(rpc_server.server_close)
        handler = object.__new__(server.Handler)
        handler.server = rpc_server
        return handler

    def test_parts_answer_as_single_requests_and_share_a_batch(self):
        handler = self.handler(self.worker())
        good = [payload(2, 2, state(1) + state(2)), payload(1, 0, state(3, actions=True)), payload(2, 1, state(4)),
                payload(3, 2, state(5, actions=True) + state(6, actions=True))]
        bad = [payload(9, 1, state(7)), payload(2, 1, state(8), slot=7), b"\x00" + json.dumps({"op": "stats"}).encode(),
               payload(2, 1, state(9) + b"\x00")]
        parts = [good[0], bad[0], good[1], bad[1], good[2], bad[2], good[3], bad[3]]
        answers = split_batch(handler.infer_batch(batch_frame(parts), perf_counter()))
        batched = sorted(self.calls)
        self.calls.clear()
        self.assertEqual([answers[i] for i in (0, 2, 4, 6)], [handler.infer(part) for part in good])
        for i in (1, 3, 5, 7):
            self.assertEqual(answers[i][:1], b"\x01", answers[i])
        self.assertIn(b"Trailing bytes", answers[7])
        # The two opcode-2 parts (2 + 1 rows) went into the queue as one job, so they share a forward pass.
        self.assertEqual(batched, [(1, 1), (2, 3), (3, 2)])
        self.assertEqual(sorted(self.calls), [(1, 1), (2, 1), (2, 2), (3, 2)])

    def test_malformed_frames_fail_as_a_whole(self):
        handler = self.handler(self.worker())
        part = payload(2, 1, state(1))
        for frame in (batch_frame([part]) + b"\x00", batch_frame([part], count=2), batch_frame([], count=0),
                      batch_frame([part], flags=1), batch_frame([b"\x02\x00"])):
            with self.assertRaises((ValueError, struct.error)):
                handler.infer_batch(frame, perf_counter())

    def test_sockets_profile_and_helpers_with_two_servers(self):
        workers = [self.worker(profile=True), self.worker()]
        servers = []
        for worker in workers:
            rpc_server = server.AutoServer(("127.0.0.1", 0), worker)
            Thread(target=rpc_server.serve_forever, daemon=True).start()
            self.addCleanup(rpc_server.server_close)
            self.addCleanup(rpc_server.shutdown)
            servers.append(rpc_server)
        ports = server.ServerPorts([s.server_address[1] for s in servers])
        self.assertEqual((int(ports), f"{ports}", server.server_ports(ports)), (ports.all[0], str(ports.all[0]), ports.all))
        self.assertEqual(server.server_ports(5001), (5001,))
        self.assertEqual(server.gpu_spec(5001, 0), "gpu:127.0.0.1:5001/0")
        self.assertEqual(server.gpu_spec(ports, 3), f"gpu:127.0.0.1:{ports.all[0]}+{ports.all[1]}/3")
        self.assertTrue(all(v["batch_frames"] is True for v in server.control_all(ports, "vocab")))
        with self.assertRaises(RuntimeError):
            server.control_all(ports, "no-such-op")

        parts = [payload(2, 1, state(1)), payload(1, 0, state(2, actions=True)), payload(2, 2, state(3) + state(4))]
        answers = split_batch(rpc(ports, batch_frame(parts)))
        self.assertEqual(answers, [rpc(ports, part) for part in parts])
        self.assertEqual(rpc(ports, batch_frame([part[:-1] for part in parts]))[:1], b"\x06")  # parts fail alone
        self.assertEqual(rpc(ports, batch_frame(parts)[:-1])[:1], b"\x01")  # a broken frame fails whole
        profile = workers[0].profile.snapshot()
        self.assertEqual((profile["frames"], profile["requests"]), (5, 9))
        stats = server.control_all(ports, "stats")
        self.assertEqual(stats[1], {})
        self.assertEqual({op: v["calls"] for op, v in stats[0].items()}, {"1": 3, "2": 6})


class MultiServerRolloutTests(unittest.TestCase):
    """C# end to end on CPU: two server processes, the multiplexer on and off, a single game thread (one row per
    forward, so the results must match exactly) and four game threads (both servers used, frames merged)."""

    def test_rollouts_through_two_servers_and_the_multiplexer(self):
        from train_autostone import AutoConfig, AutoStoneNet, gpu_server, save_checkpoint

        worker = EXP / "bin/Release/net10.0/Experiment.dll"
        local_dotnet = Path.home() / ".dotnet" / ("dotnet.exe" if os.name == "nt" else "dotnet")
        dotnet = str(local_dotnet) if local_dotnet.is_file() else shutil.which("dotnet")
        if not worker.is_file() or not dotnet:
            self.skipTest("Build Experiment.csproj with the .NET 10 SDK first")
        torch.manual_seed(561)
        config = AutoConfig(sem_dim=8, emb_dim=8, d_model=16, n_heads=2, ffn_dim=32, history_layers=1,
                            state_layers=1, policy_hidden=16, value_hidden=24, n_plan_tokens=1,
                            dropout=0.0, value_dropout=0.0, use_omniscient_critic=False)
        model = AutoStoneNet(4, config).eval()
        vocab = {"GAME_005": 1, "UNKNOWN_SECRET": 2, "CS2_102": 3}
        options = ("first=6942100", "rollout_k=1", "lethal_k=0", "lethal_ms=0", "temp=1", "mull_draws=2",
                   "include_privileged=0")

        def rollout(spec, out, workers, seeds, mux):
            env = dict(os.environ, AUTOSTONE_GPU_MUX=mux)
            result = subprocess.run([dotnet, str(worker), "autostone-rollout", *options, f"seeds={seeds}",
                                     f"workers={workers}", f"model={spec}", f"out={out}"], cwd=EXP.parent, env=env,
                                    text=True, capture_output=True, encoding="utf-8", errors="replace", timeout=300)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout.splitlines()[-1])["games"], 2 * seeds)
            games = [json.loads(line) for line in out.read_text(encoding="utf-8-sig").splitlines()]
            return sorted(games, key=lambda game: (game["Seed"], game.get("Seat", 0)))

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "-1"}):
            tmp = Path(directory)
            ckpt = tmp / "tiny.pt"
            save_checkpoint(ckpt, model, vocab)
            one = SimpleNamespace(port=0, device="cpu", bf16=False, compile=False, server_flags=["--profile"])
            two = SimpleNamespace(**vars(one), inference_servers=2)
            with gpu_server(one, ckpt) as port:
                plain = rollout(server.gpu_spec(port, 0), tmp / "plain.jsonl", 1, 2, "0")
                self.assertEqual(server.control_rpc(port, "profile")["frames"],
                                 server.control_rpc(port, "profile")["requests"])
            with gpu_server(two, ckpt) as ports:
                self.assertEqual(len(ports.all), 2)
                muxed = rollout(server.gpu_spec(ports, 0), tmp / "muxed.jsonl", 1, 2, "2")
                self.assertEqual(muxed, plain)
                server.control_all(ports, "profile", reset=True)
                rollout(server.gpu_spec(ports, 0), tmp / "threads.jsonl", 4, 4, "2")
                profiles = server.control_all(ports, "profile")
                self.assertTrue(all(p.get("requests", 0) > 0 for p in profiles), profiles)
                self.assertTrue(all(0 < p["frames"] <= p["requests"] for p in profiles), profiles)


if __name__ == "__main__":
    unittest.main()
