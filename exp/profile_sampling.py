"""Sampling-speed profile.

Runs PPO's own rollout path (train_autostone.collect_online, self-play, the PPO command line's defaults) at several
concurrency settings against one inference server started with --profile, then reads three sources:
  * C# counters (AUTOSTONE_PROFILE, one JSON per rollout process): engine, facts/filter, encoding, serialisation,
    RPC round trip, response parse, mulligan;
  * the server's "profile" control request: per-request parse / queue wait / response / send, per-batch rows,
    collect window, validation, row preparation, packing, forward (GPU included) and fan-out;
  * GPU utilisation (nvidia-smi every 0.5 s) and the job cgroup's CPU time.
Then the forward pass alone on kept real rows for batch sizes 1..1024 ("profile_bench"), and the same rollouts on a
--fast-sampling server for comparison (its own fast_sampling_stats; C# counters as above).

  python exp/profile_sampling.py --ckpt weights/model.pt --out runs/sampling-profile \\
      --configs 8/8,64/8,256/16 --fast-configs 64/8

A config is WORKERS/PROCS (concurrent games / rollout processes). Every config plays the same seeds.
"""
import argparse
import json
import os
import random
import shlex
import subprocess
import sys
import time
from pathlib import Path
from threading import Event, Thread

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))

import train_autostone as T  # noqa: E402
from autostone_gpu_server import control_all, control_rpc  # noqa: E402


def merge_numbers(reports):
    """The servers' profile reports (--ppo-args "--inference-servers N") summed field by field, nested dicts
    included: totals add up, and per-batch or busy-share ratios of the sums are averages over the servers."""
    total = {}
    for report in reports:
        for key, value in report.items():
            if isinstance(value, dict):
                total[key] = merge_numbers([total[key], value]) if key in total else dict(value)
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                total[key] = total.get(key, 0) + value
            else:
                total.setdefault(key, value)
    return total


def merge_latency(reports):
    """Per-opcode handler latency over all servers: calls add up, the mean is weighted, p95 is the largest."""
    total = {}
    for report in reports:
        for opcode, value in report.items():
            entry = total.setdefault(opcode, dict(calls=0, mean_ms=0.0, p95_ms=0.0))
            calls = entry["calls"] + value["calls"]
            entry["mean_ms"] = (entry["mean_ms"] * entry["calls"] + value["mean_ms"] * value["calls"]) / max(1, calls)
            entry["calls"] = calls
            entry["p95_ms"] = max(entry["p95_ms"], value["p95_ms"])
    return total


def ppo_args(ckpt, out, first, extra):
    """The PPO command line (rollout options) parsed by train_autostone itself."""
    captured = {}
    saved = T.train_online, sys.argv
    T.train_online = lambda args: captured.setdefault("args", args)
    sys.argv = ["train_autostone.py", "ppo", "--init", str(ckpt), "--decks", "pool", "--out", str(out),
                "--iterations", "1", "--first", str(first), "--seed", "17", "--bf16",
                "--self-weight", "1", "--pool-weight", "0", *extra]
    try:
        T.main()
    finally:
        T.train_online, sys.argv = saved
    args = captured["args"]
    metadata = T.checkpoint_metadata(args.init)
    args.patch_build = T.engine_patch_build() or T.patch_build(metadata)
    args.model_tag = T.model_tag(args.init)
    model, _ = T.load_checkpoint(args.init, "cpu")
    args._hand_labels = bool(model.config.hand_prediction and args.hand_aux_weight > 0)
    del model
    return args


class Monitor:
    """GPU utilisation every 0.5 s and CPU time of this job's cgroup (all our processes)."""

    def __init__(self):
        self.stop = Event()
        self.gpu = []
        self.cpu_path = self._cgroup_cpu()

    @staticmethod
    def _cgroup_cpu():
        try:
            line = Path("/proc/self/cgroup").read_text().splitlines()[0]
            path = Path("/sys/fs/cgroup") / line.split("::", 1)[1].lstrip("/")
            for candidate in (path, *path.parents):
                if (candidate / "cpu.stat").is_file() and "job_" in str(candidate):
                    return candidate / "cpu.stat"
            return path / "cpu.stat" if (path / "cpu.stat").is_file() else None
        except (OSError, IndexError):
            return None

    def cpu_usec(self):
        if self.cpu_path is None:
            return None
        for line in self.cpu_path.read_text().splitlines():
            if line.startswith("usage_usec"):
                return int(line.split()[1])
        return None

    def __enter__(self):
        self.started = time.perf_counter()
        self.cpu0 = self.cpu_usec()
        self.thread = Thread(target=self._poll, daemon=True)
        self.thread.start()
        return self

    def _poll(self):
        while not self.stop.wait(0.5):
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                      "--format=csv,noheader,nounits", "-i", os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]],
                                     capture_output=True, text=True, timeout=5).stdout.split(",")
                self.gpu.append((float(out[0]), float(out[1])))
            except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
                pass

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()
        self.seconds = time.perf_counter() - self.started
        cpu1 = self.cpu_usec()
        cores = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count()))
        self.cpu_cores_used = None if self.cpu0 is None or cpu1 is None else (cpu1 - self.cpu0) / 1e6 / self.seconds
        self.cpu_util = None if self.cpu_cores_used is None else 100 * self.cpu_cores_used / cores
        self.gpu_util = sum(g for g, _ in self.gpu) / len(self.gpu) if self.gpu else None
        self.gpu_mem_mb = max((m for _, m in self.gpu), default=None)


def read_cs_profiles(prefix):
    files = sorted(prefix.parent.glob(prefix.name + ".*.json"))
    total = {}
    for path in files:
        report = json.loads(path.read_text())
        for key, value in report.items():
            if isinstance(value, (int, float)) and key != "pid":
                total[key] = total.get(key, 0) + value
            elif isinstance(value, list):
                total[key] = [a + b for a, b in zip(total.get(key, [0] * len(value)), value)]
    total["processes"] = len(files)
    return total


def run_config(args, port, label, workers, procs, seeds, out_root, *, fast=False):
    out = out_root / label
    out.mkdir(parents=True, exist_ok=True)
    args.out = out
    args.workers, args.rollout_procs, args.rollout_seeds = workers, procs, seeds
    prefix = out / "cs-profile"
    os.environ["AUTOSTONE_PROFILE"] = str(prefix)
    control_all(port, "fast_sampling_stats" if fast else "profile", reset=True)
    control_all(port, "stats", reset=True)
    # Time and monitor only the rollout processes (collect_online also parses the shard afterwards).
    measured = {}
    original = T.run_sharded_workers

    def timed(*a, **k):
        with Monitor() as monitor:
            result = original(*a, **k)
        measured["monitor"] = monitor
        measured["server"] = merge_numbers(control_all(port, "fast_sampling_stats" if fast else "profile"))
        measured["latency"] = merge_latency(control_all(port, "stats"))
        return result

    T.run_sharded_workers = timed
    try:
        games, _, collect_seconds = T.collect_online(args, 1, port, [], random.Random(17),
                                                     hand_labels=args._hand_labels)
    finally:
        T.run_sharded_workers = original
        os.environ.pop("AUTOSTONE_PROFILE", None)
    monitor, server, latency = measured["monitor"], measured["server"], measured["latency"]
    elapsed = monitor.seconds
    decisions = sum(len(game["Steps"]) for game in games)
    n_games = len(games)
    del games
    for path in out.glob("rollout-*.jsonl*"):
        path.unlink()  # keep only the measurements
    return dict(label=label, fast_sampling=fast, workers=workers, procs=procs, seeds=seeds, games=n_games,
                decisions=decisions, seconds=elapsed, collect_seconds=collect_seconds, games_per_sec=n_games / elapsed,
                decisions_per_sec=decisions / elapsed, gpu_util=monitor.gpu_util, gpu_mem_mb=monitor.gpu_mem_mb,
                cpu_util=monitor.cpu_util, cpu_cores_used=monitor.cpu_cores_used,
                cs=read_cs_profiles(prefix), server=server, server_latency=latency)


def breakdown(row):
    """Milliseconds per decision (C# side, summed over game threads) and per request (server side)."""
    cs, d = row["cs"], max(1, row["cs"].get("decisions", 0))
    rpc1 = cs["rpc_ms_by_opcode"][1]
    ser1 = cs["serialize_ms_by_opcode"][1]
    decision_other = cs["decision_ms"] - cs["facts_filter_ms"] - cs["encode_ms"] - ser1 - rpc1 - cs["parse_ms"]
    engine = cs["game_ms"] - cs["decision_ms"] - cs["mulligan_ms"]
    out = dict(
        engine_ms=engine / d,
        facts_filter_ms=cs["facts_filter_ms"] / d,
        encode_ms=cs["encode_ms"] / d,
        serialize_ms=ser1 / d,
        rpc_ms=rpc1 / d,
        parse_ms=cs["parse_ms"] / d,
        decision_other_ms=decision_other / d,
        mulligan_ms_per_decision=cs["mulligan_ms"] / d,
        game_thread_ms_per_decision=cs["game_ms"] / d,
        rpc_per_decision=cs["rpcs_by_opcode"][1] / d,
        bytes_per_request=cs["bytes_sent"] / max(1, cs["rpcs"]),
        bytes_per_response=cs["bytes_received"] / max(1, cs["rpcs"]),
        cs_cpu_cores=cs["process_cpu_ms"] / 1000 / row["seconds"],
        # Games actually in flight on average (thread pool ramp-up and the end-of-run tail lower it).
        effective_concurrency=cs["game_ms"] / 1000 / row["seconds"],
    )
    server = row["server"]
    if not row["fast_sampling"] and server.get("requests"):
        r, b = server["requests"], max(1, server["batches"])
        out.update(
            mean_batch_rows=server["rows"] / b,
            # Above 1 when C# multiplexes requests into opcode-6 frames (AUTOSTONE_GPU_MUX).
            srv_requests_per_frame=r / max(1, server.get("frames", r)),
            srv_parse_ms=server["parse_ms"] / r,
            srv_queue_wait_ms=server["queue_wait_ms"] / max(1, server["queue_wait_requests"]),
            srv_submit_ms=server["submit_ms"] / r,
            srv_respond_ms=server["respond_ms"] / r,
            srv_send_ms=server["send_ms"] / r,
            # What the C# side waits for beyond the server's handler: socket, kernel, Python thread scheduling.
            transport_ms=rpc1 / max(1, cs["rpcs_by_opcode"][1])
            - (server["parse_ms"] + server["submit_ms"] + server["respond_ms"] + server["send_ms"]) / r,
            batch_collect_ms=server["collect_ms"] / max(1, server["cycles"]),
            batch_validation_ms=server["validation_ms"] / b,
            batch_prepare_ms=server["prepare_ms"] / b,
            batch_pack_ms=server["pack_ms"] / b,
            batch_forward_ms=server["forward_ms"] / b,
            batch_fanout_ms=server["fanout_ms"] / b,
            inference_busy_pct=100 * (server["wall_ms"] - server["idle_ms"]) / server["wall_ms"],
            server_rows_per_sec=server["rows"] / row["seconds"],
        )
        busy = sum(server.get(f"predict_op{op}_ms", 0) + server.get(f"fanout_op{op}_ms", 0) for op in (1, 2))
        for op in (1, 2):
            if server.get(f"batches_op{op}"):
                n = server[f"batches_op{op}"]
                out[f"op{op}_rows"] = server.get(f"rows_op{op}", 0)
                out[f"op{op}_share_pct"] = 100 * (server[f"predict_op{op}_ms"] + server[f"fanout_op{op}_ms"]) / max(1e-9, busy)
                out[f"op{op}_rows_share_pct"] = 100 * server.get(f"rows_op{op}", 0) / server["rows"]
                for part in ("validation", "prepare", "pack", "forward"):
                    out[f"op{op}_{part}_ms_per_batch"] = server[f"{part}_op{op}_ms"] / n
                out[f"op{op}_rows_per_batch"] = server.get(f"rows_op{op}", 0) / n
    elif row["fast_sampling"]:
        rows = sum(v["rows"] for v in server.values())
        batches = sum(v["batches"] for v in server.values())
        out.update(mean_batch_rows=rows / max(1, batches),
                   batch_total_ms=sum(v.get("total_ms", 0) for v in server.values()) / max(1, batches))
    return out


TABLE_COLUMNS = [
    ("配置", lambda r, b: ("fast " if r["fast_sampling"] else "") + f"{r['workers']}/{r['procs']}"),
    ("局/秒", lambda r, b: f"{r['games_per_sec']:.2f}"),
    ("实际并发", lambda r, b: f"{b['effective_concurrency']:.0f}"),
    ("决策/秒", lambda r, b: f"{r['decisions_per_sec']:.0f}"),
    ("平均每批行数", lambda r, b: f"{b.get('mean_batch_rows', float('nan')):.1f}"),
    ("每帧请求数", lambda r, b: f"{b['srv_requests_per_frame']:.1f}" if "srv_requests_per_frame" in b else "—"),
    ("服务器行/秒", lambda r, b: f"{b['server_rows_per_sec']:.0f}" if "server_rows_per_sec" in b else "—"),
    ("换牌行占比", lambda r, b: f"{b['op2_rows_share_pct']:.0f}%" if "op2_rows_share_pct" in b else "—"),
    ("换牌占服务器时间", lambda r, b: f"{b['op2_share_pct']:.0f}%" if "op2_share_pct" in b else "—"),
    ("GPU 利用率", lambda r, b: "—" if r["gpu_util"] is None else f"{r['gpu_util']:.0f}%"),
    ("CPU 核", lambda r, b: "—" if r["cpu_cores_used"] is None else f"{r['cpu_cores_used']:.1f}"),
    ("引擎 ms", lambda r, b: f"{b['engine_ms']:.2f}"),
    ("C# 本地 ms", lambda r, b: f"{b['facts_filter_ms'] + b['encode_ms'] + b['serialize_ms'] + b['parse_ms'] + b['decision_other_ms']:.2f}"),
    ("RPC 往返 ms", lambda r, b: f"{b['rpc_ms']:.2f}"),
    ("传输 ms", lambda r, b: f"{b['transport_ms']:.2f}" if "transport_ms" in b else "—"),
    ("服务端解析 ms", lambda r, b: f"{b['srv_parse_ms']:.2f}" if "srv_parse_ms" in b else "—"),
    ("排队等待 ms", lambda r, b: f"{b['srv_queue_wait_ms']:.2f}" if "srv_queue_wait_ms" in b else "—"),
    ("每批前向 ms", lambda r, b: f"{b['batch_forward_ms']:.2f}" if "batch_forward_ms" in b else "—"),
    ("回包 ms", lambda r, b: f"{b['srv_respond_ms'] + b['srv_send_ms']:.2f}" if "srv_respond_ms" in b else "—"),
]


def write_table(out, rows, bench, meta):
    lines = [f"提交 {meta['git']}，{meta['host']}，{meta['gpu']}，{meta['cpus']} 核，检查点 {meta['ckpt']}（SHA-256 {meta['ckpt_sha256'][:12]}…），"
             f"mull_draws {meta['mull_draws']}，服务器额外参数 {meta['server_flags'] or '无'}，"
             f"推理进程 {meta.get('inference_servers', 1)}，AUTOSTONE_GPU_MUX {meta.get('gpu_mux', 'default')}", "",
             "| " + " | ".join(name for name, _ in TABLE_COLUMNS) + " |", "|" + "---|" * len(TABLE_COLUMNS)]
    for row in rows:
        b = breakdown(row)
        lines.append("| " + " | ".join(fn(row, b) for _, fn in TABLE_COLUMNS) + " |")
    lines += ["", "每个决策的毫秒数按 C# 游戏线程累计后除以决策数（并发越高，单个决策墙钟越长）；服务端按请求或按批平均。",
              "C# 本地 = facts 与动作过滤 + 局面编码 + 请求序列化 + 回包解析 + 决策内其余；传输 = C# 测到的往返 − 服务端处理请求的时间。"]
    if bench:
        lines += ["", "| 批大小 | 每批 ms | 局面/秒 | 打包 ms | 前向 ms |", "|---|---|---|---|---|"]
        for size, value in bench.items():
            lines.append(f"| {size} | {value['ms']:.2f} | {value['rows_per_sec']:.0f} | {value['pack_ms']:.2f} | {value['forward_ms']:.2f} |")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def parse_configs(text):
    configs = []
    for item in filter(None, (text or "").split(",")):
        workers, procs = (int(x) for x in item.split("/"))
        configs.append((workers, procs))
    return configs


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--configs", default="8/8,64/8,128/16,256/16,512/24,1024/24")
    parser.add_argument("--fast-configs", default="64/8,256/16")
    parser.add_argument("--first", type=int, default=9500000)
    parser.add_argument("--min-seeds", type=int, default=128, help="Seeds per config: max(this, 2 * workers).")
    parser.add_argument("--warmup-seeds", type=int, default=16)
    parser.add_argument("--bench-sizes", default="1,8,32,64,128,256,512,1024", help="Empty: no benchmark.")
    parser.add_argument("--ppo-args", default="", help='Extra train_autostone ppo arguments, e.g. "--mull-draws 4".')
    parser.add_argument("--server-flags", default="", help='Extra inference-server flags, e.g. "--compile".')
    parser.add_argument("--dump-rows", type=Path, help="After the standard-path configs, pickle the kept requests here.")
    args_cli = parser.parse_args()
    out = args_cli.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    args = ppo_args(args_cli.ckpt.resolve(), out / "ppo-args", args_cli.first, shlex.split(args_cli.ppo_args))
    meta = dict(git=subprocess.run(["git", "log", "--oneline", "-1"], cwd=EXP, capture_output=True, text=True).stdout.strip(),
                dirty=subprocess.run(["git", "status", "--short"], cwd=EXP, capture_output=True, text=True).stdout.splitlines(),
                gpu=subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                                   text=True).stdout.strip().splitlines()[0],
                cpus=int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count())), host=os.uname().nodename,
                ckpt=str(args_cli.ckpt), ckpt_sha256=T.file_sha256(args_cli.ckpt), hand_labels=args._hand_labels,
                worker=str(args.worker), first=args_cli.first, ppo_args=args_cli.ppo_args,
                server_flags=args_cli.server_flags, mull_draws=args.mull_draws,
                inference_servers=args.inference_servers, gpu_mux=os.environ.get("AUTOSTONE_GPU_MUX", "default"))
    print(json.dumps(meta, ensure_ascii=False), flush=True)
    rows, bench = [], {}
    for fast, configs in ((False, parse_configs(args_cli.configs)), (True, parse_configs(args_cli.fast_configs))):
        if not configs:
            continue
        args.server_flags = (["--fast-sampling"] if fast else ["--profile"]) + shlex.split(args_cli.server_flags)
        with T.gpu_server(args, args.init) as port:
            run_config(args, port, f"warmup-{'fast' if fast else 'std'}", 32, 8, args_cli.warmup_seeds, out, fast=fast)
            for workers, procs in configs:
                seeds = max(args_cli.min_seeds, 2 * workers)  # about 4 games per concurrent slot
                label = f"{'fast-' if fast else ''}w{workers}-p{procs}"
                print(f"{time.strftime('%T')} {label}: {seeds} seeds", flush=True)
                row = run_config(args, port, label, workers, procs, seeds, out, fast=fast)
                rows.append(row)
                (out / "results.json").write_text(json.dumps(dict(meta=meta, rows=rows, bench=bench), indent=1))
                print(json.dumps(dict(label=label, games_per_sec=row["games_per_sec"], **breakdown(row))), flush=True)
            if not fast and args_cli.dump_rows:
                print(json.dumps(control_rpc(port, "profile_dump", path=str(args_cli.dump_rows.resolve()))), flush=True)
            if not fast and args_cli.bench_sizes:
                sizes = [int(x) for x in args_cli.bench_sizes.split(",")]
                bench = control_rpc(port, "profile_bench", sizes=sizes, repeats=20)
    (out / "results.json").write_text(json.dumps(dict(meta=meta, rows=rows, bench=bench), indent=1))
    write_table(out, rows, bench, meta)


if __name__ == "__main__":
    main()
