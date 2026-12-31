"""Inference forward benchmark on saved real requests, eager against --compile.

The rows come from `profile_sampling.py --dump-rows` (the server's kept opcode-1 decision requests), so every machine
and mode runs the same inputs. Each mode loads the checkpoint the way autostone_gpu_server does (InferenceWorker.reload,
bf16, the server's own predict path), then for each batch size times `repeats` predicts after a warm-up; ms per batch
covers validation, row preparation, packing and the forward with its .cpu() copies. With several modes, the logits of
every mode are compared against the first on the same batches: value and policy max/mean absolute difference and the
share of rows (with 2+ actions) whose argmax action differs.

  python exp/profile_inference_bench.py --ckpt weights/model.pt --rows rows.pkl --modes eager,compile
"""
import argparse
import json
import os
import pickle
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

EXP = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP))

from autostone_gpu_server import InferenceWorker  # noqa: E402
from train_autostone import file_sha256  # noqa: E402


def load_worker(mode, ckpt, device):
    worker = InferenceWorker(device, True, mode == "compile")
    started = time.perf_counter()
    worker.reload(0, ckpt)
    predict, vocab, cfg, tag406, global_ids, eot_ids = worker.slots[0]
    kwargs = dict(tag406_id=tag406, global_strip_ids=global_ids, eot_strip_ids=eot_ids)
    return worker, (predict, len(vocab), cfg), kwargs, time.perf_counter() - started


def run_batch(worker, slot, kwargs, rows, timing=None):
    predict, vocab_size, cfg = slot
    return worker.predict(predict, vocab_size, cfg, 1, rows, sampling=timing, **kwargs)


def bench(worker, slot, kwargs, rows, sizes, repeats, warmup):
    report = {}
    for size in sizes:
        batch = [rows[i % len(rows)] for i in range(size)]
        started = time.perf_counter()
        for _ in range(warmup):
            run_batch(worker, slot, kwargs, batch)
        warm_s = time.perf_counter() - started
        timing = Counter()
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(repeats):
            run_batch(worker, slot, kwargs, batch, timing)
        ms = (time.perf_counter() - started) * 1000 / repeats
        report[size] = dict(ms=ms, rows_per_sec=size * 1000 / ms, forward_ms=(timing["eager_ms"] - timing["eager_pack_ms"]) / repeats,
                            pack_ms=timing["eager_pack_ms"] / repeats, validation_ms=timing["validation_ms"] / repeats,
                            warmup_s=warm_s)
        print(json.dumps(dict(size=size, **{k: round(v, 3) for k, v in report[size].items()})), flush=True)
    return report


def outputs(worker, slot, kwargs, rows, chunk):
    values, policies = [], []
    for start in range(0, len(rows), chunk):
        for value, logits in run_batch(worker, slot, kwargs, rows[start:start + chunk]):
            values.append(float(value))
            policies.append(np.asarray(logits, dtype=np.float64))
    return np.array(values), policies


def compare(reference, other):
    (ref_values, ref_policies), (values, policies) = reference, other
    value_diff = np.abs(values - ref_values)
    logit_diff = np.concatenate([np.abs(a - b) for a, b in zip(ref_policies, policies) if len(a)])
    multi = [(a, b) for a, b in zip(ref_policies, policies) if len(a) >= 2]
    flips = sum(int(np.argmax(a) != np.argmax(b)) for a, b in multi)
    return dict(rows=len(ref_values), value_max_abs=float(value_diff.max()), value_mean_abs=float(value_diff.mean()),
                logit_max_abs=float(logit_diff.max()), logit_mean_abs=float(logit_diff.mean()),
                rows_with_choice=len(multi), argmax_differs=flips, argmax_differs_pct=100 * flips / max(1, len(multi)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True, help="JSON report")
    parser.add_argument("--modes", default="eager", help="eager and/or compile, comma separated; the first is the reference")
    parser.add_argument("--sizes", default="1,8,32,64,128,256,512")
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--compare-chunk", type=int, default=64, help="Batch size for the logit comparison")
    parser.add_argument("--device", default="cuda")
    opts = parser.parse_args()
    torch.set_num_threads(1)  # as the server does
    with open(opts.rows, "rb") as stream:
        rows = pickle.load(stream)["rows"]
    sizes = [int(x) for x in opts.sizes.split(",")]
    meta = dict(host=os.uname().nodename, gpu=torch.cuda.get_device_name(0),
                cpu=next((line.split(":", 1)[1].strip() for line in subprocess.run(["lscpu"], capture_output=True, text=True).stdout.splitlines()
                          if line.startswith("Model name")), None),
                git=subprocess.run(["git", "log", "--oneline", "-1"], cwd=EXP, capture_output=True, text=True).stdout.strip(),
                ckpt=str(opts.ckpt), ckpt_sha256=file_sha256(opts.ckpt), rows_file=str(opts.rows),
                rows_sha256=file_sha256(opts.rows), rows=len(rows), torch=torch.__version__)
    print(json.dumps(meta), flush=True)
    report = dict(meta=meta, modes={}, compare={})
    reference = None
    for mode in opts.modes.split(","):
        worker, slot, kwargs, load_s = load_worker(mode, opts.ckpt, opts.device)
        try:
            print(json.dumps(dict(mode=mode, load_s=round(load_s, 1))), flush=True)
            report["modes"][mode] = dict(load_s=load_s, bench=bench(worker, slot, kwargs, rows, sizes, opts.repeats, opts.warmup))
            result = outputs(worker, slot, kwargs, rows, opts.compare_chunk)
            again = outputs(worker, slot, kwargs, rows, opts.compare_chunk)
            report["compare"][f"{mode}-repeat"] = compare(result, again)  # run-to-run baseline, same mode
            if reference is None:
                reference = (mode, result)
            else:
                report["compare"][f"{reference[0]}-vs-{mode}"] = compare(reference[1], result)
            for key, value in report["compare"].items():
                if key.startswith(mode) or key.endswith(mode):
                    print(json.dumps({key: value}), flush=True)
        finally:
            worker.close()
            del worker
            torch.cuda.empty_cache()
    opts.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
