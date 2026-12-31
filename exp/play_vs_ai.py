"""Open a local browser session against a trained checkpoint. Ctrl+C stops both processes."""
import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import webbrowser
from pathlib import Path

EXP = Path(__file__).resolve().parent
ROOT = EXP.parent
WEB = ROOT / "web"
RELEASE = ROOT / "weights/ema1301.pt"
RELEASE_SHA = "ca867a5a6c9a1360072ed18a6ecc2640512b0b5570cde7432cdb9fe0dcd30376"


def catalogue():
    """Use the same card text as the simulator. Missing translations fall back to English."""
    facts = ROOT / "fasterstone/facts"
    base = json.loads((facts / "violet-hold-2026-09.json").read_text("utf-8"))
    zh = json.loads((facts / "violet-hold-2026-09.zhCN.json").read_text("utf-8"))["text"]
    names = json.loads((WEB / "names.zh.json").read_text("utf-8"))
    cards = {}
    for c in base["cards"] + base["overlay"]["cards"]:
        key = c["id"]
        cards[key] = [c.get("name") or key, c.get("text") or "", names.get(key), zh.get(key, [None, None])[1]]
    return cards


def resolve_device(requested, cuda_available):
    if requested == "auto":
        return "cuda" if cuda_available else "cpu"
    if requested == "cuda" and not cuda_available:
        raise ValueError("CUDA is unavailable. Use --device cpu or install CUDA-enabled PyTorch.")
    return requested


def supports_legend(config):
    # The hand prediction RPC requires a history-free model.
    return bool(config.get("hand_prediction")) and config.get("history_mode") == "none"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, default=RELEASE, help="Trusted local .pt checkpoint")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Default: CUDA if available, otherwise CPU")
    parser.add_argument("--http", type=int, default=8766)
    parser.add_argument("--lang", choices=("zh", "en"), help="Default: saved preference or browser language")
    parser.add_argument("--decks", default="mix-20261228b", help="Pool name or decks.json path")
    parser.add_argument("--art-dir", type=Path, default=ROOT / "art",
                        help="Local card images, optionally under zhCN/ and enUS/ (default: art/)")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.http <= 65535:
        parser.error("--http must be between 1 and 65535")
    if not args.ckpt.is_file():
        parser.error("Download ema1301.pt from Releases into weights/ or pass --ckpt PATH.")
    if args.ckpt.resolve() == RELEASE.resolve():
        with RELEASE.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != RELEASE_SHA:
                parser.error("ema1301.pt checksum mismatch. Download it again from Releases.")
    import torch
    from train_autostone import (DEFAULT_DOTNET, DEFAULT_WORKER, checkpoint_rules, deck_pool_info,
                                 gpu_server, worker_command, worker_deck_options)
    from autostone_gpu_server import gpu_spec

    if not DEFAULT_WORKER.is_file():
        parser.error("Run dotnet build exp/Experiment.csproj -c Release first.")
    try:
        args.device = resolve_device(args.device, args.device != "cpu" and torch.cuda.is_available())
    except ValueError as error:
        parser.error(str(error))
    decks = Path(args.decks)
    if not decks.is_file():
        decks = EXP / "decks/ladder-3722" / args.decks / "decks.json"
    args.decks_info = deck_pool_info(decks)
    args.dotnet, args.worker = DEFAULT_DOTNET, DEFAULT_WORKER
    args.port, args.bf16, args.compile = 0, False, False
    args.server_flags = ["--static-weights"]
    if args.device == "cpu":
        args.server_flags.extend(["--cpu-threads", str(min(4, os.cpu_count() or 1))])
    rules = checkpoint_rules(str(args.ckpt.resolve()))
    config = torch.load(args.ckpt, map_location="cpu", weights_only=False)["config"]
    url = f"http://127.0.0.1:{args.http}/" + (f"?lang={args.lang}" if args.lang else "")
    with tempfile.TemporaryDirectory() as tmp, gpu_server(args, args.ckpt) as port:
        catalog = Path(tmp) / "cards.json"
        catalog.write_text(json.dumps(catalogue(), ensure_ascii=False), encoding="utf-8")
        cmd = worker_command(args, "autostone-play", model=gpu_spec(port, 0), http=args.http,
                             art_dir=args.art_dir.resolve(),
                             ai_name=args.ckpt.stem, page=WEB / "play.html", catalog=catalog,
                             banner=ROOT / "assets/mira-banner.webp", device=args.device,
                             hand_prediction=int(supports_legend(config)),
                             mull_mode="policy", **rules, **worker_deck_options(args))
        with subprocess.Popen(cmd, cwd=EXP, stdout=subprocess.PIPE, text=True,
                              encoding="utf-8", errors="replace") as play:
            try:
                for line in play.stdout:
                    if line.startswith("AUTOSTONE_PLAY "):
                        print(f"Open {url}   |   {args.device.upper()}   |   Ctrl+C to quit", flush=True)
                        if not args.no_browser:
                            webbrowser.open(url)
                    elif not line.startswith("AUTOSTONE_DECKS"):
                        print(line, end="")
                return play.wait()
            finally:
                if play.poll() is None:
                    play.terminate()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        pass
