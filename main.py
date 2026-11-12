"""Multi-camera people counting & ground-plane tracking (WILDTRACK).

Commands
--------
run        Process the dataset offline, evaluate vs ground truth, optionally visualize.
serve      Replay the dataset through a FastAPI + WebSocket API.
download   Download & extract the WILDTRACK annotated dataset (~7 GB).

Examples
--------
python main.py run --root C:/data/Wildtrack --frames 50 --visualize
python main.py serve --root C:/data/Wildtrack --port 8000
python main.py download --dst C:/data/Wildtrack
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import yaml


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f) or {}


def _apply_root(cfg: dict, root: str | None) -> dict:
    if root:
        cfg.setdefault("dataset", {})["root"] = root
    return cfg


def cmd_run(args) -> None:
    cfg = _apply_root(load_config(args.config), args.root)
    from pipeline import TrackingPipeline

    pipeline = TrackingPipeline(cfg)
    result = pipeline.run(
        max_frames=args.frames,
        visualize=args.visualize,
        vis_dir=args.out,
        evaluate=not args.no_eval,
    )

    metrics = result.get("metrics")
    if metrics:
        print(json.dumps(metrics, indent=2))

    out_json = args.json_out
    if out_json is None and args.out:
        os.makedirs(args.out, exist_ok=True)
        out_json = os.path.join(args.out, "tracking_results.json")
    if out_json:
        with open(out_json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Results written to {out_json}")


def cmd_serve(args) -> None:
    cfg = _apply_root(load_config(args.config), args.root)
    from pipeline import TrackingPipeline
    from api import app as api_app

    pipeline = TrackingPipeline(cfg)
    api_app.configure(pipeline)
    api_app.start(max_frames=args.frames, delay=args.delay)
    print(f"Serving at http://{args.host}:{args.port}")
    print("  GET  /api/tracking/summary")
    print("  GET  /api/tracking/people")
    print("  WS   /ws/tracking")
    import uvicorn

    uvicorn.run(api_app.app, host=args.host, port=args.port, log_level="info")


def cmd_download(args) -> None:
    from wildtrack.download import DEFAULT_URLS, download, extract

    os.makedirs(args.dst, exist_ok=True)
    zip_path = os.path.join(args.dst, "Wildtrack_dataset_full.zip")
    download(DEFAULT_URLS, zip_path)
    extract(zip_path, args.dst)
    print(f"Dataset ready at {args.dst}. Set dataset.root in config/config.yaml accordingly.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/config.yaml", help="path to config.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="process offline and evaluate")
    p_run.add_argument("--root", help="dataset root (overrides config)")
    p_run.add_argument("--frames", type=int, default=None, help="limit number of frames")
    p_run.add_argument("--visualize", action="store_true", help="render ground-plane frames")
    p_run.add_argument("--out", default=None, help="output directory for visuals/results")
    p_run.add_argument("--json-out", default=None, help="write full results JSON here")
    p_run.add_argument("--no-eval", action="store_true", help="skip ground-truth evaluation")
    p_run.set_defaults(func=cmd_run)

    p_serve = sub.add_parser("serve", help="serve via FastAPI + WebSocket")
    p_serve.add_argument("--root", help="dataset root (overrides config)")
    p_serve.add_argument("--frames", type=int, default=None, help="limit replayed frames")
    p_serve.add_argument("--host", default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8000)
    p_serve.add_argument("--delay", type=float, default=0.0, help="replay delay between frames (s)")
    p_serve.set_defaults(func=cmd_serve)

    p_dl = sub.add_parser("download", help="download the WILDTRACK dataset")
    p_dl.add_argument("--dst", default="data/Wildtrack", help="destination directory")
    p_dl.set_defaults(func=cmd_download)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    try:
        args.func(args)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
