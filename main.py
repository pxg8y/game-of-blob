#!/usr/bin/env python3
"""Entry point for Blob Life: Open-Ended Artificial Life & Online-RL Simulator."""

import argparse
import inspect
import os
import threading
import webbrowser
import uvicorn


def main() -> None:
    parser = argparse.ArgumentParser(description="Blob Life — Open-Ended Artificial Life Simulator")
    parser.add_argument("--host", default="127.0.0.1", help="Host address (default: 127.0.0.1; pass 0.0.0.0 for LAN)")
    parser.add_argument("--port", type=int, default=8000, help="Port number (default: 8000)")
    parser.add_argument("--speed", type=int, default=1, help="Simulation speed/steps per frame (default: 1)")
    parser.add_argument("--seed", type=int, default=None, help="Random seed override for simulation initialization")
    parser.add_argument("--blobs", type=int, default=None, help="Initial blob population override")
    parser.add_argument("--no-browser", action="store_true", help="Headless/server mode without opening a browser window")
    args = parser.parse_args()

    if not (1 <= args.port <= 65535):
        parser.error("--port must be between 1 and 65535")
    if args.speed < 1:
        parser.error("--speed must be >= 1")
    if args.blobs is not None and args.blobs < 0:
        parser.error("--blobs must be >= 0")

    os.environ["BLOB_SPEED"] = str(args.speed)
    if args.seed is not None:
        os.environ["BLOB_SEED"] = str(args.seed)
    if args.blobs is not None:
        os.environ["BLOB_INITIAL_BLOBS"] = str(args.blobs)

    display_host = "127.0.0.1" if args.host in ("0.0.0.0", "::", "") else args.host  # noqa: S104
    url = f"http://{display_host}:{args.port}"
    print(f"Starting Blob Life (Open-Ended RL) on {url} (bind {args.host}) [Speed: {args.speed}x]")

    if not args.no_browser:
        def _open_browser() -> None:
            try:
                webbrowser.open(url)
            except Exception as exc:
                print(f"Could not open browser automatically: {exc}")
        t = threading.Timer(1.0, _open_browser)
        t.daemon = True
        t.start()

    run_kwargs = {}
    if "ws_per_message_deflate" in inspect.signature(uvicorn.Config.__init__).parameters:
        run_kwargs["ws_per_message_deflate"] = False
    uvicorn.run(
        "blob_sim.server:app",
        host=args.host,
        port=args.port,
        log_level="info",
        **run_kwargs,
    )


if __name__ == "__main__":
    main()
