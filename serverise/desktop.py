"""Native Windows WebView2 desktop launcher for Serverise (with optional headless server mode)."""

from __future__ import annotations

import argparse
import os
import socket
import threading
import time
import urllib.request

import uvicorn

from .api import create_app
from .config import DEFAULT_HOST, DEFAULT_PORT
from .engine.acoustic import get_acoustic_governor


def _find_open_port(host: str, preferred: int) -> int:
    for p in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex((host, p)) != 0:
                return p
    return preferred


def _wait_for_server(url: str, timeout_s: float = 15.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/api/health", timeout=1.0) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.15)
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Serverise Blackwell Enterprise Fine-Tuning Studio")
    parser.add_argument("--headless", action="store_true", help="Run API/Web UI without opening native desktop window")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()

    # Keep CPU fans quiet during normal operation
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "2")

    port = _find_open_port(args.host, args.port)
    app = create_app()
    base_url = f"http://{args.host}:{port}"

    if args.headless:
        print(f"[Serverise] Running headless enterprise server at {base_url}")
        try:
            uvicorn.run(app, host=args.host, port=port, log_level="warning")
        finally:
            get_acoustic_governor().restore()
        return

    config = uvicorn.Config(app, host=args.host, port=port, log_level="warning")
    server = uvicorn.Server(config)
    srv_thread = threading.Thread(target=server.run, daemon=True, name="serverise-uvicorn")
    srv_thread.start()

    _wait_for_server(base_url, timeout_s=15.0)

    try:
        import webview  # type: ignore

        webview.create_window(
            title="Serverise — Blackwell Enterprise Fine-Tuning Studio",
            url=base_url,
            width=1440,
            height=900,
            min_size=(1120, 720),
            background_color="#0A0D12",
            text_select=True,
        )
        webview.start(gui="edgechromium" if os.name == "nt" else None)
    finally:
        server.should_exit = True
        get_acoustic_governor().restore()


if __name__ == "__main__":
    main()
