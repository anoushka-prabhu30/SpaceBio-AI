"""Start loopback research services. Ctrl+C stops both."""

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen


def stop(*_):
    raise KeyboardInterrupt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("service", choices=["all", "api", "app"], nargs="?", default="all")
    p.add_argument(
        "--mode",
        choices=["portfolio", "full"],
        default=os.getenv("SPACEBIO_MODE", "portfolio"),
    )
    a = p.parse_args()
    host = os.getenv("SPACEBIO_HOST", "127.0.0.1")
    if host not in ("127.0.0.1", "localhost"):
        p.error("Only loopback is supported")
    api = int(os.getenv("SPACEBIO_API_PORT", "8000"))
    ui = int(os.getenv("SPACEBIO_UI_PORT", "8501"))
    base = f"http://{host}:{api}"
    env = {
        **os.environ,
        "SPACEBIO_MODE": a.mode,
        "SPACEBIO_API": base if a.service == "all" else os.getenv("SPACEBIO_API", ""),
        "OPENBLAS_NUM_THREADS": "1",
    }
    if not Path(
        env.get("SPACEBIO_ARTIFACTS", "artifacts/application"), a.mode, "manifest.json"
    ).exists():
        p.error(
            "Build the catalog first with python -m spacebio_ai.storage.catalog build"
        )
    children = []
    signal.signal(signal.SIGTERM, stop)

    def launch(*args):
        children.append(subprocess.Popen([sys.executable, "-m", *args], env=env))

    try:
        if a.service != "app":
            launch(
                "uvicorn",
                "api.main:app",
                "--host",
                host,
                "--port",
                str(api),
                "--no-access-log",
            )
            for _ in range(100):
                if children[0].poll() is not None:
                    raise SystemExit("API stopped")
                try:
                    with urlopen(base + "/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except URLError:
                    time.sleep(0.1)
            else:
                raise SystemExit("API unavailable")
        if a.service != "api":
            launch(
                "streamlit",
                "run",
                "app/main.py",
                "--server.address",
                host,
                "--server.port",
                str(ui),
            )
        while all(c.poll() is None for c in children):
            time.sleep(0.4)
        raise SystemExit("Service exited")
    except KeyboardInterrupt:
        pass
    finally:
        for c in children:
            if c.poll() is None:
                c.terminate()
        for c in children:
            try:
                c.wait(timeout=6)
            except subprocess.TimeoutExpired:
                c.kill()
                c.wait()


if __name__ == "__main__":
    main()
