"""Single-container launcher for Hugging Face Spaces (FastAPI + Streamlit)."""

import os
import signal
import subprocess
import sys
import time
import urllib.request


def _wait_for_backend(url: str, timeout_seconds: float = 15.0) -> None:
    """Wait briefly for local FastAPI backend readiness before starting Streamlit."""
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except Exception:
            time.sleep(0.5)


def main() -> int:
    """Start Uvicorn backend on 127.0.0.1:8000 and Streamlit frontend on PORT (7860)."""
    frontend_port = os.getenv("PORT", "7860")
    env = os.environ.copy()
    env.setdefault("BACKEND_URL", "http://127.0.0.1:8000")

    backend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        env=env,
    )

    _wait_for_backend("http://127.0.0.1:8000/health", timeout_seconds=15.0)

    frontend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "frontend/app.py",
            "--server.address=0.0.0.0",
            f"--server.port={frontend_port}",
            "--server.headless=true",
        ],
        env=env,
    )

    def _shutdown(_signum, _frame) -> None:
        for proc in (frontend_proc, backend_proc):
            if proc.poll() is None:
                proc.terminate()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)

    try:
        exit_code = frontend_proc.wait()
    finally:
        if backend_proc.poll() is None:
            backend_proc.terminate()
            backend_proc.wait(timeout=5)
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
