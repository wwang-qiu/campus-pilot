"""Smoke-test an isolated source copy with example config and a fresh SQLite DB.

Run after installing dependencies and building the frontend:
python -m scripts.verify_clean_start
"""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="campus-clean-") as temporary:
        clean = Path(temporary)
        for directory in ("app", "knowledge"):
            shutil.copytree(
                ROOT / directory, clean / directory, ignore=shutil.ignore_patterns("__pycache__")
            )
        shutil.copy2(ROOT / ".env.example", clean / ".env")
        if (ROOT / "frontend/dist").exists():
            shutil.copytree(ROOT / "frontend/dist", clean / "frontend/dist")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        env = dict(os.environ)
        env.update(
            DEEPSEEK_API_KEY="",
            EMBEDDING_API_KEY="",
            EMBEDDING_BASE_URL="",
            REDIS_URL="",
            QDRANT_URL="",
            DATABASE_URL="sqlite+aiosqlite:///./data/local/app.db",
            LOCAL_EMBEDDING_ENABLED="false",
            CROSS_ENCODER_ENABLED="false",
            UNSTRUCTURED_ENABLED="false",
            MCP_REMOTE_URL="",
            APP_ENV="development",
            PYTHONIOENCODING="utf-8",
        )
        with (clean / "server.log").open("w", encoding="utf-8") as log:
            server = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "uvicorn",
                    "app.asgi:app",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(port),
                ],
                cwd=clean,
                env=env,
                stdout=log,
                stderr=log,
            )
            try:
                with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=30) as client:
                    for _ in range(120):
                        if server.poll() is not None:
                            raise RuntimeError((clean / "server.log").read_text(encoding="utf-8"))
                        try:
                            if client.get("/api/v1/health").status_code == 200:
                                break
                        except httpx.TransportError:
                            pass
                        time.sleep(0.25)
                    else:
                        raise RuntimeError("API startup timed out")
                    checks = {}
                    for path in (
                        "/api/v1/health",
                        "/api/v1/ready",
                        "/api/v1/capabilities",
                        "/docs",
                        "/",
                    ):
                        response = client.get(path)
                        response.raise_for_status()
                        checks[path] = response.status_code
                    greeting = client.post(
                        "/api/v1/chat", json={"message": "你好", "user_id": "u_demo"}
                    )
                    greeting.raise_for_status()
                    assert greeting.json()["answer"]
                    policy = client.post(
                        "/api/v1/chat",
                        json={"message": "选课预选阶段是什么时候？", "user_id": "u_demo"},
                    )
                    policy.raise_for_status()
                    assert policy.json()["answer"] and policy.json()["citations"]
                    report = {
                        "checks": checks,
                        "fresh_database": True,
                        "external_api_calls": False,
                        "greeting": greeting.json(),
                        "policy": policy.json(),
                    }
                    output = ROOT / "eval/reports/clean_start.json"
                    output.parent.mkdir(parents=True, exist_ok=True)
                    output.write_text(
                        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                    )
                    print(
                        json.dumps(
                            {"checks": checks, "policy_citations": len(policy.json()["citations"])}
                        )
                    )
            finally:
                server.terminate()
                try:
                    server.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


if __name__ == "__main__":
    main()
