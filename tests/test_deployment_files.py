"""Stage 7 deployment packaging, container CI, and health-check tests."""

from __future__ import annotations

import importlib.util
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_is_cpu_only_non_root_health_checked_and_env_port_aware() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in dockerfile
    assert "torch==2.7.1" in dockerfile
    assert "download.pytorch.org/whl/cpu" in dockerfile
    assert (
        'org.opencontainers.image.source="https://github.com/dezhi-research/GraphShift-Lab"'
        in dockerfile
    )
    assert "requirements.txt" in dockerfile
    assert "EXPOSE 8501" in dockerfile
    assert "USER appuser" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "python scripts/docker_healthcheck.py" in dockerfile
    assert "streamlit run app.py" in dockerfile
    assert "--server.address 0.0.0.0" in dockerfile
    assert "${PORT:-8501}" in dockerfile
    assert "COPY graphshift ./graphshift" in dockerfile
    assert "COPY pages ./pages" in dockerfile
    assert '"""' not in dockerfile


def test_dockerignore_and_compose_keep_runtime_surface_small_and_persistent() -> None:
    ignore = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for pattern in (".git", ".github", ".venv", "tests", "docs", "data", "experiments/results"):
        assert pattern in ignore.splitlines()
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert "graphshift-lab:" in compose
    assert "dockerfile: Dockerfile" in compose
    assert '"8501:8501"' in compose
    assert "graphshift-data:/app/data" in compose
    assert "healthcheck:" in compose
    assert "scripts/docker_healthcheck.py" in compose
    assert "restart: unless-stopped" in compose


def test_container_workflow_builds_waits_for_health_checks_imports_and_stops() -> None:
    workflow = (ROOT / ".github/workflows/docker.yml").read_text(encoding="utf-8")
    for token in (
        "docker build --tag graphshift-lab:ci .",
        "docker run --detach --name graphshift-lab-ci --publish 8501:8501",
        "http://127.0.0.1:8501/_stcore/health",
        "curl --silent --output /dev/null --write-out '%{http_code}' http://127.0.0.1:8501/",
        "docker exec graphshift-lab-ci python -c",
        "from graphshift.i18n import TRANSLATIONS",
        "docker logs graphshift-lab-ci",
        "docker rm --force graphshift-lab-ci",
        "if: always()",
    ):
        assert token in workflow
    assert "pull_request:" in workflow
    assert "workflow_dispatch:" in workflow
    assert 'branches: ["main"]' in workflow


def test_deployment_guide_covers_docker_compose_cloud_and_honest_hosting_boundary() -> None:
    guide = (ROOT / "docs/deployment.md").read_text(encoding="utf-8")
    for phrase in (
        "docker build --tag graphshift-lab:local .",
        "docker compose up --build",
        "Streamlit Community Cloud",
        "## Public access",
        "The repository does not list a live public app yet.",
        "No public hosted URL is claimed.",
        "No uploaded data, API keys or GPU are required for the default synthetic demo.",
    ):
        assert phrase in guide
    assert "docs/deployment.md" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_container_healthcheck_detects_ok_and_failure_on_ephemeral_server() -> None:
    spec = importlib.util.spec_from_file_location(
        "graphshift_docker_healthcheck", ROOT / "scripts" / "docker_healthcheck.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    class HealthyHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802 (stdlib naming)
            if self.path == "/_stcore/health":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok")
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), HealthyHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_port
        assert module.check_health(port)
        assert module.check_health(port=port, timeout=1.0)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
    assert not module.check_health(port=1, timeout=0.1)
