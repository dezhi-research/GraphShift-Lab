"""Stdlib-only health check for the container image and Compose."""

from __future__ import annotations

import os
import sys
import urllib.request


def check_health(port: int | str | None = None, timeout: float = 3.0) -> bool:
    """Return True when Streamlit's health endpoint answers 200."""

    resolved_port = port or os.environ.get("PORT", "8501")
    url = f"http://127.0.0.1:{resolved_port}/_stcore/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def main() -> int:
    """Exit 0 if healthy, 1 otherwise."""

    return 0 if check_health() else 1


if __name__ == "__main__":
    sys.exit(main())
