# Deployment guide

GraphShift-Lab is a CPU-only Streamlit app. The repository is public and the
default synthetic workspace is fully offline; no secrets or external APIs are
needed for the main demo.

## Public access

The [public browser lab](https://graphshift-lab.pithyebony2048.chatgpt.site)
supports graph comparison, structural perturbations, and JSON downloads. It runs
in the visitor's browser.

To host the full Python lab with the training workflows, deploy it to
[Streamlit Community Cloud](#option-b--streamlit-community-cloud) or
[a CPU container host](#option-c--small-cpu-vm--container-host).
The Docker commands below use `127.0.0.1` for access from the computer running
Docker.

Before sharing or adding the link to either README:

1. Set the hosted app's visibility to **Public**.
2. Open the HTTPS URL in a private browser window with the hosting account
   signed out. Confirm that Overview loads and open one experiment lab.
3. Share the verified HTTPS URL. For a direct lab link, add
   `/?lab=temporal&lang=zh` to the deployed origin.

## Published GHCR image (fastest)

Stage 8 publishes the CPU-only image to GitHub Container Registry. No local
Python environment is needed:

```bash
docker pull ghcr.io/dezhi-research/graphshift-lab:latest
docker run --rm --name graphshift-lab --publish 8501:8501 \
  ghcr.io/dezhi-research/graphshift-lab:latest
```

Available tags:

- `ghcr.io/dezhi-research/graphshift-lab:latest`
- `ghcr.io/dezhi-research/graphshift-lab:v0.8.0`
- `ghcr.io/dezhi-research/graphshift-lab:sha-<12>` (immutable commit tag)

The image is **linux/amd64** CPU-only (built on `ubuntu-latest`). Package page:
<https://github.com/dezhi-research/GraphShift-Lab/pkgs/container/graphshift-lab>.
To update an existing local tag, run `docker pull ...:latest` again. The public
image is the same Dockerfile described below; no hosted Streamlit URL is
implied by publishing a container image.

## Option A — Docker (recommended for a reproducible CPU demo)

Requirements: Docker Engine / Docker Desktop with Compose v2.

```bash
docker build --tag graphshift-lab:local .
docker run --rm --name graphshift-lab --publish 8501:8501 graphshift-lab:local
```

Open <http://127.0.0.1:8501/> or directly:

```text
http://127.0.0.1:8501/?lab=neural&lang=zh&seed=42
```

The image:

- uses Python 3.11 slim and installs the pinned CPU-only PyTorch wheel first;
- runs as non-root user `appuser`;
- listens on `PORT` (default `8501`) and binds `0.0.0.0` inside the container;
- exposes a `HEALTHCHECK` hitting `/_stcore/health` via the stdlib script
  [`scripts/docker_healthcheck.py`](../scripts/docker_healthcheck.py);
- copies only the runtime application surface (see `.dockerignore`).

Check health yourself:

```bash
curl --fail http://127.0.0.1:8501/_stcore/health
```

Stop and remove:

```bash
docker rm --force graphshift-lab
```

### Compose

```bash
docker compose up --build
# ... later
docker compose down
```

Compose publishes `8501:8501` and keeps optional real-data caches in the named
volume `graphshift-data` at `/app/data`. The default synthetic demo works without
that volume. Model training remains on CPU.

### Change host port or container port

```bash
# Host port 8600 -> container 8501
docker build -t graphshift-lab:local .
docker run --rm -p 8600:8501 graphshift-lab:local

# Custom container port (health check follows PORT)
docker run --rm -e PORT=9000 -p 9000:9000 graphshift-lab:local
```

## Option B — Streamlit Community Cloud

The repository is public, so a maintainer can deploy without building a server:

1. Sign in at <https://share.streamlit.io/> with the GitHub account that owns
   `dezhi-research/GraphShift-Lab` (or has access).
2. Choose **Create app** / **Deploy an app** → **Deploy from GitHub**.
3. Repository: `dezhi-research/GraphShift-Lab`; branch: `main`; main file:
   `app.py`; Python version: `3.11`.
4. Deploy with the secrets field empty. The default synthetic demo needs no secrets.
   Open the app settings and make the app public.
5. First build may take several minutes because PyTorch is large. Confirm the
   health URL (normally `https://<app-name>.streamlit.app/_stcore/health`) and
   then open `/?lab=neural&lang=zh&seed=42`.

Notes:

- This repository's requirements include pinned packages, including
  `torch==2.7.1` and `streamlit==1.69.0`. If the hosted builder cannot satisfy
  a pin, use Docker on a small CPU VM/container host instead.
- Streamlit Community Cloud was **not** configured or verified in this release
  because it requires a hosting-account sign-in.
- No uploaded data, API keys or GPU are required for the default synthetic demo.

## Option C — small CPU VM / container host

Run `docker compose up -d` behind a reverse proxy, or point a platform at the
Dockerfile:

- memory: 2 GB recommended (image pull + Python/PyTorch imports); 1 GB may work
  but is tight for full neural labs;
- disk: allow several GB for the pinned Python/PyTorch packages;
- port: publish the container's `8501` or set `PORT`;
- health check path: `/_stcore/health`;
- no GPU is required or used in this release.

## Continuous verification

[`.github/workflows/docker.yml`](../.github/workflows/docker.yml) runs on push,
pull request and manual dispatch:

1. `docker build --tag graphshift-lab:ci .`
2. start the container and wait for `/_stcore/health` to return `ok`;
3. verify the root HTTP response is `200`;
4. run an import/smoke check inside the image (`streamlit`, `torch`, bilingual
   message catalog);
5. print container logs and remove the container.

When the event is a push or manual dispatch on `main` and the smoke gates pass,
the workflow also logs in with `GITHUB_TOKEN` (`packages: write`) and publishes
the image to GHCR with tags `latest`, `v<pyproject version>` and `sha-<12>`.
In short: pull requests build/smoke only; the workflow publishes from `main` only after the health, HTTP and import gates pass. PRs never publish images. A failing gate prevents the publish steps from running.

When viewing a workflow run on GitHub, open the **Container** workflow; the
ordinary Python test workflow remains in `.github/workflows/ci.yml`.

## Local non-Docker launcher

Windows users can still double-click `Open-GraphShift-Lab.cmd`; Linux/macOS use:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.7.1"
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
streamlit run app.py --server.headless true --server.port 8501
```

Local direct links such as `http://127.0.0.1:8501/?lab=neural&lang=zh` work
only while that local server is running.
