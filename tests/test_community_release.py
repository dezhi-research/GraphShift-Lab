"""Stage 8 public distribution, community documentation, and release workflow tests."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_container_workflow_publishes_versioned_ghcr_image_only_from_main() -> None:
    workflow = (ROOT / ".github/workflows/docker.yml").read_text(encoding="utf-8")
    assert "packages: write" in workflow
    assert "docker/login-action@v3" in workflow
    assert "registry: ghcr.io" in workflow
    assert "password: ${{ secrets.GITHUB_TOKEN }}" in workflow
    main_only = "github.event_name != 'pull_request' && github.ref == 'refs/heads/main'"
    assert workflow.count(main_only) == 2
    for token in (
        "REGISTRY_IMAGE: ghcr.io/${{ github.repository_owner }}/graphshift-lab",
        "tomllib.load(open('pyproject.toml', 'rb'))['project']['version']",
        'docker tag graphshift-lab:ci "${REGISTRY_IMAGE}:latest"',
        'docker tag graphshift-lab:ci "${REGISTRY_IMAGE}:v${VERSION}"',
        'docker tag graphshift-lab:ci "${REGISTRY_IMAGE}:sha-${GITHUB_SHA::12}"',
        'docker push "${REGISTRY_IMAGE}:latest"',
        'docker push "${REGISTRY_IMAGE}:v${VERSION}"',
        'docker push "${REGISTRY_IMAGE}:sha-${GITHUB_SHA::12}"',
    ):
        assert token in workflow
    # Publish only after the container passed health/HTTP and import smoke tests.
    assert workflow.index("Wait for Streamlit health and verify HTTP") < workflow.index(
        "Publish CPU-only image to GitHub Container Registry"
    )
    assert workflow.index("Smoke-test imports and localization inside the image") < workflow.index(
        "Publish CPU-only image to GitHub Container Registry"
    )
    # Cleanup is guaranteed even if a previous step fails.
    cleanup = workflow.split("Stop container", 1)[1]
    assert "if: always()" in cleanup


def test_contributing_and_security_guides_cover_workflow_and_research_integrity() -> None:
    contributing = (ROOT / "CONTRIBUTING.md").read_text(encoding="utf-8")
    for phrase in (
        "Development setup",
        "ruff check .",
        "ruff format --check .",
        "pytest",
        "No target-test leakage.",
        "Report negatives and limitations.",
        "Bilingual UI changes",
        "Pull request checklist",
        "MIT License",
    ):
        assert phrase in contributing
    security = (ROOT / "SECURITY.md").read_text(encoding="utf-8")
    for phrase in (
        "Supported versions",
        "0.8.x",
        "do not open a public issue",
        "security/advisories/new",
        "no built-in authentication",
        "Never commit",
    ):
        assert phrase in security
    conduct = (ROOT / "CODE_OF_CONDUCT.md").read_text(encoding="utf-8")
    assert "Contributor Covenant" in conduct
    assert "harassment-free experience" in conduct


def test_issue_forms_and_pull_request_template_are_complete_and_valid_text() -> None:
    issue_dir = ROOT / ".github" / "ISSUE_TEMPLATE"
    bug = (issue_dir / "bug_report.yml").read_text(encoding="utf-8")
    feature = (issue_dir / "feature_request.yml").read_text(encoding="utf-8")
    for text, title, field in (
        (bug, "Bug report", "Reproduction steps"),
        (feature, "Feature request", "Evaluation plan and integrity checks"),
    ):
        assert f"name: {title}" in text
        assert "description:" in text
        assert 'title: "[' in text
        assert "body:" in text
        assert "type: textarea" in text
        assert "validations:" in text
        assert field in text
        assert text.count("required: true") >= 2
        assert "  - type: " in text
        assert "\t" not in text
    pr = (ROOT / ".github" / "pull_request_template.md").read_text(encoding="utf-8")
    for phrase in (
        "## Summary",
        "## Research integrity and scope",
        "Target-test labels/edges are read only after all fits/selection",
        "Tests were added or updated",
        "English and 简体中文",
        "CHANGELOG.md",
    ):
        assert phrase in pr


def test_changelog_and_readmes_describe_public_distribution_and_release() -> None:
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    for phrase in (
        "## [0.8.0]",
        "ghcr.io/dezhi-research/graphshift-lab",
        "GitHub Release v0.8.0",
        "## [0.7.0]",
        "## [0.6.0]",
        "## [0.5.0]",
        "Earlier stages (0.1.0–0.2.0)",
    ):
        assert phrase in changelog
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for phrase in (
        "pkgs/container/graphshift-lab",
        "releases/tag/v0.8.0",
        "docs/experiment-guide.md",
        "docs/deployment.md#public-access",
        "CONTRIBUTING.md",
        "SECURITY.md",
        "CHANGELOG.md",
        "releases/latest",
    ):
        assert phrase in readme
    chinese = (ROOT / "README.zh-CN.md").read_text(encoding="utf-8")
    for phrase in (
        "pkgs/container/graphshift-lab",
        "releases/tag/v0.8.0",
        "docs/deployment.md#public-access",
        "CONTRIBUTING.md",
        "CHANGELOG.md",
    ):
        assert phrase in chinese
    for document in (readme, chinese):
        assert "127.0.0.1" not in document
        assert "localhost" not in document
        assert "preview.chatgpt.site" not in document


def test_deployment_guide_documents_prebuilt_ghcr_image_and_publish_tags() -> None:
    guide = (ROOT / "docs/deployment.md").read_text(encoding="utf-8")
    for phrase in (
        "docker pull ghcr.io/dezhi-research/graphshift-lab:latest",
        "ghcr.io/dezhi-research/graphshift-lab:v0.8.0",
        "sha-<12>",
        "linux/amd64",
        "pull requests build/smoke only",
        "publishes from `main`",
    ):
        assert phrase in guide
