"""Static configuration and deployment verification tests for Milestone 7."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_dockerfile_defines_non_root_user_healthcheck_and_layer_caching() -> None:
    """Dockerfile must use slim Python, cached deps, non-root USER, and HEALTHCHECK."""
    dockerfile = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")

    # Slim Python base image matching pyproject.toml (>=3.11) and explicit UTF-8 runtime locale
    assert re.search(r"^FROM\s+python:3\.\d+-slim\b", dockerfile, flags=re.MULTILINE)
    assert "PYTHONUTF8=1" in dockerfile
    assert "LANG=C.UTF-8" in dockerfile

    # Layer caching: dependency metadata copied and installed before application source
    pyproject_copy_idx = dockerfile.index("COPY pyproject.toml")
    src_copy_idx = dockerfile.index("COPY src/")
    assert pyproject_copy_idx < src_copy_idx

    # Non-root USER directive
    user_matches = re.findall(r"^USER\s+(\S+)", dockerfile, flags=re.MULTILINE)
    assert user_matches, "Dockerfile must declare a non-root USER."
    assert user_matches[-1].lower() not in {"root", "0"}

    # HEALTHCHECK targeting the health endpoint
    assert re.search(r"^HEALTHCHECK\b", dockerfile, flags=re.MULTILINE)
    assert "/api/v1/health" in dockerfile
    assert "/health" in dockerfile

    # Uvicorn startup command
    assert "uvicorn" in dockerfile
    assert "rag_assistant.main:app" in dockerfile


def test_dockerignore_excludes_secrets_vcs_caches_and_local_data() -> None:
    """`.dockerignore` must block secrets, Git metadata, caches, and local ChromaDB files."""
    dockerignore_lines = {
        line.strip()
        for line in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }

    required_exclusions = {
        ".env",
        ".git",
        ".venv",
        "__pycache__/",
        ".pytest_cache/",
        ".ruff_cache/",
        "data/",
    }
    missing = required_exclusions - dockerignore_lines
    assert not missing, f".dockerignore is missing required exclusions: {sorted(missing)}"


def test_docker_compose_defines_chroma_volume_env_file_and_no_hardcoded_secrets() -> None:
    """`docker-compose.yml` must mount persistent ChromaDB storage and avoid hardcoded secrets."""
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    compose_data = yaml.safe_load(compose_text)

    assert isinstance(compose_data, dict)
    services = compose_data.get("services")
    assert isinstance(services, dict) and services

    api_service = next(iter(services.values()))
    ports = api_service.get("ports")
    assert ports, "Compose service must expose an HTTP port."
    assert all(str(port).startswith("127.0.0.1:") for port in ports), (
        "Compose port mapping should bind to loopback (127.0.0.1) by default."
    )

    # Loads `.env` via env_file
    env_file = api_service.get("env_file")
    assert env_file, "Compose service must declare env_file pointing to .env."
    env_file_entries = env_file if isinstance(env_file, list) else [env_file]
    env_paths = [
        entry.get("path") if isinstance(entry, dict) else str(entry) for entry in env_file_entries
    ]
    assert ".env" in env_paths

    # Named persistent volume for ChromaDB persistence directory
    named_volumes = compose_data.get("volumes")
    assert isinstance(named_volumes, dict) and "chroma_data" in named_volumes
    service_volumes = api_service.get("volumes") or []
    assert any(
        isinstance(vol, str) and vol.startswith("chroma_data:") and "chroma" in vol
        for vol in service_volumes
    )

    # No hardcoded API keys or secret tokens
    assert "GEMINI_API_KEY" not in compose_text
    assert not re.search(r"AIza[0-9A-Za-z\-_]{20,}", compose_text)
    assert not re.search(r"sk-[0-9A-Za-z]{16,}", compose_text)


def test_github_actions_ci_runs_lint_pytest_and_offline_eval() -> None:
    """`.github/workflows/ci.yml` must trigger on main and run ruff, pytest, and offline eval."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    ci_text = ci_path.read_text(encoding="utf-8")
    ci_data = yaml.safe_load(ci_text)

    assert isinstance(ci_data, dict)
    # PyYAML parses unquoted `on` as boolean True in YAML 1.1
    triggers = ci_data.get("on") or ci_data.get(True)
    assert isinstance(triggers, dict)
    assert "main" in triggers["push"]["branches"]
    assert "main" in triggers["pull_request"]["branches"]

    jobs = ci_data["jobs"]
    all_steps = [step for job in jobs.values() for step in job.get("steps", [])]

    # Python setup with pip caching
    setup_python_steps = [
        step for step in all_steps if str(step.get("uses", "")).startswith("actions/setup-python")
    ]
    assert setup_python_steps, "CI must configure actions/setup-python."
    assert setup_python_steps[0].get("with", {}).get("cache") == "pip"

    # Required offline verification commands
    run_blocks = "\n".join(str(step.get("run", "")) for step in all_steps)
    assert "ruff check ." in run_blocks
    assert "pytest" in run_blocks
    assert "scripts/run_eval.py --mode offline" in run_blocks

    # Must not fail CI on pre-existing untouched formatting files
    assert "ruff format --check" not in run_blocks


def test_readme_documents_run_config_and_distinguishes_offline_from_live_eval() -> None:
    """`README.md` must pair benchmark metrics with run configuration and explain offline mode."""
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")

    # Slice-by-slice metrics table
    for required_slice in ("arabic", "english", "cross_lingual", "unanswerable", "overall"):
        assert required_slice in readme

    # Full run configuration metadata alongside benchmark numbers (rag-eval-quality)
    for config_token in (
        "offline-deterministic-bilingual-v1",
        "offline-deterministic-llm-v1",
        "top_k=5",
        "min_relevance_score=0.72",
        "chunk_size=800",
        "chunk_overlap=150",
        "3` PDFs",
    ):
        assert config_token in readme

    # Explicit distinction between deterministic offline validation and live benchmarking
    lowered = readme.lower()
    assert "deterministic mock" in lowered
    assert "not" in lowered and "live model quality" in lowered
    assert "python scripts/run_eval.py --mode offline" in readme
    assert "python scripts/run_eval.py --mode live" in readme

    # Quickstart and Docker Compose coverage
    assert "docker compose up --build" in readme
    assert ".env.example" in readme
