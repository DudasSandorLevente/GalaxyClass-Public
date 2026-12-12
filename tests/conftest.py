import hashlib
from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def _migration_history(tmp_path_factory):
    """Build two local commits without fetching any historical commits."""
    from scripts import graph_cache_migration as migration

    repository = Path(__file__).resolve().parents[1]
    root = tmp_path_factory.mktemp("migration-git-template")
    source = root / "Source"
    source.mkdir()
    git = migration._git
    git(root, "init", "-q")
    git(root, "config", "core.autocrlf", "false")

    def snapshot(message):
        git(root, "add", "--", "Source")
        git(root, "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
            "-c", "commit.gpgsign=false", "-c", "core.hooksPath=.git/no-hooks",
            "commit", "-qm", message)
        return git(root, "rev-parse", "HEAD").decode().strip()

    # Pre-retry builder and its five algorithm dependencies in the public tree.
    base = "9cd8f9d19b64ce5f388756cdb3fd0cbb114f97d7"
    hashes = {}
    for name in migration.APPROVED_ALGORITHM_SHA256:
        path = f"Source/{name}"
        data = git(repository, "show", f"{base}:{path}")
        (source / name).write_bytes(data)
        hashes[path] = hashlib.sha256(data).hexdigest()
    historical = snapshot("Historical cache inputs")
    builder = git(repository, "cat-file", "blob", "7c28cfaf04086ede7b94a07badf0f04c3cb226a6")
    (source / "GalaxyGraphBuilder.py").write_bytes(builder)
    approved = snapshot("Approved diagnostic builder")
    return root / ".git", historical, approved, hashes


@pytest.fixture
def migration_git_template(_migration_history, monkeypatch):
    from scripts import graph_cache_migration as migration

    directory, historical, approved, hashes = _migration_history
    monkeypatch.setattr(migration, "HISTORICAL_REVISION", historical)
    monkeypatch.setattr(migration, "APPROVED_BUILDER_REVISION", approved)
    return directory, hashes.copy()
