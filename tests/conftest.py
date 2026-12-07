from pathlib import Path

import pytest


@pytest.fixture(scope="session")
def migration_git_template(tmp_path_factory):
    """Keep the shared Git seed visible to all migration fixture consumers."""
    from scripts import graph_cache_migration as migration

    repository = Path(__file__).resolve().parents[1]
    template = tmp_path_factory.mktemp("migration-git-template")
    revisions = (migration.HISTORICAL_REVISION, migration.APPROVED_BUILDER_REVISION)
    migration._git(template, "init", "-q")
    migration._git(template, "-c", "protocol.allow=never", "-c", "protocol.file.allow=always",
                   "fetch", "--no-tags", str(repository), *revisions)
    return template / ".git"
