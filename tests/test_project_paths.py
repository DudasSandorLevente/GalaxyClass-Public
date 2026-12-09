
import hashlib
import os
from pathlib import Path
import subprocess

import pytest

from Source import EvaluationReportStore, TrainingRunStore
from scripts import build_graph_cache, graph_cache_migration, project_paths, validate_graph_cache
from scripts.evaluate_galaxy_gnn import _parser


@pytest.fixture(params=[False, True], ids=["current", "lowercase"])
def layout(request, tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    if request.param:
        # Exercise only the next checkout's explicit constants. There is no runtime fallback.
        for name in ("GALAXY", "CACHE", "RUNS"):
            monkeypatch.setattr(project_paths, name, Path(name.lower()))
    for relative in (
        project_paths.GALAXY, project_paths.CACHE / "splits/quality_v1",
        project_paths.CACHE / "graphs_v2_quality_v1", "custom/cache",
    ):
        (root / relative).mkdir(parents=True)
    (root / "reference.json").touch()
    return root


def parse_paths(root, *extra):
    return validate_graph_cache.parse_arguments(
        ["--root", str(root), "--references", "reference.json", *extra]
    )


def test_canonical_and_explicit_cache_paths(layout):
    paths = validate_graph_cache.resolve_paths(parse_paths(layout, "--report-file", "new.json"))
    assert paths.cache_dir == layout / project_paths.CACHE / "graphs_v2_quality_v1"
    assert paths.quality_dir == layout / project_paths.CACHE / "splits/quality_v1"
    assert paths.report_file == layout / "new.json" and not paths.report_file.exists()
    paths = validate_graph_cache.resolve_paths(parse_paths(layout, "--cache-dir", "custom/cache"))
    assert paths.cache_dir == layout / "custom/cache"
    settings = build_graph_cache.Settings(layout)
    assert settings.cache == layout / project_paths.CACHE / "graphs_v2"
    assert settings.runs == settings.cache / "_runs"
    graph_cache_migration._check_paths(settings, layout / "new_cache", paths.quality_dir)


def test_wrong_roots_and_protected_outputs(layout):
    with pytest.raises(ValueError, match="Unexpected path type or existence"):
        validate_graph_cache.resolve_paths(parse_paths(layout / "missing", "--historical-cache-dir", "missing"))
    with pytest.raises(ValueError, match="Unsafe path"):
        validate_graph_cache.resolve_paths(parse_paths(layout, "--cache-dir", "../outside"))
    galaxy = layout / project_paths.GALAXY
    with pytest.raises(ValueError, match="overlaps canonical inputs"):
        validate_graph_cache.resolve_paths(parse_paths(layout, "--cache-dir", str(galaxy)))
    with pytest.raises(ValueError, match="overlaps protected artifacts"):
        validate_graph_cache.resolve_paths(parse_paths(layout, "--report-file", str(galaxy / "report.json")))
    with pytest.raises(ValueError, match="overlaps a protected directory"):
        graph_cache_migration._check_paths(build_graph_cache.Settings(layout), galaxy / "output",
                                           layout / project_paths.CACHE / "splits/quality_v1")
    with pytest.raises(ValueError, match="overlaps protected"):
        TrainingRunStore._output_root(galaxy, layout)
    with pytest.raises(ValueError, match="overlaps protected"):
        EvaluationReportStore._output_path(layout / "Save" / "output", layout / project_paths.RUNS,
                                           layout, "fixture", "report")
    assert EvaluationReportStore._output_path(layout.parent / "new_output", layout / project_paths.RUNS,
                                              layout, "fixture", "report") == (
        layout.parent / "new_output/fixture/report.json"
    )
    assert not (layout.parent / "new_output").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows path case semantics")
def test_windows_case_and_junction_cannot_redirect_output(layout):
    galaxy = layout / project_paths.GALAXY
    other_case = layout / galaxy.name.swapcase()
    if not other_case.is_dir():
        pytest.skip("fixture volume is case-sensitive")
    with pytest.raises(ValueError, match="overlaps protected artifacts"):
        validate_graph_cache.resolve_paths(parse_paths(layout, "--report-file", str(other_case / "report.json")))
    junction = layout / "junction"
    result = subprocess.run(["cmd.exe", "/d", "/c", "mklink", "/J", str(junction), str(galaxy)],
                            capture_output=True)
    if result.returncode:
        pytest.skip("Windows junction creation unavailable")
    try:
        with pytest.raises(ValueError, match="Unexpected linked path"):
            validate_graph_cache.resolve_paths(parse_paths(layout, "--report-file", str(junction / "report.json")))
        with pytest.raises(ValueError, match="Unexpected linked path"):
            EvaluationReportStore._output_path(junction / "output", layout / project_paths.RUNS,
                                               layout, "fixture", "report")
    finally:
        junction.rmdir()


def test_evaluator_default_and_explicit_paths(layout):
    args = ["evaluate", "--run-id", "fixture"]
    for name in ("reference", "manifest", "head", "best-checkpoint"):
        args.extend([f"--{name}-sha256", "0" * 64])
    defaults = _parser().parse_args(args)
    assert defaults.runs_root == project_paths.RUNS
    assert defaults.output_root == Path("Evaluations")
    explicit = _parser().parse_args(args + ["--runs-root", str(layout.parent / "explicit")])
    assert explicit.runs_root == layout.parent / "explicit"


@pytest.mark.parametrize("change", ["none", "revision", "blob_hash", "lowercase_key", "missing", "extra",
                                     "import", "algorithm"])
def test_historical_source_binding(tmp_path, monkeypatch, change):
    # Synthetic Git responses exercise the exact inventory and byte comparisons with no cache access.
    source = b"from Source.GraphCache import load_batch\n\ndef value():\n    return 17\n"
    names = (*graph_cache_migration.UNCHANGED_ALGORITHM_FILES, "Source/GalaxyGraphBuilder.py")
    hashes = {name: hashlib.sha256(source).hexdigest() for name in names}
    revision = graph_cache_migration.HISTORICAL_REVISION
    manifest = {"git_commit": revision, "source_files": hashes}
    for name in names:
        file = tmp_path / name
        file.parent.mkdir(exist_ok=True)
        file.write_bytes(source)

    def fake_git(root, command, *args):
        assert root == tmp_path
        if command == "ls-tree":
            assert args == ("-rz", revision, "--", "Source", "scripts")
            return b"".join(f"100644 blob {i:040x}\t{name}\0".encode() for i, name in enumerate(names))
        if command == "cat-file":
            assert args[0] == "blob" and len(args[1]) == 40
            return source
        approved = graph_cache_migration.APPROVED_BUILDER_REVISION
        assert command == "show" and args[0] in {
            f"{approved if name.endswith('GalaxyGraphBuilder.py') else revision}:{name}" for name in names
        }
        return source

    monkeypatch.setattr(graph_cache_migration, "_git", fake_git)
    name = names[-1]
    if change == "none":
        graph_cache_migration._historical_sources(tmp_path, manifest)
        return
    if change == "revision":
        manifest["git_commit"] = "0" * 40
        error = "outside the approved compatibility rule"
    elif change == "blob_hash":
        hashes[name] = "0" * 64
        error = "Historical source digest mismatch"
    elif change in ("lowercase_key", "missing", "extra"):
        if change != "extra":
            del hashes[name]
        if change != "missing":
            hashes[name.lower() if change == "lowercase_key" else "Source/extra.py"] = "0" * 64
        error = "Historical source inventory mismatch"
    else:
        replacement = source.replace(b"from Source", b"from source") if change == "import" else (
            source.replace(b"return 17", b"return 18")
        )
        (tmp_path / name).write_bytes(replacement)
        error = "Graph algorithm is outside the approved compatibility rule"
    with pytest.raises(ValueError, match=error):
        graph_cache_migration._historical_sources(tmp_path, manifest)
