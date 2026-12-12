"""Shared invariants of the generated-only quality cache."""
import hashlib
from io import BytesIO
import subprocess

from scripts import build_graph_cache as build
from scripts import graph_cache_audit as audit
from scripts import graph_cache_integrity as integrity
from scripts import validate_graph_cache as validator


def settings_for(root, plan):
    canonical, cache = plan["canonical"], plan["cache"]
    return build.Settings(root, {"dataset_splits.npz": canonical["split_sha256"],
                                 "metadata_preprocessing.joblib": canonical["preprocessing_sha256"]},
                          canonical["hdf5_sha256"], {k: v["graphs"] for k, v in cache["splits"].items()},
                          cache["graph_params"], cache["batch_size"])


def source_blobs(root, head, hashes):
    """Check all actual source digests against the named public tree, including on later checkouts."""
    def git(*args, data=None):
        return subprocess.check_output(["git", "--no-optional-locks", "--no-replace-objects", *args],
                                       cwd=root, input=data)

    validator.hex_value(head, "writer HEAD", 40)
    if git("cat-file", "-t", head).strip() != b"commit":
        raise ValueError("Writer HEAD is not a commit")
    tree = git("ls-tree", "-rz", head, "--", "source", "scripts")
    blobs = {}
    for entry in tree.decode().split("\0"):
        if entry.endswith(".py"):
            description, path = entry.split("\t", 1)
            mode, kind, oid = description.split()
            if mode not in ("100644", "100755") or kind != "blob":
                raise ValueError(f"Invalid writer Git entry: {path}")
            blobs[path] = oid
    if blobs.keys() != hashes.keys() or "scripts/build_quality_graph_cache.py" not in blobs:
        raise ValueError("Writer source inventory differs from Git tree")
    stream = BytesIO(git("cat-file", "--batch", data="".join(oid + "\n" for oid in blobs.values()).encode()))
    for path, oid in blobs.items():
        name, kind, size = stream.readline().decode().split()
        raw = stream.read(int(size))
        if (name != oid or kind != "blob" or stream.read(1) != b"\n"
                or hashlib.sha1(b"blob " + size.encode() + b"\0" + raw).hexdigest() != oid):
            raise ValueError(f"Invalid writer Git blob: {path}")
        lf = raw.replace(b"\r\n", b"\n")
        if hashes[path] not in {hashlib.sha256(data).hexdigest() for data in (raw, lf, lf.replace(b"\n", b"\r\n"))}:
            raise ValueError(f"Writer SHA-256 differs from Git blob: {path}")
    return blobs


def manifest_for(settings, plan, configs, writer):
    if not isinstance(writer, dict):
        raise ValueError("Missing or invalid public writer provenance")
    build.validate_manifest(settings, writer)
    if writer["diagnostics"]["origins"]:
        raise ValueError("Public writer provenance cannot contain local import paths")
    if writer["git_commit"] != plan["git_commit"] or not integrity.strict_equal(writer["splits"], configs):
        raise ValueError("Writer provenance differs from approved plan")
    blobs = source_blobs(settings.root, writer["git_commit"], writer["source_files"])
    return dict(schema_version=3, profile=validator.PUBLIC_PROFILE, clean=True, source_blobs=blobs,
                plan=plan, writer=writer)


def batch_order(configs):
    return [f"{split}/batch_{i:05d}.pt" for split in build.SPLITS
            for i in range((configs[split]["galaxy_count"] + configs[split]["batch_size"] - 1)
                           // configs[split]["batch_size"])]


def check_ledger(ledger, digest, inputs, population, *, complete):
    validator.fields(ledger, "schema_version profile manifest_sha256 batches pending")
    validator.integer(ledger["schema_version"], "public ledger", 3, 3)
    if ledger["profile"] != validator.PUBLIC_PROFILE or ledger["manifest_sha256"] != digest:
        raise ValueError("Public ledger profile or manifest binding mismatch")
    entries, pending = ledger["batches"], ledger["pending"]
    order = batch_order(inputs["configs"])
    if not isinstance(entries, dict) or set(entries) != set(order[:len(entries)]):
        raise ValueError("Non-contiguous public ledger")
    if complete and (pending is not None or len(entries) != len(order)):
        raise ValueError("Incomplete public ledger")
    combined = entries.copy()
    if pending is not None:
        if len(entries) >= len(order):
            raise ValueError("Unexpected pending batch")
        combined[order[len(entries)]] = pending
    runs, records = set(), {}
    for key, entry in combined.items():
        validator.fields(entry, "record origin")
        origin = entry["origin"]
        validator.fields(origin, "kind run_id")
        if origin["kind"] != "generated":
            raise ValueError(f"Non-generated public origin: {key}")
        validator.hex_value(origin["run_id"], "generation run", 32)
        runs.add(origin["run_id"])
        records[key] = entry["record"]
    integrity.validate_quality_records(records, inputs["configs"], inputs["active"],
                                       population["canonical_size"], population["excluded_indices"], population)
    return sorted(runs)


def check_layout(root, files, configs, keys):
    audit._check_file_set(files, keys, configs)
    if any(name.startswith("_runs/run-") for name in files):
        raise ValueError("Unexpected legacy run file in public cache")
    for split, config in configs.items():
        audit._read_config(root, files, split, config)


def validate_public(root, inputs, files, population):
    ref = inputs["references"]
    cache = ref["cache"]
    plan = dict(ref, cache={k: v for k, v in cache.items() if k not in ("manifest_sha256", "ledger_sha256", "run_ids")})
    configs = inputs["configs"]
    manifest, ledger = inputs["cache"]["manifest"], inputs["cache"]["ledger"]
    settings = settings_for(root.parents[1], plan)
    expected = manifest_for(settings, plan, configs, manifest.get("writer"))
    if not integrity.strict_equal(manifest, expected):
        raise ValueError("Public manifest or writer provenance mismatch")
    runs = check_ledger(ledger, cache["manifest_sha256"], inputs, population, complete=True)
    if runs != cache["run_ids"]:
        raise ValueError("Public generation runs differ from reference")
    check_layout(root, files, configs, ledger["batches"])
    summary = dict(generated=dict(graphs=cache["graphs"], batches=cache["batches"], run_ids=runs))
    return ledger["batches"], {}, {}, {}, summary
