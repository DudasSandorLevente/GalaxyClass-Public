"""Opt-in read-only reference check for the three audited quality exclusions."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from source.DataHandler import DataHandler
from source.DatasetQuality import (
    ExclusionRecord, filter_quality_splits, validate_exclusion_records, validate_quality_splits,
)
from source.DatasetSplits import load_dataset_splits


def test_production_quality_references():
    root = Path(__file__).resolve().parents[1]
    cache = root / "cache"
    split_bytes = (cache / "splits/dataset_splits.npz").read_bytes()
    assert hashlib.sha256(split_bytes).hexdigest() == (
        "bb5659dca33e18281273e19cf022a4434d155458d281aa1fd5c9a9de7c44c375"
    )
    original = load_dataset_splits(io.BytesIO(split_bytes), dataset_size=17736)
    expected = (
        ExclusionRecord(12659, "train", 7634, 7, (32, 32, 32)),
        ExclusionRecord(11492, "train", 11863, 6, (32, 32, 32)),
        ExclusionRecord(15422, "validation", 1079, 8, (32, 32, 32)),
    )
    with DataHandler(root / "galaxy") as handler:
        assert handler.size == 17736
        labels = handler.get_labels()
        records = validate_exclusion_records(
            original, labels, expected, read_image=lambda index: handler.selectByIndices([index])[0][0],
        )
        handler.check_source_unchanged()
    assert records == expected
    filtered = filter_quality_splits(original, labels, records)
    validate_quality_splits(filtered, original, labels, records)
    active = []
    for split, before, after, removed in (
        ("train", 12415, 12413, [7634, 11863]),
        ("val", 2660, 2659, [1079]),
        ("test", 2661, 2661, []),
    ):
        indices = filtered[f"{split}_indices"]
        assert original[f"{split}_indices"].size == before and indices.size == after
        for kind in ("indices", "metadata"):
            key = f"{split}_{kind}"
            np.testing.assert_array_equal(filtered[key], np.delete(original[key], removed, axis=0))
        active.append(indices)
    excluded = [record.global_index for record in records]
    np.testing.assert_array_equal(np.sort(np.concatenate([*active, excluded])), np.arange(17736))

    ledger_bytes = (cache / "graphs_v2/_runs/batches.json").read_bytes()
    assert hashlib.sha256(ledger_bytes).hexdigest() == (
        "a930c69464b146fbcd8b8a8977a272648ccf44b7ea8b19f9ce49a15153f5d334"
    )
    batches = json.loads(ledger_bytes)["batches"]
    assert set(batches) == {f"train/batch_{i:05d}.pt" for i in range(305)}
    assert sum(batch["graph_count"] for batch in batches.values()) == 7625
    for i in range(305):
        indices = batches[f"train/batch_{i:05d}.pt"]["indices"]
        section = slice(i * 25, (i + 1) * 25)
        np.testing.assert_array_equal(filtered["train_indices"][section], indices)
    np.testing.assert_array_equal(filtered["train_indices"][:7625], original["train_indices"][:7625])
