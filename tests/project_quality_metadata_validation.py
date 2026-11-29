"""Opt-in in-memory fit and numeric comparison on the audited production splits."""

import hashlib
import io
import json
from pathlib import Path

import numpy as np

from Source.DataHandler import DataHandler
from Source.DatasetQuality import (
    ExclusionRecord, filter_quality_splits, prepare_quality_metadata, train_indices_sha256,
    validate_exclusion_records, validate_quality_metadata,
)
from Source.DatasetSplits import load_dataset_splits
from Source.MetadataPreprocessing import load_metadata_preprocessing


def test_production_quality_metadata():
    root = Path(__file__).resolve().parents[1]
    cache = root / "Cache"
    canonical = cache / "splits"
    split = (canonical / "dataset_splits.npz").read_bytes()
    joblib = (canonical / "metadata_preprocessing.joblib").read_bytes()
    assert hashlib.sha256(split).hexdigest() == "bb5659dca33e18281273e19cf022a4434d155458d281aa1fd5c9a9de7c44c375"
    assert hashlib.sha256(joblib).hexdigest() == "d6e1ae4e4c2f4bd792b6500571f831f0a460734f94b387cc503c8212937935bd"
    original = load_dataset_splits(io.BytesIO(split), dataset_size=17736)
    previous = load_metadata_preprocessing(io.BytesIO(joblib))
    exclusions = (
        ExclusionRecord(12659, "train", 7634, 7, (32, 32, 32)),
        ExclusionRecord(11492, "train", 11863, 6, (32, 32, 32)),
        ExclusionRecord(15422, "validation", 1079, 8, (32, 32, 32)),
    )
    with DataHandler(root / "Galaxy") as handler:
        assert handler.size == 17736
        labels = handler.get_labels()
        records = validate_exclusion_records(
            original, labels, exclusions, read_image=lambda index: handler.selectByIndices([index])[0][0],
        )
        raw = handler.get_raw_metadata()
        handler.check_source_unchanged()

    intermediate = filter_quality_splits(original, labels, records)
    final, updated = prepare_quality_metadata(intermediate, original, labels, records, raw)
    train_hash = train_indices_sha256(final["train_indices"])
    validate_quality_metadata(final, original, labels, records, raw, updated, fitted_train_sha256=train_hash)
    print("Retained train index SHA-256:", train_hash)
    for name, amount in (("train", 12413), ("val", 2659), ("test", 2661)):
        assert final[f"{name}_indices"].shape == (amount,)
        np.testing.assert_array_equal(final[f"{name}_indices"], intermediate[f"{name}_indices"])
    np.testing.assert_array_equal(final["test_indices"], original["test_indices"])

    ledger = (cache / "graphs_v2/_runs/batches.json").read_bytes()
    assert hashlib.sha256(ledger).hexdigest() == "a930c69464b146fbcd8b8a8977a272648ccf44b7ea8b19f9ce49a15153f5d334"
    batches = json.loads(ledger)["batches"]
    assert set(batches) == {f"train/batch_{i:05d}.pt" for i in range(305)}
    for i in range(305):
        batch = batches[f"train/batch_{i:05d}.pt"]
        assert batch["graph_count"] == 25
        np.testing.assert_array_equal(final["train_indices"][i * 25:(i + 1) * 25], batch["indices"])
    np.testing.assert_array_equal(final["train_indices"][:7625], original["train_indices"][:7625])

    for name, key, attr in (("median", "imputer", "statistics_"), ("mean", "scaler", "mean_"),
                            ("scale", "scaler", "scale_")):
        before = getattr(previous[key], attr).astype(np.float64)
        after = getattr(updated[key], attr).astype(np.float64)
        print(name, "old", before.tolist(), "new", after.tolist(), "abs", np.abs(before - after).tolist())
    for name, before, after in (
        ("train", intermediate["train_metadata"], final["train_metadata"]),
        ("validation", intermediate["val_metadata"], final["val_metadata"]),
        ("test", intermediate["test_metadata"], final["test_metadata"]),
        ("migration", original["train_metadata"][:7625], final["train_metadata"][:7625]),
    ):
        changed = before != after
        delta = np.abs(before.astype(np.float64) - after)
        print(name, "changed", changed.sum(axis=0).tolist(), "rows", changed.any(axis=1).sum(),
              "mean", delta.mean(axis=0).tolist(), "max", delta.max(axis=0).tolist())
