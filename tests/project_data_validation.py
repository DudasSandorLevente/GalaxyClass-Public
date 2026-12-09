"""Opt-in read-only validation of the canonical GalaxyClass split artifacts."""

import hashlib
import io
from pathlib import Path

import numpy as np

from source.DataHandler import DataHandler
from source.DatasetSplits import load_dataset_splits
from source.MetadataPreprocessing import load_metadata_preprocessing, transform_metadata


def test_canonical_artifacts():
    root = Path(__file__).resolve().parents[1]
    directory = root / "cache" / "splits"
    expected = {
        "dataset_splits.npz": "bb5659dca33e18281273e19cf022a4434d155458d281aa1fd5c9a9de7c44c375",
        "metadata_preprocessing.joblib": "d6e1ae4e4c2f4bd792b6500571f831f0a460734f94b387cc503c8212937935bd",
    }
    contents = {}
    for name, digest in expected.items():
        contents[name] = (directory / name).read_bytes()
        assert hashlib.sha256(contents[name]).hexdigest() == digest, name
    splits = load_dataset_splits(io.BytesIO(contents["dataset_splits.npz"]), dataset_size=17736)
    preprocessing = load_metadata_preprocessing(io.BytesIO(contents["metadata_preprocessing.joblib"]))
    with DataHandler(root / "galaxy") as handler:
        assert handler.size == 17736
        metadata = handler.get_raw_metadata()
    for split, count in (("train", 12415), ("val", 2660), ("test", 2661)):
        idx = splits[f"{split}_indices"]
        assert idx.size == count
        actual = transform_metadata(metadata[idx], preprocessing)
        assert actual.shape == (count, 4)
        assert actual.dtype == np.float32 and np.isfinite(actual).all()
        assert np.array_equal(actual, splits[f"{split}_metadata"]), split
