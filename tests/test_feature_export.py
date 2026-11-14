import csv
import numpy as np

from Source.FeatureExtraction import (
    extract_galaxy_features, save_feature_vectors
)

def test_save_feature_vectors_overwrites_existing_file(tmp_path):

    path = tmp_path / "features.csv"
    old_data = np.array([[99.0, 99.0]])
    new_data = np.array([
        [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]
    ])

    with open(path, "w", newline="") as file:
        csv.writer(file).writerows(old_data)

    save_feature_vectors(new_data, path)
    result = np.loadtxt(path, delimiter=",")

    np.testing.assert_array_equal(result, new_data)

def test_export_galaxy_features(monkeypatch, tmp_path):
    from Source import FeatureExtraction

    images = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    labels = np.array([2, 3])

    calls = []

def fake_extract_galaxy_features(
    image, label, ascension, declination,
    scale, redshift, params, window_half_size
):

    calls.append(label)
    return np.array([label / 10.0, scale, redshift])

    monkeypatch.setattr(
        FeatureExtraction,
        "extract_galaxy_features",
        fake_extract_galaxy_features,
    )

    path = tmp_path / "galaxy_features.csv"

    export_galaxy_features(
        images=images,
        labels=labels,
        ascension=np.array([180.0, 90.0]),
        declination=np.array([0.0, 45.0]),
        scale=np.array([0.25, 0.5]),
        redshift=np.array([0.05, 0.1]),
        params={"N": 2},
        window_half_size=4,
        path=path,
    )
    result = np.loadtxt(path, delimiter=",")

    np.testing.assert_allclose(
        result, [[0.2, 0.25, 0.05], [0.3, 0.5, 0.1]]
    )

    assert calls == [2, 3]