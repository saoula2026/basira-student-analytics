from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd
import pytest

from basira.data.loaders import frame_hash, load_uci697_dropout, sample_hash
from basira.data.schema import UCI697_FEATURES


def write_csv(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "data.csv"
    path.write_text(body, encoding="utf-8")
    return path


def test_loader_binary_target_and_normalized_columns(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        "\ufeffAge;Debtor;Target\n20;0;Dropout\n21;1;Enrolled\n19;0;Graduate\n22;1;Dropout\n",
    )

    features, target = load_uci697_dropout(path)

    assert list(features.columns) == ["Age", "Debtor"]
    assert len(features) == len(target) == 3
    assert list(target) == [1, 0, 1]
    assert target.name == "dropout"
    assert target.dtype == "int8"


def test_loader_strips_header_whitespace(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "Age\t;Target\n20;Graduate\n")

    features, _ = load_uci697_dropout(path)

    assert list(features.columns) == ["Age"]


def test_loader_rejects_unknown_labels(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "Age;Target\n20;Withdrawn\n")

    with pytest.raises(ValueError, match="unknown target labels"):
        load_uci697_dropout(path)


def test_loader_requires_target_column(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "Age;Debtor\n20;0\n")

    with pytest.raises(ValueError, match="missing target column"):
        load_uci697_dropout(path)


def test_loader_requires_existing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="UCI #697 CSV not found"):
        load_uci697_dropout(tmp_path / "absent.csv")


def test_read_uci697_keeps_all_classes_and_normalizes_columns(tmp_path: Path) -> None:
    from basira.data.loaders import read_uci697

    path = write_csv(
        tmp_path,
        "\ufeffAge\t;Target\n20;Dropout\n21;Enrolled\n19;Graduate\n",
    )

    frame = read_uci697(path)

    assert list(frame.columns) == ["Age", "Target"]
    assert len(frame) == 3
    assert set(frame["Target"]) == {"Dropout", "Enrolled", "Graduate"}


def test_loader_is_leakage_safe_and_preserves_feature_values(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        "Age;Debtor;Target\n20;0;Dropout\n21;1;Enrolled\n19;0;Graduate\n22;1;Dropout\n",
    )

    features, target = load_uci697_dropout(path)

    assert "Target" not in features.columns
    assert features["Age"].tolist() == [20, 19, 22]
    assert features["Debtor"].tolist() == [0, 0, 1]
    assert target.tolist() == [1, 0, 1]


def test_sample_hash_is_fixed_for_known_input(tmp_path: Path) -> None:
    path = write_csv(
        tmp_path,
        "Age;Debtor;Target\n20;0;Dropout\n21;1;Enrolled\n19;0;Graduate\n22;1;Dropout\n",
    )
    features, target = load_uci697_dropout(path)
    expected_payload = b"Age,Debtor,dropout\n20,0,1\n19,0,0\n22,1,1\n"

    assert sample_hash(features, target) == hashlib.sha256(expected_payload).hexdigest()


def test_loader_is_deterministic(tmp_path: Path) -> None:
    path = write_csv(tmp_path, "Age;Target\n20;Dropout\n19;Graduate\n")

    first = load_uci697_dropout(path)
    second = load_uci697_dropout(path)

    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_series_equal(first[1], second[1])
    assert sample_hash(*first) == sample_hash(*second)


def test_frame_hash_changes_with_content() -> None:
    first = pd.DataFrame({"a": [1, 2]})
    second = pd.DataFrame({"a": [1, 3]})

    assert frame_hash(first) != frame_hash(second)


def test_loader_apply_cutoff_excludes_second_semester_features(tmp_path: Path) -> None:
    header = ";".join((*UCI697_FEATURES, "Target"))
    rows = [";".join(["0"] * len(UCI697_FEATURES) + [label]) for label in ("Dropout", "Graduate")]
    path = write_csv(tmp_path, "\n".join([header, *rows]) + "\n")

    default_features, _ = load_uci697_dropout(path)
    cutoff_features, _ = load_uci697_dropout(path, apply_cutoff=True)

    expected = [column for column in UCI697_FEATURES if "2nd sem" not in column]
    assert len(default_features.columns) == len(UCI697_FEATURES) == 36
    assert len(cutoff_features.columns) == 30
    assert list(cutoff_features.columns) == expected
    assert not any("2nd sem" in column for column in cutoff_features.columns)
