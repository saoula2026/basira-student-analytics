from __future__ import annotations

from pathlib import Path

import pytest

from basira.data.loaders import load_uci697_dropout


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
