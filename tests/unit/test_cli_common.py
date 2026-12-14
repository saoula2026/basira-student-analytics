from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from basira.cli_common import (
    build_standard_parser,
    config_hash,
    load_yaml_config,
    markdown_table,
    resolve_path,
    resolve_standard_paths,
    write_json,
)
from basira.config import ROOT


def test_resolve_path_anchors_relative_paths_at_root(tmp_path: Path) -> None:
    assert resolve_path("experiments/configs/x.yaml") == ROOT / "experiments/configs/x.yaml"
    absolute = tmp_path / "x.yaml"
    assert resolve_path(absolute) == absolute
    assert resolve_path(str(absolute)) == absolute


def test_load_yaml_config_requires_a_mapping(tmp_path: Path) -> None:
    good = tmp_path / "config.yaml"
    good.write_text("seed: 42\n", encoding="utf-8")
    assert load_yaml_config(good) == {"seed": 42}

    bad = tmp_path / "bad.yaml"
    bad.write_text("- just\n- a\n- list\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_yaml_config(bad)


def test_config_hash_is_stable_and_order_insensitive() -> None:
    first = {"b": 2, "a": [1, 2]}
    second = {"a": [1, 2], "b": 2}
    assert config_hash(first) == config_hash(second)
    assert config_hash(first) != config_hash({"a": [1, 2], "b": 3})


def test_standard_parser_defaults_and_overrides() -> None:
    parser = build_standard_parser("demo", default_config="experiments/configs/demo.yaml")
    args = parser.parse_args([])
    assert args.config == "experiments/configs/demo.yaml"
    assert args.data is None and args.phase2_run is None and args.out_dir is None

    overridden = parser.parse_args(
        ["--config", "other.yaml", "--data", "d.csv", "--phase2-run", "runs/x", "--out-dir", "out"]
    )
    assert overridden.config == "other.yaml"
    assert overridden.data == "d.csv"
    assert overridden.phase2_run == "runs/x"
    assert overridden.out_dir == "out"


def test_standard_parser_can_omit_optional_arguments() -> None:
    parser = build_standard_parser(
        "demo",
        default_config="c.yaml",
        include_data=False,
        include_phase2_run=False,
    )
    args = parser.parse_args([])
    assert not hasattr(args, "data")
    assert not hasattr(args, "phase2_run")
    assert hasattr(args, "out_dir")


def _write_config(tmp_path: Path, payload: dict) -> Path:
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_resolve_standard_paths_applies_config_and_defaults(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "experiment_id": "demo_v1",
            "seed": 42,
            "data_path": str(tmp_path / "data.csv"),
            "phase2_run": str(tmp_path / "phase2"),
        },
    )
    parser = build_standard_parser("demo", default_config=str(config_path))
    paths = resolve_standard_paths(
        parser.parse_args([]), require_data=True, require_phase2_run=True
    )
    assert paths.config["experiment_id"] == "demo_v1"
    assert paths.data_path == tmp_path / "data.csv"
    assert paths.phase2_run_dir == tmp_path / "phase2"
    assert paths.out_dir == ROOT / "experiments" / "runs" / "demo_v1-seed42"


def test_resolve_standard_paths_cli_overrides_win(tmp_path: Path) -> None:
    config_path = _write_config(
        tmp_path,
        {
            "experiment_id": "demo_v1",
            "seed": 7,
            "data_path": str(tmp_path / "data.csv"),
            "phase2_run": str(tmp_path / "phase2"),
        },
    )
    parser = build_standard_parser("demo", default_config=str(config_path))
    args = parser.parse_args(
        ["--data", str(tmp_path / "other.csv"), "--out-dir", str(tmp_path / "out")]
    )
    paths = resolve_standard_paths(args, require_data=True, require_phase2_run=True)
    assert paths.data_path == tmp_path / "other.csv"
    assert paths.out_dir == tmp_path / "out"


def test_resolve_standard_paths_requires_declared_inputs(tmp_path: Path) -> None:
    config_path = _write_config(tmp_path, {"experiment_id": "demo_v1", "seed": 42})
    parser = build_standard_parser("demo", default_config=str(config_path))
    with pytest.raises(ValueError, match="data_path"):
        resolve_standard_paths(parser.parse_args([]), require_data=True)
    with pytest.raises(ValueError, match="phase2_run"):
        resolve_standard_paths(parser.parse_args([]), require_data=False, require_phase2_run=True)


def test_write_json_creates_parent_directories(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "results.json"
    write_json(target, {"seed": 42, "values": [1, 2]})
    assert target.is_file()
    assert yaml.safe_load(target.read_text(encoding="utf-8")) is not None  # JSON parses as YAML


def test_markdown_table_renders_header_separator_and_rows() -> None:
    lines = markdown_table(
        ["Model", "Macro-F1"],
        [["LogReg", "0.893"], ["RF", "0.890"]],
    )
    assert lines == [
        "| Model | Macro-F1 |",
        "|---|---|",
        "| LogReg | 0.893 |",
        "| RF | 0.890 |",
    ]
