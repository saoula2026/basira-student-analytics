"""Stage F protocol: OULAD dictionary coverage and mapping confidence grades."""

from __future__ import annotations

import pytest

pytest.importorskip("sklearn")

from basira.data.oulad import OULAD_FEATURES
from basira.data.transfer_protocol import (
    MAPPING_CONFIDENCE,
    dictionary_table,
    harmonized_mapping_table,
)


def test_dictionary_covers_every_model_feature() -> None:
    table = dictionary_table()
    documented = set(table["field"].astype(str))
    assert documented >= set(OULAD_FEATURES)


def test_every_harmonized_feature_has_a_confidence_grade() -> None:
    table = harmonized_mapping_table()
    assert set(table["harmonized_feature"]) == set(MAPPING_CONFIDENCE)
    assert set(table["confidence"]) <= {"high", "medium", "low"}
    for column in ("uci_source", "oulad_source", "limitation"):
        assert column in table.columns
        assert table[column].astype(str).str.len().min() > 0


def test_low_confidence_mappings_carry_limitations() -> None:
    table = harmonized_mapping_table()
    low = table[table["confidence"] == "low"]
    assert not low.empty
    assert low["limitation"].astype(str).str.len().min() > 20


def test_dictionary_states_cutoff_rule() -> None:
    table = dictionary_table()
    assert table["cutoff_rule"].astype(str).str.contains("50%").any()
