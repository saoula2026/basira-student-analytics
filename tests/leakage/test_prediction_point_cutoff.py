from __future__ import annotations

import pytest

from basira.data.schema import UCI697_FEATURES
from basira.features.prediction_point import assert_prediction_point_cutoff


def test_injected_second_semester_column_is_rejected() -> None:
    columns = [c for c in UCI697_FEATURES if "2nd sem" not in c] + [
        "Curricular units 2nd sem (grade)"
    ]
    with pytest.raises(ValueError, match="2nd sem"):
        assert_prediction_point_cutoff(columns)
