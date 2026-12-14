from __future__ import annotations

import numpy as np

from basira.evaluation.costs import cost_per_1000, cost_table

Y = np.array([0, 0, 1, 1])
P = np.array([0, 1, 0, 1])  # 1 false positive, 1 false negative


def test_cost_ratios() -> None:
    assert cost_per_1000(Y, P, fn_fp_ratio=1) == 500.0
    assert cost_per_1000(Y, P, fn_fp_ratio=9) == 2500.0
    assert cost_table(Y, P) == {1: 500.0, 3: 1000.0, 5: 1500.0, 10: 2750.0}
