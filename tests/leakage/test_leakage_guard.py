"""Leakage guard: preprocessing statistics must come from training data only."""

from __future__ import annotations


class MeanImputer:
    """Tiny stand-in for a fitted transformer (no ML dependency in Phase 0)."""

    def fit(self, values: list[float | None]) -> MeanImputer:
        present = [value for value in values if value is not None]
        self.mean_ = sum(present) / len(present)
        return self

    def transform(self, values: list[float | None]) -> list[float]:
        return [self.mean_ if value is None else value for value in values]


def test_fit_uses_train_statistics_only() -> None:
    train = [1.0, 2.0, 3.0, None]
    validation = [100.0, None]

    imputer = MeanImputer().fit(train)
    transformed = imputer.transform(validation)

    assert imputer.mean_ == 2.0
    assert transformed == [100.0, 2.0]


def test_validation_values_do_not_change_fitted_state() -> None:
    imputer = MeanImputer().fit([1.0, 3.0])
    before = imputer.mean_

    imputer.transform([1_000_000.0])

    assert imputer.mean_ == before
