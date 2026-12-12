#!/usr/bin/env python3
"""Minimal reproducibility smoke check: seeds and deterministic RNG."""

from __future__ import annotations

import random
import sys

from basira.config import RANDOM_STATE, SEED


def main() -> int:
    if SEED != 42:
        print(f"REPRO CHECK FAILED: expected SEED=42, got {SEED}")
        return 1
    if RANDOM_STATE != SEED:
        print("REPRO CHECK FAILED: RANDOM_STATE must equal SEED")
        return 1

    def draw() -> list[float]:
        rng = random.Random(SEED)
        return [round(rng.random(), 12) for _ in range(5)]

    if draw() != draw():
        print("REPRO CHECK FAILED: RNG output is not deterministic for a fixed seed")
        return 1

    print("REPRO CHECK PASSED (seed=42, deterministic RNG)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
