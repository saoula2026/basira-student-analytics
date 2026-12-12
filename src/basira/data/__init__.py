"""Typed dataset loaders.

Phase 1 uses the UCI #697 dataset (CC BY 4.0). Loading only; cleaning and
preprocessing belong to later stages and must stay leakage-safe.
"""

from basira.data.loaders import load_uci697_dropout

__all__ = ["load_uci697_dropout"]
