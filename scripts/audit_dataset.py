#!/usr/bin/env python3
"""Generate a descriptive audit JSON for the UCI #697 raw CSV."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from basira.data.audit import audit_frame
from basira.data.loaders import read_uci697

ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Path to the raw data.csv")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON path")
    args = parser.parse_args()

    try:
        frame = read_uci697(args.raw)
    except (FileNotFoundError, ValueError) as exc:
        print(f"audit failed: {exc}", file=sys.stderr)
        return 1

    payload = {
        "dataset": {
            "name": "UCI #697 Predict Students' Dropout and Academic Success",
            "doi": "10.24432/C5MC89",
            "license": "CC BY 4.0",
            "source_url": "https://archive.ics.uci.edu/dataset/697",
            "raw_file": str(args.raw),
            "sha256": sha256(args.raw),
            "generated_at_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
        "audit": audit_frame(frame),
        "timing_note": (
            "Columns starting with 'Curricular units' are measured during the 1st/2nd "
            "semester. Results using them are not enrollment-time predictions; report the "
            "prediction point explicitly."
        ),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.out} ({payload['audit']['n_rows']} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
