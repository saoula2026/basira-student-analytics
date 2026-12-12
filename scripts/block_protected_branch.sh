#!/usr/bin/env bash
# Block direct commits on protected branches (used by pre-commit).
set -euo pipefail

branch="$(git rev-parse --abbrev-ref HEAD)"
case "$branch" in
  main|develop)
    echo "Direct commits to '$branch' are forbidden. Use a feature/exp release branch." >&2
    exit 1
    ;;
esac
