#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
uv sync --frozen --all-extras --package prime-rl --package math-env-v1 --package math500-v1 --package aime24-v1 --package aime25-v1 --package minerva-v1 --package countdown-v1 "$@"
