#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Gate 1/6: Verify published calibration data & manifest checksums ==="
python3 scripts/generate_data.py

echo "=== Gate 2/6: Assemble raw ARM64+NEON binary dist/ssj_arm64 (0 compiler, 0 libc) ==="
python3 silicon/build_ssj.py

echo "=== Gate 3/6: Compile matched C baseline (clang -O3 -mcpu=native) ==="
clang -O3 -mcpu=native -Wall -Wextra -o baselines/c/ssj_c baselines/c/ssj_c.c -lm

echo "=== Gate 4/6: Binary hygiene, codesign, NEON opcodes & leak scan ==="
PYTHONPATH="$ROOT" python3 -m pytest -q tests/test_binary_hygiene.py

echo "=== Gate 5/6: Parity Class A & economic identity verification ==="
PYTHONPATH="$ROOT" python3 -m pytest -q tests/test_parity.py

echo "=== Gate 6/6: Local CI cost guard (zero billable GitHub Actions) ==="
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" .
else
    if [ -d ".github/workflows" ]; then
        echo "FAIL: .github/workflows present" >&2
        exit 1
    fi
    echo "BILLABLE: none (.github/workflows absent)"
fi

echo "=== ALL 6 GATES PASSED ==="
