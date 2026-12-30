#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Select a Python interpreter with numpy/scipy/pytest without hardcoding host paths
if [ -n "${PYTHON:-}" ]; then
    PY_CMD=("$PYTHON")
elif python3 -c "import numpy, scipy, pytest" 2>/dev/null; then
    PY_CMD=(python3)
elif command -v uv >/dev/null 2>&1; then
    PY_CMD=(uv run --offline --python 3.12 --with "numpy<2" --with scipy --with pytest python)
else
    echo "FAIL: python3 lacks numpy/scipy/pytest and uv is unavailable; set PYTHON=/path/to/python" >&2
    exit 1
fi

echo "=== Gate 1/6: Verify pinned calibration input & manifest checksums (read-only) ==="
"${PY_CMD[@]}" scripts/generate_data.py --verify

echo "=== Gate 2/6: Assemble raw ARM64+NEON binary dist/ssj_arm64 & verify deterministic hash ==="
python3 silicon/build_ssj.py
"${PY_CMD[@]}" scripts/generate_data.py --verify-binary

echo "=== Gate 3/6: Compile matched Fair NEON-C & 1x4 C baselines (strict -O3 & -ffast-math) ==="
clang -O3 -mcpu=native -Wall -Wextra -o baselines/c/ssj_c baselines/c/ssj_c.c -lm
clang -O3 -mcpu=native -ffast-math -Wall -Wextra -o baselines/c/ssj_c_fast baselines/c/ssj_c.c -lm
clang -O3 -mcpu=native -Wall -Wextra -o baselines/c/ssj_c_simd baselines/c/ssj_c_simd.c -lm
clang -O3 -mcpu=native -ffast-math -Wall -Wextra -o baselines/c/ssj_c_simd_fast baselines/c/ssj_c_simd.c -lm

echo "=== Gate 4/6: Binary hygiene, codesign, NEON opcodes, full-disasm & leak scan ==="
PYTHONPATH="$ROOT" "${PY_CMD[@]}" -m pytest -q tests/test_binary_hygiene.py

echo "=== Gate 5/6: Parity Class A, full-horizon Walras, brute-force SSJ, safety guards & live Fair-C receipt ==="
PYTHONPATH="$ROOT" "${PY_CMD[@]}" -m pytest -q tests/test_parity.py
"${PY_CMD[@]}" scripts/benchmark.py --quick-fair-c

echo "=== Gate 6/6: Local CI cost guard (zero billable GitHub Actions) ==="
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows present (local CI policy violated)" >&2
    exit 1
fi
if [ -x "$HOME/dotfiles/bin/gh-actions-cost-guard" ]; then
    "$HOME/dotfiles/bin/gh-actions-cost-guard" .
else
    echo "BILLABLE: none (.github/workflows absent)"
fi

echo "=== ALL 6 GATES PASSED ==="
