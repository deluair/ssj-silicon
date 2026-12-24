"""Binary hygiene, security, provenance, and leak-prevention tests for ssj-silicon."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
import subprocess

ROOT = pathlib.Path(__file__).resolve().parent.parent
BIN_PATH = ROOT / "dist" / "ssj_arm64"
MANIFEST_PATH = ROOT / "data" / "manifest.json"
PRIVATE_PATH_RE = re.compile(r"/Users/[A-Za-z0-9_.-]+|/Volumes/[A-Za-z0-9_.-]+")

TEXT_EXTENSIONS = {".py", ".c", ".h", ".sh", ".md", ".json", ".txt", ".toml", ".yml", ".yaml"}


def test_binary_exists_and_size_budget() -> None:
    assert BIN_PATH.is_file(), f"Missing binary: {BIN_PATH}"
    size = BIN_PATH.stat().st_size
    assert 4096 < size <= 65536, f"Binary size {size} B outside (4096, 65536] budget"


def test_zero_undefined_symbols_and_dyld_libsystem_only() -> None:
    proc = subprocess.run(["nm", "-u", str(BIN_PATH)], check=False, capture_output=True, text=True)
    # nm -u on a zero-symbol raw Mach-O produces empty stdout
    assert proc.stdout.strip() == "", f"Unexpected undefined symbols:\n{proc.stdout}"

    # Verify otool -L lists only the dyld-mandated /usr/lib/libSystem.B.dylib load command
    otool = subprocess.check_output(["otool", "-L", str(BIN_PATH)], text=True)
    dylib_lines = [ln.strip() for ln in otool.splitlines()[1:] if ln.strip()]
    assert len(dylib_lines) == 1 and dylib_lines[0].startswith("/usr/lib/libSystem.B.dylib"), (
        f"Unexpected linked libraries:\n{otool}"
    )


def test_codesign_valid() -> None:
    proc = subprocess.run(["codesign", "-vvv", str(BIN_PATH)], check=False, capture_output=True, text=True)
    combined = proc.stdout + proc.stderr
    assert proc.returncode == 0 and "valid on disk" in combined, f"codesign failed:\n{combined}"


def test_neon_opcodes_and_full_disassembly_sp_xzr_audit() -> None:
    dis = subprocess.check_output(["otool", "-tvj", str(BIN_PATH)], text=True)
    lines = dis.splitlines()
    instr_lines = [ln for ln in lines if ln.startswith("00000001")]
    assert len(instr_lines) >= 200, f"Too few instructions: {len(instr_lines)}"

    # Verify genuine 128-bit NEON FP64 SIMD opcodes exist
    fmla_count = sum(1 for ln in instr_lines if "fmla.2d" in ln)
    neon_count = sum(1 for ln in instr_lines if (".2d" in ln or ".16b" in ln))
    assert fmla_count >= 16 and neon_count >= 50, (
        f"Expected >=16 fmla.2d and >=50 NEON vector ops, got fmla={fmla_count}, neon={neon_count}"
    )

    # Verify CNTVCT_EL0 / CNTFRQ_EL0 monotonic counter reads are emitted
    has_cntvct = any("CNTVCT_EL0" in ln or "cntvct_el0" in ln for ln in instr_lines)
    has_cntfrq = any("CNTFRQ_EL0" in ln or "cntfrq_el0" in ln for ln in instr_lines)
    assert has_cntvct and has_cntfrq, "Missing cntvct_el0 / cntfrq_el0 hardware counter instructions"

    # Scan ENTIRE disassembly:
    # 1. Zero `mov x*, xzr` or `mov w*, wzr` anywhere in the binary
    xzr_moves = [ln for ln in instr_lines if re.search(r"\bmov\s+[xw]\d+,\s*[xw]zr\b", ln)]
    assert not xzr_moves, f"Detected unexpected `mov *, xzr/wzr`:\n{xzr_moves}"

    # 2. Zero `mov x*, sp` in the entry prologue (first 64 instructions of _main)
    prologue_sp = [ln for ln in instr_lines[:64] if re.search(r"\bmov\s+x\d+,\s*sp\b", ln)]
    assert not prologue_sp, f"Detected forbidden `mov x*, sp` in entry prologue:\n{prologue_sp}"

    # 3. Across the ENTIRE disassembly, the only `mov x*, sp` instructions allowed are the
    #    two intentional ADD Xd, SP, #0 (opcode 0x910003e*) stack-buffer cursor setups in _print_f64_17
    all_sp_moves = [ln for ln in instr_lines if re.search(r"\bmov\s+x\d+,\s*sp\b", ln)]
    assert len(all_sp_moves) == 2 and all("\t910003e" in ln for ln in all_sp_moves), (
        f"Expected exactly 2 legitimate ADD #0 stack-buffer `mov x*, sp` instructions, got:\n{all_sp_moves}"
    )


def test_manifest_provenance_and_pinned_hashes() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    assert manifest["data_provenance"] == "ABRS_STYLE_THEORETICAL_SPECIALIZATION_NOT_RAW_MICRODATA"
    assert "10.3982/ECTA17434" in manifest["primary_citation"]["doi"]
    assert "abrs_table_b2_comparison" in manifest
    for entry in manifest["files"]:
        fpath = ROOT / entry["path"]
        assert fpath.is_file(), f"Missing manifest file: {fpath}"
        raw = fpath.read_bytes()
        assert len(raw) == entry["bytes"] and hashlib.sha256(raw).hexdigest() == entry["sha256"]

    bin_entry = manifest["binary_artifact"]
    bpath = ROOT / bin_entry["path"]
    assert bpath.is_file(), f"Missing pinned binary: {bpath}"
    braw = bpath.read_bytes()
    assert len(braw) == bin_entry["bytes"] and hashlib.sha256(braw).hexdigest() == bin_entry["sha256"]


def test_zero_github_workflows_and_zero_private_path_leaks() -> None:
    wf_dir = ROOT / ".github" / "workflows"
    assert not wf_dir.exists(), ".github/workflows must not exist (local CI policy)"

    leaks: list[str] = []
    for path in ROOT.rglob("*"):
        if not path.is_file():
            continue
        rel = path.relative_to(ROOT)
        if ".git" in rel.parts or "__pycache__" in rel.parts or ".pytest_cache" in rel.parts:
            continue
        if path.suffix.lower() not in TEXT_EXTENSIONS:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(text.splitlines(), 1):
            # Ignore this test file's own regex definition line
            if rel == pathlib.Path("tests/test_binary_hygiene.py") and "PRIVATE_PATH_RE" in line:
                continue
            if PRIVATE_PATH_RE.search(line):
                leaks.append(f"{rel}:{lineno}: {line.strip()}")
    assert not leaks, "Private host path leak(s) detected:\n" + "\n".join(leaks)
