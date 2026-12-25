"""reproduce.py -- One-command verification and reproduction driver for AP-Suliciu-SWE (v2.0.0).

Usage:
    python reproduce.py                      # Run 18 unit tests + all 20 1D/2D benchmarks + diagnostics and manuscript figures + consistency check
    python reproduce.py --tests-only         # Run only the 18 theorem/randomized verification tests (~4 s)
    python reproduce.py --verify-consistency # Verify metrics, generated TeX macros/tables, and figures (<1 s)
    python reproduce.py --refresh-tex        # Regenerate report/generated/*.tex from artifacts/paper_metrics.json (<1 s)
    python reproduce.py --save-reference     # Snapshot verified metrics & table SHA-256 hashes to artifacts/reference_manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSION = "v2.0.0"

GENERATED_TABLE_FILES = [
    "report/generated/convergence_table.tex",
    "report/generated/convergence_high_n_table.tex",
    "report/generated/convergence_2d_table.tex",
    "report/generated/barenblatt_conv_table.tex",
    "report/generated/x_regime_table.tex",
]

GENERATED_TEX_FILES = [
    "report/generated/paper_metrics.tex",
] + GENERATED_TABLE_FILES

FIGURE_PDF_FILES = [
    "report/figures/fig_design_regime_map.pdf",
    "report/figures/fig1_method_schematic.pdf",
    "report/figures/fig2_convergence_and_ap.pdf",
    "report/figures/fig3_1d_benchmarks.pdf",
    "report/figures/fig4_joint_stiff_wetdry.pdf",
    "report/figures/fig5_energy_and_work_precision.pdf",
    "report/figures/fig6_2d_ap_and_anisotropy.pdf",
    "report/figures/fig7_2d_island_and_elliptical.pdf",
]


def _sha256(path: Path) -> str:
    """Hash the generated TeX tables with LF endings as stored in Git."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def _run(cmd: list[str], label: str) -> None:
    print(f"\n[reproduce] === {label} ===")
    t0 = time.perf_counter()
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"
    res = subprocess.run(cmd, cwd=str(ROOT), env=env)
    if res.returncode != 0:
        raise SystemExit(f"[reproduce] FAILED ({label}) with exit code {res.returncode}")
    print(f"[reproduce] PASSED ({label}) in {time.perf_counter() - t0:.2f}s")


def _extract_key_metrics(metrics: dict) -> dict:
    b1d = metrics["bench_1d"]
    conv = metrics["convergence"]
    conv_hn = metrics["convergence_high_n"]["cases"]
    c2d = metrics["convergence_2d"]
    bm = metrics["ap_sweep"]["barenblatt_metrics"]
    ec = metrics["hr2_ec"]
    h5c = ec["h05_core"]
    fec = metrics["energy"]["flat_ec_audit"]
    sea = metrics["energy"]["steep_ec_audit"]
    shea = metrics["joint_stiff_wetdry"]["sheet_ec_audit"]
    b2d = metrics["bench_2d"]
    xreg = metrics["x_regime_and_thacker"]
    return {
        "rus_composite": b1d["rus_composite"],
        "aphll_composite": b1d["aphll_composite"],
        "mhll_composite": b1d["mhll_composite"],
        "hr1_composite": b1d["hr1_composite"],
        "hr2_composite": b1d["hr2_composite"],
        "h04_composite": b1d["h04_composite"],
        "h05_composite": b1d["h05_composite"],
        "hr2_wb": b1d["hr2_wb"],
        "hr2_cfl_retries": int(b1d["hr2_cfl_retries"]),
        "hr2_steps_total": int(b1d["step_counts"]["hr2"]),
        "h04_steps_total": int(b1d["step_counts"]["h04"]),
        "h05_steps_total": int(b1d["step_counts"]["h05"]),
        "conv_1d_hr2_h_finest_rate": conv["rates_hr2"][-1],
        "conv_1d_hr2_q_finest_rate": conv["rates_hr2_q"][-1],
        "one_d_ref_uncert": conv["ref_uncertainty"],
        "one_d_ref_uncert_q": conv["ref_uncertainty_q"],
        "conv_1d_n020_hr2_h_finest_rate": conv_hn["0.20"]["rates_hr2_h"][-1],
        "conv_1d_n020_nopart_h_finest_rate": conv_hn["0.20"]["rates_nopart_h"][-1],
        "conv_2d_hr2_h_finest_rate": c2d["rates_hr2"][-1],
        "two_d_ref_uncert": c2d["ref_uncertainty"],
        "two_d_ap_ref_uncert": b2d["ap2d_ref_uncert"],
        "two_d_ap_err_hr2": b2d["err_2d_ap_hr2"],
        "barenblatt_err_hr2": bm["err_hr2"],
        "barenblatt_err_rus": bm["err_rus"],
        "barenblatt_err_mhll": bm["err_mhll"],
        "hr2_ec_composite": ec["composite_error"],
        "hr2_ec_total_steps": int(sum(ec["n_steps_by_case"].values())),
        "hr2_ec_activations": int(ec["total_activations"]),
        "hr2_ec_strict_steps": int(ec["total_strict_steps"]),
        "hr2_ec_tol_steps": int(ec["total_tol_steps"]),
        "hr2_ec_uncertified_steps": int(ec["total_uncertified_steps"]),
        "h05_core_strict_steps": int(h5c["strict_steps"]),
        "h05_core_total_steps": int(h5c["total_steps"]),
        "h05_core_activations": int(h5c["activations"]),
        "flat_ec_h05_activations": int(fec["h05_ec_activations"]),
        "flat_ec_h05_steps": int(fec["h05_ec_n_steps"]),
        "flat_ec_h05_strict_steps": int(fec["h05_strict_steps"]),
        "flat_ec_h05_tol_steps": int(fec["h05_tol_steps"]),
        "flat_ec_h05_uncertified_steps": int(fec["h05_uncertified_steps"]),
        "steep_n0_hr2_ec_strict": int(sea["n0_hr2_ec_strict"]),
        "steep_n0_hr2_ec_steps": int(sea["n0_hr2_ec_steps"]),
        "steep_n05_hr2_ec_strict": int(sea["n05_hr2_ec_strict"]),
        "sheet_hr2_ec_strict": int(shea["hr2_ec_strict"]),
        "sheet_h05_strict": int(shea["h05_strict"]),
        "rot_aniso_96_iso": b2d["rot_e_aniso_iso"][-1],
        "rot_aniso_96_unc": b2d["rot_e_aniso_unc"][-1],
        "ellip_peak_ratio_005_to_250": b2d["ellip_peak_005"] / max(b2d["ellip_peak_250"], 1e-30),
        "ellip_ref_atten_250": b2d["ellip_ref_peak_250"] / max(b2d["ellip_peak_250"], 1e-30),
        "ellip_rel_h_005": b2d["ellip_rel_h_005"],
        "ellip_ref_uncert_005": b2d["ellip_ref_uncert_005"],
        "x_regime_orders": [row["emp_order"] for row in xreg["x_regime"]],
    }


def _parse_deterministic_macros(macro_path: Path) -> dict[str, str]:
    text = macro_path.read_text(encoding="utf-8")
    macros = {}
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("%"):
            continue
        # The exporter emits one complete definition per line. Capture the
        # final brace, not the first brace of a nested exponent or fraction.
        match = re.fullmatch(r"\s*\\newcommand\{\\([A-Za-z0-9]+)\}\{(.*)\}\s*", line)
        if match is None:
            raise ValueError(f"{macro_path}:{number}: invalid macro definition")
        name, value = match.groups()
        depth = 0
        for token in re.findall(r"\\.|[{}]", value):
            depth += (token == "{") - (token == "}")
            if depth < 0:
                break
        if depth or name in macros:
            raise ValueError(f"{macro_path}:{number}: unbalanced or duplicate {name}")
        macros[name] = value
    return {k: v for k, v in macros.items() if not k.endswith(("Ms", "Sec"))}


def _parse_latex_float(val: str) -> float | None:
    s = val.strip().replace(r"\%", "").replace(r"\times", "").replace(" ", "")
    m = re.fullmatch(r"([+-]?[0-9.]+)10\^\{([+-]?[0-9]+)\}", s)
    if m:
        return float(m.group(1)) * (10.0 ** int(m.group(2)))
    try:
        return float(s)
    except ValueError:
        return None


def save_reference_manifest() -> Path:
    metrics_path = ROOT / "artifacts" / "paper_metrics.json"
    if not metrics_path.is_file():
        raise SystemExit("[reproduce] Missing artifacts/paper_metrics.json; run experiments first.")
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    manifest = {
        "version": VERSION,
        "key_metrics": _extract_key_metrics(metrics),
        "generated_table_sha256": {
            rel: _sha256(ROOT / rel) for rel in GENERATED_TABLE_FILES if (ROOT / rel).is_file()
        },
        "deterministic_macros": _parse_deterministic_macros(ROOT / "report" / "generated" / "paper_metrics.tex"),
    }
    out = ROOT / "artifacts" / "reference_manifest.json"
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[reproduce] Saved reference manifest: {out.relative_to(ROOT).as_posix()}")
    return out


def verify_consistency() -> None:
    print("\n[reproduce] === Automated Output & Numerical Consistency Check ===")
    required = ["artifacts/paper_metrics.json"] + GENERATED_TEX_FILES + FIGURE_PDF_FILES
    missing = [rel for rel in required if not (ROOT / rel).is_file()]
    if missing:
        raise SystemExit(f"[reproduce] Missing required files: {missing}")

    defined_macros = _parse_deterministic_macros(ROOT / "report" / "generated" / "paper_metrics.tex")
    if len(defined_macros) < 100:
        raise SystemExit(f"[reproduce] Unexpectedly few macros in paper_metrics.tex: {len(defined_macros)}")

    metrics = json.loads((ROOT / "artifacts" / "paper_metrics.json").read_text(encoding="utf-8"))
    cur_keys = _extract_key_metrics(metrics)
    if (
        cur_keys["hr2_ec_strict_steps"] + cur_keys["hr2_ec_tol_steps"] + cur_keys["hr2_ec_uncertified_steps"]
        != cur_keys["hr2_ec_total_steps"]
    ):
        raise SystemExit("[reproduce] HR2-EC 1D suite step breakdown does not sum to total steps.")
    if (
        cur_keys["flat_ec_h05_strict_steps"] + cur_keys["flat_ec_h05_tol_steps"] + cur_keys["flat_ec_h05_uncertified_steps"]
        != cur_keys["flat_ec_h05_steps"]
    ):
        raise SystemExit("[reproduce] Flat-bed H05 EC step breakdown does not sum to total steps.")

    ref_path = ROOT / "artifacts" / "reference_manifest.json"
    if not ref_path.is_file():
        print("[reproduce] Note: artifacts/reference_manifest.json not found; structural checks PASSED.")
        return

    ref = json.loads(ref_path.read_text(encoding="utf-8"))
    ref_keys = ref["key_metrics"]
    mismatches: list[str] = []
    for k, expected_val in ref_keys.items():
        actual_val = cur_keys.get(k)
        if isinstance(expected_val, int):
            if actual_val != expected_val:
                mismatches.append(f"{k}: actual={actual_val} != ref={expected_val}")
        elif isinstance(expected_val, list):
            if not isinstance(actual_val, list) or len(actual_val) != len(expected_val):
                mismatches.append(f"{k}: length mismatch")
            else:
                for idx, (a, e) in enumerate(zip(actual_val, expected_val)):
                    if not math.isclose(a, e, rel_tol=1e-10, abs_tol=1e-13):
                        mismatches.append(f"{k}[{idx}]: actual={a} != ref={e}")
        else:
            if not math.isclose(float(actual_val), float(expected_val), rel_tol=1e-10, abs_tol=1e-13):
                mismatches.append(f"{k}: actual={actual_val} != ref={expected_val}")

    table_hash_diffs: list[str] = []
    for rel, ref_hash in ref.get("generated_table_sha256", {}).items():
        cur_hash = _sha256(ROOT / rel)
        if cur_hash != ref_hash:
            table_hash_diffs.append(f"{rel}: actual={cur_hash[:12]} != ref={ref_hash[:12]}")

    macro_diffs: list[str] = []
    ref_macros = ref.get("deterministic_macros", {})
    for name in sorted(defined_macros.keys() - ref_macros.keys()):
        macro_diffs.append(f"Unexpected deterministic macro: {name}")
    for name, ref_val in ref_macros.items():
        cur_val = defined_macros.get(name)
        if cur_val is None:
            macro_diffs.append(f"\\{name}: missing")
        elif cur_val != ref_val:
            v_cur, v_ref = _parse_latex_float(cur_val), _parse_latex_float(ref_val)
            if v_cur is not None and v_ref is not None and abs(v_ref) < 1e-12 and abs(v_cur) < 1e-12:
                continue
            macro_diffs.append(f"\\{name}: actual={cur_val!r} != ref={ref_val!r}")

    if mismatches:
        raise SystemExit("[reproduce] Numerical consistency MISMATCH:\n  " + "\n  ".join(mismatches))
    if table_hash_diffs:
        raise SystemExit("[reproduce] Generated LaTeX table SHA-256 MISMATCH:\n  " + "\n  ".join(table_hash_diffs))
    if macro_diffs:
        raise SystemExit("[reproduce] Deterministic LaTeX macro MISMATCH:\n  " + "\n  ".join(macro_diffs))

    print(
        f"[reproduce] CONSISTENCY PASSED: {len(GENERATED_TEX_FILES)} generated TeX files, "
        f"{len(FIGURE_PDF_FILES)} vector PDF files present, {len(ref_macros)} deterministic LaTeX macros, "
        f"{len(ref_keys)} reference metrics checked with the documented tolerances, and {len(ref.get('generated_table_sha256', {}))} LF-normalized table hashes verified."
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce all AP-Suliciu-SWE tests, benchmarks, tables, and figures.")
    parser.add_argument("--tests-only", action="store_true", help="Run only the 18 unit and randomized theorem tests (~4 s).")
    parser.add_argument("--verify-consistency", action="store_true", help="Verify generated tables, macros, figures, and reference metrics (<1 s).")
    parser.add_argument("--refresh-tex", action="store_true", help="Regenerate report/generated/*.tex from artifacts/paper_metrics.json (<1 s).")
    parser.add_argument("--save-reference", action="store_true", help="Save reference_manifest.json from current verified outputs.")
    args = parser.parse_args()

    py = sys.executable
    if args.save_reference:
        save_reference_manifest()
        return 0
    if args.refresh_tex:
        _run([py, "tools/run_paper_experiments.py", "--refresh-tex"], "Refresh LaTeX Macros and Tables")
        return 0
    if args.verify_consistency:
        verify_consistency()
        return 0

    t_all = time.perf_counter()
    _run([py, "-m", "unittest", "discover", "-s", "tests", "-v"], "1/5 Theorem & Randomized Verification Tests (18 tests)")
    if args.tests_only:
        return 0

    _run([py, "tools/run_paper_experiments.py"], "2/5 All 20 1D & 2D Benchmarks, Convergence Tables, and Macros")
    _run([py, "tools/plot_paper_figures.py"], "3/5 Data Figures (fig1..fig7 PDF + PNG)")
    _run([py, "tools/plot_design_regime_map.py"], "4/5 Stiffness Regime Bridge Figure (fig_design_regime_map)")
    verify_consistency()

    _run([py, "manuscript.py"], "Manuscript figures, tables and additional diagnostics")
    print(f"\n[reproduce] ALL 5 STAGES VERIFIED in {time.perf_counter() - t_all:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
