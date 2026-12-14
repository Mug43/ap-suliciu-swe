# AP-Suliciu-SWE

Deterministic Python/NumPy implementation, theorem-verification suite, and complete 1D/2D benchmark & figure reproduction package accompanying:

> **Asymptotic-Preserving and 1D Flat-Bed Entropy-Certified Hydrostatic Reconstruction for Shallow Water Equations with Nonlinear Manning Friction**  
> Yining Bao (School of Hydraulic Engineering & Nanxun Innovation Institute, Zhejiang University of Water Resources and Electric Power)

## Core Solvers Implemented (`src/lib/swe_solver.py`)
- **1D `AP-Suliciu-HR1` / `HR2` / `HR2-EC` / `H05`** (`solve_1d_ap_suliciu`):
  - Cutoff-free division-free contact-wave Manning damping factor $\theta^* \in [0, 1]$ under a friction-independent hyperbolic CFL bound.
  - Face-first dual friction partition restoring $\mathcal{O}(\Delta x^2)$ accuracy at fixed $n > 0$ while preserving exact fixed-grid diffusive-wave AP convergence.
  - Strict-margin $\kappa$-Zalesak positivity limiting ($\kappa = 1 - 10^{-6}$) and CFL-certified two-stage SSP-RK2 with Stage-1 retry.
  - Optional adaptive stiff bypass (`stiff_bypass=True`, Remark 3.1 / Algorithm 1 Step 3) reducing interface flux evaluations by $75\%$ when $\max_{h>0}\gamma^{\mathrm{AP}} < 10^{-3}$.
  - 1D global full-step RK2 discrete entropy certification (`entropy_cert=True`) via 12-step scalar bisection, with optional sharp physical speed $a^{\mathrm{hi}}$ (`sharp_hi=True`, recommended 1D default **H05**).
- **2D Isotropic `AP-Suliciu-HR1` / `HR2`** (`solve_2d_ap_suliciu`):
  - Center-wet gated transverse water-surface slopes with isotropic 2D vector Manning coupling (`isotropic=True`; uncoupled-1D ablation `isotropic=False`), 5-point von Neumann wet-gated dual friction partition, datum-shifted bed $\tilde{b}=b-\min b$, and exact discrete $D_4$ symmetry.
- **Fair Baseline Comparators**:
  - 1D/2D first-order Audusse--Rusanov + split point-implicit Manning (`solve_1d_baseline_rusanov`, `solve_2d_baseline_rusanov`).
  - 1D first-order asymmetric viscous-corrected `AP--HLL` (`solve_1d_ap_hll`).
  - 1D/2D second-order Van Leer hydrostatic `MUSCL--HLL` + Strang-split exact division-free Manning ODE (`solve_1d_muscl_hll`, `solve_2d_muscl_hll`).

## Quick Start
Requires Python $\ge 3.10$ and only two external packages (`numpy`, `matplotlib`):

```bash
pip install -r requirements.txt
```

### 1. Fast Verification (~4 s, single CPU core)
Run all **18 deterministic and fixed-seed randomized theorem tests** and verify the bundled metrics, 224 LaTeX macros, 5 data tables, and 8 vector PDF figures:

```bash
python reproduce.py --tests-only
python reproduce.py --verify-consistency
```

### 2. Full End-to-End Reproduction from Scratch
Recomputes all 20 1D/2D benchmarks (including independent fine-grid $512^2$, $256^2$, and $200\times 100$ reference solutions), regenerates all LaTeX tables/macros and all 8 figures, and verifies exact numerical consistency against `artifacts/reference_manifest.json`:

```bash
python reproduce.py
```

*(Cold run without cached `.npz` references: ~6–7 min, peak RAM `< 500 MB`; warm cached run: ~90 s.)*

## Repository Structure
- `src/lib/swe_solver.py` — 1D/2D `AP-Suliciu` solvers and baseline comparators (`H00`, `AP--HLL`, `MUSCL--HLL`).
- `eval/prepare.py` — Core 1D benchmark specifications and independent Minmod HR--HLL fine-reference solver.
- `tests/test_swe_theorems.py` — 18 deterministic & fixed-seed randomized unit tests covering Lemma 4.1–Theorem 4.10 and Remark 3.1.
- `tools/run_paper_experiments.py` — Complete 20-benchmark driver and LaTeX macro/table exporter.
- `tools/plot_paper_figures.py` — Publication figure generator (`fig1_method_schematic` through `fig7_2d_island_and_elliptical`).
- `tools/plot_design_regime_map.py` — Physical control-volume & stiffness-regime bridge figure (`fig_design_regime_map`).
- `reproduce.py` — One-command test, benchmark, plotting, and consistency-verification driver.
- `artifacts/paper_metrics.json` & `artifacts/reference_manifest.json` — Verified machine-readable benchmark metrics and SHA-256 consistency manifest.
- `report/generated/*.tex` & `report/figures/*.pdf` — Pre-generated LaTeX macros/tables and vector figures matching the manuscript.

## Citation & Archiving
Machine-readable metadata is provided in `CITATION.cff` and `.zenodo.json`. Once archived via GitHub Release + Zenodo, please cite the assigned Zenodo DOI alongside the published article.

## License
Released under the [MIT License](LICENSE).
