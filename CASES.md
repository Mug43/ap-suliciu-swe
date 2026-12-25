# From the manuscript to the code

Run **python reproduce.py** in a fresh extraction with Python 3.11, NumPy 2.4.6 and Matplotlib 3.11.2 to use the reference environment. Generated reference grids are cached. A new extraction avoids reusing them. The verification command alone checks existing outputs.

## Method

In src/lib/swe_solver.py, ap_suliciu_flux_1d evaluates the reconstructed contact state and face friction. solve_1d_ap_suliciu selects HR1 or HR2 with order=1 or 2. The HR2 Euler stage applies reconstruction, the cell friction complement and mass limiting. The time integrator handles retries and the optional entropy_cert check. sharp_hi is a comparison variant. The directional 2D flux, Euler stage and solve_2d_ap_suliciu implement the transverse coupling. The same module provides the Rusanov, MUSCL–HLL and local AP-HLL comparisons. See tests/test_swe_theorems.py for invariant and limiting-case checks.

## Case index

The base configurations come from eval/prepare.py (build_case_specs). The named routines below are in tools/run_paper_experiments.py. The 20 cases include refinements and parameter sweeps. They do not correspond one-to-one to the 18 unit tests.

| Appendix A | Configuration | Driver or base case |
|---|---|---|
| B01 | Periodic wave | smooth_topo, run_convergence_study |
| B02 | High roughness | run_high_friction_convergence_study |
| B03 | Lake at rest | lake_at_rest |
| B04 | Dam break | dambreak_dry, run_energy_and_steep_step_test |
| B05 | Rough slope | ap_diffusive, run_work_precision_study, run_ap_epsilon_sweep_and_barenblatt |
| B06 | Parabolic bowl | thacker_bowl, run_x_regime_and_thacker_refinement |
| B07 | Self-similar front | run_ap_epsilon_sweep_and_barenblatt |
| B08 | Thin sheet | run_realistic_sheet_and_joint_tests |
| B09 | Two-sided dam | run_energy_and_steep_step_test |
| B10 | Submerged step | run_energy_and_steep_step_test, manuscript.py |
| B11 | Smooth stiffness sweep | run_x_regime_and_thacker_refinement |
| B12 | Pulse stiffness sweep | run_x_regime_and_thacker_refinement |
| B13 | Asymmetric periodic wave | run_2d_convergence_study |
| B14 | Lake with island | run_2d_benchmarks |
| B15 | Diagonal flow | run_2d_benchmarks |
| B16 | Wet radial spreading | run_2d_benchmarks |
| B17 | Dry radial spreading | run_realistic_sheet_and_joint_tests |
| B18 | Island dam break | run_2d_benchmarks |
| B19 | Elliptical mound | run_2d_benchmarks |
| B20 | V-shaped catchment | run_2d_benchmarks |

## Outputs

- artifacts/paper_metrics.json and paper_experiments.npz contain scalar summaries and fields. The reference manifest checks a numerical subset. Runtime measurements depend on the host.
- report/generated contains five numerical tables and the base macros. The journal version changes table typography. The cost table uses the error and evaluation-count rows in artifacts/manuscript/cost_rows.tex.
- artifacts/manuscript/metrics.tex adds worst-decile errors, gains, the steep step, a dry-face counterexample and a round-off example. presentation.tex supplies display precision. Round-off signs can vary across platforms.
- artifacts/manuscript/figures contains 17 journal PDFs and the TikZ stencil source. render_detail.py replaces three panels from render_panels.py and adds the separate energy diagnostic. The eight earlier diagnostic plots under report/figures are retained for comparison.
- Numerical checks exercise particular states and grids. They do not constitute a proof of stability or convergence.
