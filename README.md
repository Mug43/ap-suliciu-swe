# AP-Suliciu-SWE

This Python implementation accompanies *A Manning-Friction Relaxation Finite Volume Scheme for Shallow Water Equations with Topography: Wet–Dry Energy Estimates and Diffusive-Wave Limit* by Yining Bao.

The current working tree updates verification metadata and documentation for the archived v1.0.0 implementation. The numerical solver, benchmark definitions and time stepping are unchanged. For the historical release see [Zenodo v1.0.0](https://doi.org/10.5281/zenodo.25186481). To identify this revision, cite the Git commit. The release metadata files describe the original release.

## Run the checks

The reference environment was Windows with Python 3.11.9 and NumPy 2.4.6. Matplotlib is used for plots. In a fresh checkout, run

    python -m pip install -r requirements.txt
    python reproduce.py --tests-only
    python reproduce.py --verify-consistency

The first check runs 18 numerical tests. The second checks 51 reference entries, 224 deterministic LaTeX macros, five generated tables and the presence of eight diagnostic PDFs. The numerical tolerances remain 1e-10 relative and 1e-13 absolute for floating-point metrics. Integer counts are exact. The existing macro comparison treats two magnitudes below 1e-12 as machine-scale zeros. Table hashes normalize CRLF to LF. Nested braces in macro values are preserved.

## Reproduce numerical results

Use a fresh checkout for a cold run. The following command runs the tests, computes all 20 benchmarks, regenerates tables and diagnostic plots, and verifies the outputs.

    python reproduce.py > run.log 2>&1

To regenerate only the numerical fields and summaries, run

    python tools/run_paper_experiments.py > benchmarks.log 2>&1

The driver writes scalar results to artifacts/paper_metrics.json and compressed arrays to artifacts/paper_experiments.npz. Arrays and reference caches are generated locally. The committed metrics reflect the Windows reference run. Timings depend on the machine. The plotting scripts reproduce the original diagnostic panels. Figure layout, numbering and additional derived metrics in the paper may differ.

The command python reproduce.py --refresh-tex regenerates tables and macros from the bundled JSON without running the benchmarks. The maintenance option --save-reference **overwrites the reference manifest** and is unnecessary for reproduction.

## Interpretation

- The default HR2 scheme uses common wave speeds, complementary friction weights and a positivity limiter. The sharp-speed and optional low-order bypass variants are separate comparisons.
- In one dimension, inspect ec_uncertified_steps and ec_tol_steps when using entropy_cert=True. Variable beds can fail the whole-step energy check.
- For two-dimensional HR1, the fixed-grid vector friction limit assumes a wet transverse stencil and positive reconstructed depths. The HR2 energy and diffusion-limit results in two dimensions are numerical observations.
- Local AP-HLL uses a hydrostatic reconstruction and a full-step split Manning update. It does not implement the nonsplit discharge balance of Bulteau et al. (2023).
- Case 3 in eval/prepare.py restricts a 640-cell reference solution to 80 cells.

## License

[MIT](LICENSE)
