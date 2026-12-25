# AP-Suliciu-SWE 2.0.0

Reproduction software for *Coupling Manning Friction to Contact Waves in a Well-Balanced Shallow Water Scheme: Energy Stability and Diffusive-Wave Limit* by Yining Bao.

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

The driver writes scalar results to artifacts/paper_metrics.json and compressed arrays to artifacts/paper_experiments.npz. Arrays and reference caches are generated locally. The committed metrics reflect the Windows reference run. Timings depend on the machine. After a full run, regenerate the publication panels alone with python manuscript.py. See [the case map](CASES.md). The numerical implementation and benchmark driver are unchanged.

The command python reproduce.py --refresh-tex regenerates tables and macros from the bundled JSON without running the benchmarks. The maintenance option --save-reference **overwrites the reference manifest** and is unnecessary for reproduction.

## Interpretation

- The default HR2 scheme uses common wave speeds, complementary friction weights and a positivity limiter. The sharp-speed and optional low-order bypass variants are separate comparisons.
- In one dimension, inspect ec_uncertified_steps and ec_tol_steps when using entropy_cert=True. Variable beds can fail the whole-step energy check.
- For two-dimensional HR1, the fixed-grid vector friction limit assumes a wet transverse stencil and positive reconstructed depths. The HR2 energy and diffusion-limit results in two dimensions are numerical observations.
- Local AP-HLL uses a hydrostatic reconstruction and a full-step split Manning update. It does not implement the nonsplit discharge balance of Bulteau et al. (2023).
- Case 3 in eval/prepare.py restricts a 640-cell reference solution to 80 cells.

## License

[MIT](LICENSE)
