# AP-Suliciu-SWE 3.1.0 | Core solver and cases

The solver is the byte-identical v3.0.0 file
(https://doi.org/10.5281/zenodo.25634565).
It runs only the proposed method. No plotting tools, other numerical solvers,
external reference data or network calls are needed. This package alone does
not regenerate comparison rankings, fine-grid reference errors or paper figures.

## Run

Use Python 3.11 with NumPy 2.4.6. Extract the ZIP without converting line endings.
From the extracted directory run one of these commands.

    python -m pip install -r requirements.txt
    python -I -B reproduce.py --tests-only
    python -I -B reproduce.py --case B05 B05b B08 B15 --output diagnostics
    python -I -B reproduce.py --output main_cases
    python -I -B reproduce.py --full --output sweeps

Use a new output path each time. On Windows, do not run the examples inside
the compressed-folder viewer. The full run includes extra grids and parameters.
All runs check the solver SHA-256 before executing tests. There is no input cache.
The output directory contains results.json and a compressed NumPy file per run.
Load with numpy.load(path, allow_pickle=False). Keys h and q (or qx, qy)
are terminal cell averages. Arrays are indexed x first. The basename matches
the id in results.json. The main sample has no numeric suffix.
Initial states and bed elevations are available from cases.make(code, N, n, end).
Every run uses g = 9.81 in SI units. See cases.SETTINGS for all default inputs.

## Case index

- B01 periodic wave, B02 high roughness wave, B03 lake at rest, B04 dry dam break.
- B05 wet rough slope and B05b dry variant (one numbered benchmark).
- B06 oscillating bowl and B07 diffusive front. Analytical depth is saved.
  B07 compares against the limiting equation, not the finite-friction PDE.
- B08 thin sheet, B09 two-sided dam break, B10 submerged step.
- B11 smooth stiffness sweep and B12 rectangular pulse (default X = 1).
- B13 asymmetric periodic wave, B14 lake with island, B15 diagonal slope.
- B16 wet radial and B17 dry radial spreading, B18 dam break around an island.
- B19 pulse over an elliptical mound, B20 closed V-shaped catchment.

Main samples use HR2 with Courant number 0.38. B09 uses whole-step certification.
B18 uses 13 consecutive 0.05 s advances. The full option adds HR1, grid, CFL,
roughness, energy-check and sharp-speed samples from the same solver. It excludes
external comparison methods, timing loops, stagewise clipping and ablation studies.
The configuration table in reproduce.sweeps gives the explicit choices.

## Similarity and wet fronts

B05, B05b and B15 each include a second solve with vertical scale 0.5 and
horizontal scale (n/0.2)^2 times 0.5^(4/3). The scaled_ fields are in the
new dimensional units. Check the steps and maximum absolute differences after
inverting the map. Reynolds numbers are terminal discharge magnitudes divided
by 1e-6 m^2/s, over positive-depth cells with equal weights. These transformed
runs test model similarity and do not validate the drag law at each cell.
B05b and B08 save the first reconstructed interior depth and bed traces.
Counts use two positive pre-truncation traces and a zero downstream trace
after hydrostatic truncation. No profiling or modification of solver state is used.

## Tests and scope

16 tests retain the original test bodies. One retains the HR2 assertions of
the original Barenblatt test. The comparison-only test is replaced by a
similarity regression test. These 18 core checks differ from the 18 historical
checks run separately during paper verification. The raw numerical solution is
never corrected by the driver. No general energy theorem for HR2 is assumed.
