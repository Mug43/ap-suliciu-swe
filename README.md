# Hydrostatic Suliciu solvers with Manning friction

This standalone Python module contains the 1D and 2D numerical kernels. The public entry points are `solve_1d_ap_suliciu` and `solve_2d_ap_suliciu`. The algorithm is unchanged from [the numerical study](https://github.com/Mug43/ap-suliciu-swe/tree/7018e76e05c02e4f95c9386aa35cf302aa9bfaf5). That snapshot includes the separate benchmarks, data and comparison schemes.

## Run the checks

Use an environment with Python and NumPy. The checks were run on Windows with Python 3.11.9 and NumPy 2.4.6.

    python -m pip install numpy==2.4.6
    python verify.py

The example checks stationary water over an emergent bed in both dimensions and a dam break onto a dry bed in one dimension. It also shows how to access the returned depth and discharge arrays.

## Inputs and scope

Use float64 arrays of cell averages. Supply depth (m), unit discharge (m²/s) in each direction and bed elevation (m), all of the same shape. Use (nx, ny) in 2D, with x on axis 0 and y on axis 1. Set discharge to zero on dry cells. Give positive uniform mesh widths (m), end time (s), a nonnegative constant Manning coefficient (s m^(-1/3)) and a boundary condition (reflective, periodic or transmissive). Use order=1 for HR1 or order=2 for the limited two-stage scheme. The paper's standard runs use cfl=0.38 and default wave speeds. Set entropy_cert=True only for the optional 1D energy check and inspect ec_uncertified_steps. It can be nonzero over steps in the bed. The two-stage scheme does not have a general fully discrete energy guarantee on variable beds. Verification here is a smoke test. Use the linked numerical study for the full experiments.

MIT license, see LICENSE.
