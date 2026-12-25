# AP-Suliciu-SWE 3.0.0

Python and NumPy implementation of one- and two-dimensional well-balanced shallow water schemes with Manning friction.

The solver implements the method described in *Coupling Manning Friction to Contact Waves in a Well-Balanced Shallow Water Scheme: Energy Stability and Diffusive-Wave Limit* by Yining Bao. This release contains the solver only. It excludes comparison solvers, benchmark drivers, results and plotting tools.

## Quick start

With Python 3.11, run `python -m pip install -r requirements.txt` in the extracted directory. The following example checks a lake at rest over a smooth bed.

```python
import numpy as np
from swe_solver import solve_1d_ap_suliciu

dx = 1.0 / 64
x = (np.arange(64) + 0.5) * dx
bed = 0.2 * np.sin(2 * np.pi * x)
h = 1.0 - bed
result = solve_1d_ap_suliciu(h.copy(), np.zeros_like(h), bed, dx, 0.1,
                             manning_n=0.03, bc="reflective", order=2)
np.testing.assert_allclose(result["h"], h, atol=1e-12, rtol=0)
```

## Scope

Use `order=1` for HR1 and `order=2` for HR2. In one dimension, `entropy_cert=True` enables the HR2-EC check. Inspect `ec_uncertified_steps` and `ec_tol_steps` because the whole-step check can fail on variable beds.

For two dimensions, call `solve_2d_ap_suliciu(h0, qx0, qy0, b, dx, dy, T, manning_n)`. The HR1 fixed-grid vector friction limit assumes a wet transverse stencil and positive reconstructed depths. The two-dimensional HR2 energy and diffusion-limit results are numerical observations.

MIT license. See [LICENSE](LICENSE) and [citation metadata](CITATION.cff).
