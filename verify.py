"""Small closed-domain checks. Run with python verify.py."""
import numpy as np
from swe_solver import solve_1d_ap_suliciu, solve_2d_ap_suliciu


def check():
    bed = np.array([0., 0.25, 0.5, 1., 1.25, 1., 0., 0.])
    h = np.maximum(1. - bed, 0.)
    q = np.zeros_like(h)

    def grid(a):
        return np.tile(a[:, None], (1, 6))

    for order in (1, 2):
        line = solve_1d_ap_suliciu(h, q, bed, 0.1, 0.03, 0.04, "reflective", order=order)
        rect = solve_2d_ap_suliciu(grid(h), grid(q), grid(q), grid(bed),
                                   0.1, 0.15, 0.03, 0.04, order=order)
        for result, depth in [(line, h), (rect, grid(h))]:
            np.testing.assert_allclose(result["h"], depth, rtol=0, atol=1e-13)
            for key in ("q", "qx", "qy"):
                if key in result:
                    np.testing.assert_allclose(result[key], 0., rtol=0, atol=1e-13)
        front = np.repeat([0.05, 0.0], 16)
        zero = np.zeros_like(front)
        result = solve_1d_ap_suliciu(front, zero, zero, 0.1, 0.1, 0.5,
                                     "reflective", order=order)
        np.testing.assert_allclose(result["h"].sum(), front.sum(), rtol=0, atol=1e-13)
        if result["min_h_ever"] < 0 or not np.isfinite(result["q"]).all():
            raise AssertionError("Invalid wetting front")
    print("OK: lake at rest in 1D and 2D, mass and wetting in 1D (HR1 and HR2)")


if __name__ == "__main__":
    check()
