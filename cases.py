"""SI initial data and numerical settings for Appendix A. Arrays are x-first."""
from dataclasses import dataclass, replace
from math import pi, sqrt
import numpy as np
from swe_solver import solve_1d_ap_suliciu, solve_2d_ap_suliciu

G = 9.81
R, P, T = "reflective", "periodic", "transmissive"
# Horizontal cell count, Manning n, physical duration, boundary condition.
SETTINGS = {
    "B01": (80, .03, .5, P),
    "B02": (80, .2, .5, P),
    "B03": (100, .08, 1., R),
    "B04": (120, .05, .8, R),
    "B05": (80, 2.5, 8., T),
    "B05b": (80, 2.5, 6., T),
    "B06": (100, 0., pi / (sqrt(G) / 2), R),
    "B07": (100, 5., 5., R),
    "B08": (80, .08, 120., T),
    "B09": (100, 0., .6, R),
    "B10": (80, 0., .3, P),
    "B11": (80, sqrt(.90**(4/3) / (.125*G)), .35, P),
    "B12": (100, sqrt(1 / (.02*G)), .25, T),
    "B13": (64, .03, .25, P),
    "B14": (48, .2, .3, R),
    "B15": (64, 2.5, 3., T),
    "B16": (48, 2.5, 1.5, R),
    "B17": (64, 2.5, 2.5, R),
    "B18": (64, .05, .65, R),
    "B19": (100, .05, .36, T),
    "B20": (80, .08, 60., R),
}


@dataclass(frozen=True)
class Case:
    bed: np.ndarray
    state: tuple
    dx: float
    n: float
    end: float
    bc: str
    segments: int = 1

    def scaled(self, alpha, r):
        if min(alpha, r) <= 0:
            raise ValueError("Both factors must be positive")
        h, *q = self.state
        return replace(self, bed=alpha*self.bed,
                       state=(alpha*h, *(alpha**1.5*v for v in q)),
                       dx=r*self.dx, n=self.n*alpha**(2/3)/sqrt(r),
                       end=self.end*r/sqrt(alpha))

    def solve(self, order=2, cfl=.38, **options):
        state = self.state
        steps = flux = retries = 0
        worst = dry = 0.
        low = float(state[0].min())
        for _ in range(self.segments):
            args = (*state, self.bed, *([self.dx]*self.bed.ndim),
                    self.end/self.segments, self.n, self.bc)
            solver = solve_1d_ap_suliciu if self.bed.ndim == 1 else solve_2d_ap_suliciu
            out = solver(*args, order=order, cfl=cfl, **options)
            state = tuple(out[k] for k in ("h", "q", "qx", "qy") if k in out)
            if not all(np.isfinite(v).all() for v in state):
                raise ArithmeticError("Nonfinite result")
            steps += out["n_steps"]
            flux += out["flux_evals"]
            retries += out["cfl_retries"]
            worst = max(worst, out["max_energy_increase"])
            low = min(low, out["min_h_ever"])
            dry = max(dry, out["max_dry_q_ever"])
        out.update(n_steps=steps, flux_evals=flux, cfl_retries=retries,
                   min_h_ever=low, max_dry_q_ever=dry, max_energy_increase=worst)
        return out


def box(x, dx, left, right):
    return np.maximum(np.minimum(x + dx/2, right) - np.maximum(x - dx/2, left), 0.) / dx


def barenblatt(x, tau):
    xi = np.abs(x - 5.) / tau**(3/8)
    return tau**(-3/8) * np.power(np.maximum(.5 - 7/64 * .5**2 * xi**3, 0.), 3/7)


def make(code, N=None, n=None, end=None):
    count, roughness, duration, bc = SETTINGS[code]
    N = count if N is None else N
    n = roughness if n is None else n
    end = duration if end is None else end
    length = {"B06": 8., "B08": 400., "B12": 2., "B19": 2., "B20": 400.}.get(code, 10.)
    dx = length / N
    x = (np.arange(N) + .5) * dx
    if code in ("B01", "B02", "B11"):
        b = .20*np.sin(pi*x/10)**2
        h = 1 + .15*np.cos(2*pi*x/10) - b
        shift, amp = {"B01": (0., .25), "B02": (.60, .30), "B11": (.50, .25)}[code]
        q = h*(shift + amp*np.sin(2*pi*x/10))
        return Case(b, (h, q), dx, n, end, bc)
    if code >= "B13":
        if code == "B19" and N % 2:
            raise ValueError("B19 needs even N")
        X, Y = np.meshgrid(x, x[:N//2] if code == "B19" else x, indexing="ij")
        b = np.zeros_like(X)
        if code == "B13":
            b = .15*np.sin(pi*X/10)**2*np.sin(pi*Y/10)**2 + .05*np.cos(2*pi*X/10)
            h = 1 + .12*np.cos(2*pi*X/10)*np.cos(2*pi*Y/10) + .04*np.sin(2*pi*X/10) - b
            u, v = (0., 0.) if n == .03 else (.40, .25)
            qx = h*(u + .25*np.sin(2*pi*X/10) + .08*np.cos(2*pi*Y/10))
            qy = h*(v + .15*np.cos(2*pi*Y/10) - .10*np.sin(2*pi*X/10))
            return Case(b, (h, qx, qy), dx, n, end, bc)
        if code == "B14":
            b = 1.35*np.exp(-.6*((X-5)**2 + (Y-5)**2))
            h = np.maximum(1-b, 0.)
        elif code == "B15":
            b = -.035*(X+Y) + .12*np.exp(-.8*((X-5.5)**2 + (Y-5.5)**2))
            h = .08 + .32*np.exp(-.8*((X-3.5)**2 + (Y-3.5)**2))
        elif code == "B16":
            h = .08 + .35*np.exp(-.9*((X-5)**2 + (Y-5)**2))
        elif code == "B17":
            h = np.maximum(.45 - .12*((X-5)**2 + (Y-5)**2), 0.)
        elif code == "B18":
            b = .85*np.exp(-1.5*((X-6.8)**2 + (Y-5)**2))
            h = np.where((X-3.5)**2 + (Y-5)**2 < 1.6**2, np.maximum(1.2-b, 0.), 0.)
        elif code == "B19":
            b = .8*np.exp(-5*(X-.9)**2 - 50*(Y-.5)**2)
            h = 1 + .01*box(X, dx, .05, .15) - b
        elif code == "B20":
            b = .05*np.abs(X-200) + .02*(400-Y)
            h = np.where((Y>160) & (Y<360) & (np.abs(X-200)<160), .04, 0.)
        # B18 uses thirteen separate 0.05 s advances, as in Online Resource 1.
        return Case(b, (h, 0*h, 0*h), dx, n, end, bc, 13 if code == "B18" else 1)
    b = np.zeros_like(x)
    q = np.zeros_like(x)
    if code == "B03":
        b = .6*np.exp(-2*(x-3)**2) + 1.25*np.exp(-3*(x-7)**2)
        h = np.maximum(1-b, 0.)
    elif code == "B04":
        h = np.where(x<5, 1., 0.)
    elif code == "B05":
        b = -.05*x + .15*np.exp(-2*(x-5)**2)
        h = .1 + .35*np.exp(-1.5*(x-3.5)**2)
    elif code == "B05b":
        b = -.05*x + .12*np.exp(-2*(x-6.2)**2)
        h = np.where(x<4.5, .45*np.cos(.5*pi*np.clip((x-1.5)/3, -1, 1))**2, 0.)
    elif code == "B06":
        x = x - 4
        b = .5*(x/2)**2
        h = np.maximum(.5 - .125*(x + .5/(sqrt(G)/2))**2, 0.)
    elif code == "B07":
        h = barenblatt(x, .25)
    elif code == "B08":
        b = -.01*x + .08*np.exp(-((x-210)/30)**2)
        h = np.where(x<190, .05*np.cos(.5*pi*np.clip((x-90)/100, -1, 1))**2, 0.)
    elif code == "B09":
        h = np.where((x<2.5) | (x>7.5), 1., 0.)
    elif code == "B10":
        b = np.where((x>4) & (x<6), .35, 0.)
        h = np.maximum(.9-b, 0.)
        q = 2.5*h
    elif code == "B12":
        h = 1 + .01*box(x, dx, .45, .65)
    return Case(b, (h, q), dx, n, end, bc)
