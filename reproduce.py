"""AP-Suliciu-SWE 3.1.0. Run the core benchmarks without external data files."""
import argparse
import hashlib
import json
import os
import sys
import unittest
from pathlib import Path

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['MPLBACKEND'] = 'Agg'
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import numpy as np
import swe_solver
from cases import SETTINGS, make, G, barenblatt

CORE = '186b650dc607fe82a4dc25c865ce4f58e8b37dfbcb143243686152b7dc672ff5'
PAIRS = ('B05', 'B05b', 'B15')
FIELDS = ('h', 'q', 'qx', 'qy')


def first_faces(case):
    """Initial HR2 interior traces, reconstructed independently to avoid hooks."""
    h = swe_solver.pad_1d(case.state[0], case.bc, 2)
    b = swe_solver.pad_1d(case.bed - case.bed.min(), case.bc, 2)
    mid = h[1:-1]
    wet = (h[:-2] > 0) & (mid > 0) & (h[2:] > 0)
    power = np.power(np.maximum(mid, 0.), 8/3)
    gamma = power/(power + (case.dx*G*case.n*case.n)**2) if case.n else 1.
    weight = np.where(wet, gamma, 0.)

    def endpoints(z):
        center = z[1:-1]
        dz = weight*swe_solver.vanleer(center-z[:-2], z[2:]-center)
        return (center+.5*dz)[1:-2], (center-.5*dz)[2:-1]

    hl, hr = (np.maximum(x, 0.) for x in endpoints(h))
    el, er = endpoints(h+b)
    bl, br = el-hl, er-hr
    down = np.maximum(hr+br-np.maximum(bl, br), 0.)
    both = (hl > 0) & (hr > 0)
    clipped = both & (down == 0)
    if not np.array_equal(clipped, both & (bl-br >= hr)):
        raise ArithmeticError("Ambiguous hydrostatic truncation")
    return (dict(hL=hl, hR=hr, bL=bl, bR=br, hRs=down),
            dict(both_wet=int(both.sum()), downstream_zero=int(clipped.sum())))


def pair(case, out, mapped):
    alpha = .5
    r = (case.n/.2)**2 * alpha**(4/3)
    other = case.scaled(alpha, r)
    y = other.solve()
    dh = float(np.max(np.abs(y['h']/alpha - out['h'])))
    qs = [k for k in ('q', 'qx', 'qy') if k in y]
    dq = max(float(np.max(np.abs(y[k]/alpha**1.5 - out[k]))) for k in qs)
    re = np.sqrt(sum(y[k]**2 for k in qs))[y['h'] > 0]/1e-6
    if dh > 1e-11 or dq > 1e-11 or out['n_steps'] != y['n_steps']:
        raise ArithmeticError("The similarity check failed")
    mapped.update({'scaled_'+k: y[k] for k in FIELDS if k in y})
    return dict(alpha=alpha, r=r, n=other.n, length=other.dx*other.bed.shape[0],
                seconds=other.end, steps=y['n_steps'], max_dh=dh, max_dq=dq,
                wet=int(re.size), Re_median=float(np.median(re)), Re_max=float(re.max()))


def sweeps(code):
    """Additional core samples. No comparison solvers or timing loops."""
    if code in ('B01', 'B02'):
        for n in ((.03,) if code == 'B01' else (.2, .5)):
            for N in (40, 80, 160, 320, 640, 1280, 2560):
                yield make(code, N, n), {}
                if code == 'B01' and N <= 1280:
                    yield make(code, N), dict(order=1)
                if n == .5 and N <= 1280:
                    yield make(code, N, n), dict(cfl=.10)
    if code in ('B03', 'B04', 'B05', 'B06', 'B01', 'B08', 'B05b'):
        yield make(code), dict(order=1)
        if code != 'B05b':
            yield make(code), dict(entropy_cert=True)
    if code == 'B05':
        for n in (.2, .5, 1., 2.5, 5.):
            for order in (1, 2):
                yield make(code, n=n, end=min(2*n, 8.)), dict(order=order)
        for N in (40, 80, 160, 320):
            for order in (1, 2):
                yield make(code, N, end=4.), dict(order=order)
    if code == 'B06':
        for N in (50, 100, 200, 400):
            for order in (1, 2):
                yield make(code, N), dict(order=order)
    if code == 'B07':
        yield make(code), dict(order=1)
        for N in (50, 200):
            yield make(code, N), {}
        for eps in (.2, .05):
            yield make(code, n=.5/eps, end=.5/eps), {}
    if code == 'B09':
        yield make(code), dict(sharp_hi=True)
        yield make(code), dict(sharp_hi=True, entropy_cert=True)
    if code == 'B10':
        for n in (0., .05):
            yield make(code, n=n), dict(entropy_cert=True)
            for cfl in (.40, .20, .10, .05):
                yield make(code, n=n), dict(cfl=cfl)
                if n == 0:
                    yield make(code), dict(cfl=cfl, order=1)
        yield make(code), dict(order=1)
    if code in ('B11', 'B12'):
        for X in (.01, .1, .5, 1., 3., 10., 30.):
            if code == 'B11':
                n = (X*.90**(4/3)/(.125*G))**.5
                for N in (80, 160, 320):
                    yield make(code, N, n), {}
            else:
                yield make(code, n=(X/(.02*G))**.5), {}
    if code == 'B13':
        for N in (16, 32, 64, 128):
            yield make(code, N), dict(order=1)
            for n in (.03, .2, .5):
                yield make(code, N, n), {}
        yield make(code, 256), {}
    if code == 'B16':
        for N in (32, 64, 96):
            yield make(code, N), {}
    if code == 'B19':
        yield make(code, n=2.5), {}


def run_case(code, full, folder):
    case = make(code)
    settings = dict(entropy_cert=True) if code == 'B09' else {}
    jobs = [(case, settings)]
    if full:
        jobs.extend(sweeps(code))
    seen = set()
    summaries = []
    for sample, options in jobs:
        params = dict(order=2, cfl=.38)
        params.update(options)
        key = (sample.bed.shape, sample.n, sample.end, tuple(sorted(params.items())))
        if key in seen:
            continue
        seen.add(key)
        out = sample.solve(**params)
        if out['min_h_ever'] < 0 or out['max_dry_q_ever'] != 0:
            raise ArithmeticError(f"{code} failed admissibility")
        label = code if not summaries else f"{code}_{len(summaries):03d}"
        arrays = {k: out[k] for k in FIELDS if k in out}
        row = dict(id=label, grid=sample.bed.shape, n=sample.n, end=sample.end,
                   bc=sample.bc, dx=sample.dx, segments=sample.segments, **params)
        for k, value in out.items():
            if k not in FIELDS and k != 'ec_gammas':
                row[k] = value.item() if isinstance(value, np.generic) else value
        if params.get('entropy_cert'):
            arrays['ec_gammas'] = np.asarray(out['ec_gammas'], dtype=float)
        if code in PAIRS and not summaries:
            row['scaling'] = pair(sample, out, arrays)
        if code in ('B08', 'B05b') and not summaries:
            traces, row['initial_faces'] = first_faces(sample)
            arrays.update({'trace_'+k: v for k, v in traces.items()})
        if code in ('B06', 'B07'):
            x = (np.arange(sample.bed.size)+.5)*sample.dx
            exact = (np.maximum(.5-.125*(x-4-.5/(G**.5/2))**2, 0.)
                     if code == 'B06' else barenblatt(x, .75))
            row['relative_depth_error'] = float(np.abs(out['h']-exact).sum()/exact.sum())
            arrays['analytical_depth'] = exact
        if not all(np.isfinite(v).all() for v in arrays.values()):
            raise ArithmeticError(label)
        np.savez_compressed(folder/(label+'.npz'), **arrays)
        summaries.append(row)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', nargs='+', choices=SETTINGS, default=list(SETTINGS))
    parser.add_argument('--full', action='store_true', help='include grid and parameter sweeps')
    parser.add_argument('--output', type=Path, default=Path('results'))
    parser.add_argument('--tests-only', action='store_true')
    args = parser.parse_args()
    if hashlib.sha256(Path(swe_solver.__file__).read_bytes()).hexdigest() != CORE:
        raise RuntimeError('Unexpected solver file; extract the unchanged package.')
    tests = unittest.defaultTestLoader.loadTestsFromName('test_core')
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    if not result.wasSuccessful() or result.testsRun != 18:
        raise SystemExit(1)
    if args.tests_only:
        return
    folder = args.output
    folder.mkdir(parents=True, exist_ok=False)
    records = {}
    for code in dict.fromkeys(args.case):
        print(code, flush=True)
        records[code] = run_case(code, args.full, folder)
    summary = dict(version='3.1.0', python=sys.version.split()[0], numpy=np.__version__,
                   solver_sha256=CORE, sweeps=args.full, cases=records)
    (folder/'results.json').write_text(json.dumps(summary, allow_nan=False, indent=2)+'\n',
                                       encoding='utf-8')
    print('Complete:', sum(map(len, records.values())), 'configurations')


if __name__ == '__main__':
    main()
