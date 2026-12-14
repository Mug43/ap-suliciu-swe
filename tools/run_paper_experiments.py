"""tools/run_paper_experiments.py —— 生成论文 v4 全部定量实验数据（严格 CFL<=0.40 审计、N=40..1280 高阶/无分区收敛、固定小 CFL 误差分离、Barenblatt 精确解析 AP 解、现实米级薄层坡面流、非对称 2D 收敛、2D V 型汇水区、椭圆土丘细网格参考、Work-Precision 含通量计数）并导出 LaTeX 宏与表。"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.prepare import G, build_case_specs, load_reference_solutions, _solve_ref_swe, _downsample  # noqa: E402
from src.lib.swe_solver import (  # noqa: E402
    _euler_stage_1d_hr2,
    _max_wave_speed_1d,
    ap_suliciu_flux_1d,
    cell_energy_1d,
    cell_energy_2d,
    solve_1d_ap_hll,
    solve_1d_ap_suliciu,
    solve_1d_baseline_rusanov,
    solve_1d_muscl_hll,
    solve_2d_ap_suliciu,
    solve_2d_baseline_rusanov,
    solve_2d_muscl_hll,
)

CFL_CERT = 0.38  # 严格满足定理 3.4(1) 与定理 4.2 的无相交波扇熵稳定 CFL 条件 (2*0.38 = 0.76 < 0.80)


def _boxcar_cell_avg(x: np.ndarray, dx: float, x_lo: float, x_hi: float) -> np.ndarray:
    """有限体积单元精确积分平均的区间指示函数（避免端点落在单元中心时丢失整格宽度）。"""
    left = np.maximum(x - 0.5 * dx, x_lo)
    right = np.minimum(x + 0.5 * dx, x_hi)
    return np.maximum(right - left, 0.0) / dx


def _solve_1d_h04(
    h0: np.ndarray, q0: np.ndarray, b: np.ndarray, dx: float, T: float,
    manning_n: float, bc: str, g: float = 9.81, cfl: float = CFL_CERT,
) -> dict:
    """消融对照变体 H04（负结果）：在 SSP-RK2 的每个单步前向欧拉子阶段施加单元局部能量裁剪。"""
    h = h0.astype(float).copy()
    q = q0.astype(float).copy()
    b_work = b.astype(float) - float(np.min(b))
    t, n_steps, flux_evals = 0.0, 0, 0
    n_faces = len(h) + 1
    stage2_cfl_cap = 0.40 if cfl <= 0.40 else 0.50

    def _stage_clip(hc: np.ndarray, qc: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
        lam = dt / dx
        h_st, q_st, aux = _euler_stage_1d_hr2(hc, qc, b_work, dx, dt, manning_n, bc, g, sharp_hi=False)
        Fh, FqL, FqR, G_f, Scen, Fh_lo, FqL_lo, FqR_lo, G_lo, Sfric = aux
        h_lo = hc - lam * (Fh_lo[1:] - Fh_lo[:-1])
        q_lo = qc - lam * (FqL_lo[1:] - FqR_lo[:-1])
        e_old = cell_energy_1d(hc, qc, b_work, g)

        def _phi(bv: np.ndarray | float) -> np.ndarray:
            hb = (1.0 - bv) * h_lo + bv * h_st
            qb = (1.0 - bv) * q_lo + bv * q_st
            G_r = (1.0 - bv) * G_lo[1:] + bv * G_f[1:]
            G_l = (1.0 - bv) * G_lo[:-1] + bv * G_f[:-1]
            return cell_energy_1d(hb, qb, b_work, g) - e_old + lam * (G_r - G_l)

        phi1 = _phi(1.0)
        phi0 = _phi(0.0)
        need = (phi1 > 1e-13) & (phi0 <= 1e-13)
        if np.any(need):
            lo = np.zeros_like(hc)
            hi = np.ones_like(hc)
            for _ in range(10):
                mid = 0.5 * (lo + hi)
                ok = _phi(mid) <= 1e-13
                lo = np.where(ok, mid, lo)
                hi = np.where(ok, hi, mid)
            bv = np.where(need, lo, 1.0)
            b_ext = np.concatenate([[bv[-1]], bv, [bv[0]]]) if bc == "periodic" else np.concatenate([[bv[0]], bv, [bv[-1]]])
            bf = np.minimum(b_ext[:-1], b_ext[1:])
            bc_c = np.minimum(bf[:-1], bf[1:])
            Fh_b = Fh_lo + bf * (Fh - Fh_lo)
            FqL_b = FqL_lo + bf * (FqL - FqL_lo)
            FqR_b = FqR_lo + bf * (FqR - FqR_lo)
            h_st = hc - lam * (Fh_b[1:] - Fh_b[:-1])
            q_st = qc - lam * (FqL_b[1:] - FqR_b[:-1]) + lam * bc_c * Scen + dt * bc_c * Sfric
        return h_st, q_st

    while t < T - 1e-14:
        amax = _max_wave_speed_1d(h, q, b_work, bc, g)
        dt = min(cfl * dx / amax, T - t)
        while True:
            h1, q1 = _stage_clip(h, q, dt)
            flux_evals += 2 * n_faces
            amax1 = _max_wave_speed_1d(h1, q1, b_work, bc, g)
            if dt * amax1 <= stage2_cfl_cap * dx + 1e-14:
                break
            dt = min(0.5 * dt, cfl * dx / amax1)
        h2, q2 = _stage_clip(h1, q1, dt)
        flux_evals += 2 * n_faces
        h = 0.5 * (h + h2)
        q = 0.5 * (q + q2)
        t += dt
        n_steps += 1
    return {"h": h, "q": q, "n_steps": n_steps, "flux_evals": flux_evals}


def _rel_l1(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(np.abs(a - b)) / max(float(np.sum(np.abs(b))), 1e-12))


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sqrt(np.sum((a - b) ** 2)) / max(float(np.sqrt(np.sum(b ** 2))), 1e-12))


def _rates(errs: list[float]) -> list[float]:
    return [math.log2(errs[i] / errs[i + 1]) for i in range(len(errs) - 1)]


def _barenblatt_exact(x: np.ndarray, tau: float, x0: float, n_tilde: float, C0: float) -> np.ndarray:
    """1D 平底非线性曼宁扩散波方程精确闭合 Barenblatt 自相似移动干湿前沿解：
       h(x, tau) = tau^(-3/8) * [C0 - (7/64) * n_tilde^2 * (|x - x0| / tau^(3/8))^3]_+^(3/7).
    """
    xi = np.abs(x - x0) / (tau ** (3.0 / 8.0))
    inner = np.maximum(C0 - (7.0 / 64.0) * (n_tilde ** 2) * (xi ** 3), 0.0)
    return (tau ** (-3.0 / 8.0)) * np.power(inner, 3.0 / 7.0)


def run_convergence_study() -> dict:
    """光滑周期地形 + 曼宁摩阻 (n=0.03) 1D 双变量 (h, q) 网格收敛阶（加密至 N=640, 1280，vs N_ref=5120）。"""
    def _init_1d(N: int):
        dx = 10.0 / N
        x = (np.arange(N) + 0.5) * dx
        b = 0.20 * np.sin(math.pi * x / 10.0) ** 2
        h0 = 1.0 + 0.15 * np.cos(2.0 * math.pi * x / 10.0) - b
        q0 = h0 * (0.25 * np.sin(2.0 * math.pi * x / 10.0))
        return dx, b, h0, q0

    N_ref = 5120
    dx2560, b2560, h2560, q2560 = _init_1d(2560)
    r2560 = solve_1d_muscl_hll(h2560, q2560, b2560, dx2560, 0.5, 0.03, "periodic", cfl=0.38)
    dx5120, b5120, h5120, q5120 = _init_1d(N_ref)
    r5120 = solve_1d_muscl_hll(h5120, q5120, b5120, dx5120, 0.5, 0.03, "periodic", cfl=0.38)
    href, qref = r5120["h"], r5120["q"]
    ref_unc_h = _rel_l1(r2560["h"], _downsample(href, 2))
    ref_unc_q = _rel_l1(r2560["q"], _downsample(qref, 2))

    Ns = [40, 80, 160, 320, 640, 1280]
    res = {
        "N": Ns, "dx": [10.0 / n for n in Ns],
        "rusanov": [], "hr1": [], "muscl_hll": [], "muscl_hll_q": [],
        "hr2": [], "hr2_l2": [], "hr2_q": [], "hr2_self": [], "hr2_q_self": [],
        "ref_uncertainty": ref_unc_h, "ref_uncertainty_q": ref_unc_q,
    }
    hr2_h_sols, hr2_q_sols = {}, {}
    for N in Ns + [2560]:
        dx, b, h0, q0 = _init_1d(N)
        o_hr2 = solve_1d_ap_suliciu(h0, q0, b, dx, 0.5, 0.03, "periodic", order=2, cfl=CFL_CERT)
        hr2_h_sols[N], hr2_q_sols[N] = o_hr2["h"], o_hr2["q"]
        if N in Ns:
            fac = N_ref // N
            hr = _downsample(href, fac)
            qr = _downsample(qref, fac)
            o_rus = solve_1d_baseline_rusanov(h0, q0, b, dx, 0.5, 0.03, "periodic")
            o_hr1 = solve_1d_ap_suliciu(h0, q0, b, dx, 0.5, 0.03, "periodic", order=1, cfl=CFL_CERT)
            o_mhll = solve_1d_muscl_hll(h0, q0, b, dx, 0.5, 0.03, "periodic", cfl=0.38)
            res["rusanov"].append(_rel_l1(o_rus["h"], hr))
            res["hr1"].append(_rel_l1(o_hr1["h"], hr))
            res["muscl_hll"].append(_rel_l1(o_mhll["h"], hr))
            res["muscl_hll_q"].append(_rel_l1(o_mhll["q"], qr))
            res["hr2"].append(_rel_l1(o_hr2["h"], hr))
            res["hr2_l2"].append(_rel_l2(o_hr2["h"], hr))
            res["hr2_q"].append(_rel_l1(o_hr2["q"], qr))

    for N in Ns:
        res["hr2_self"].append(_rel_l1(hr2_h_sols[N], _downsample(hr2_h_sols[2 * N], 2)))
        res["hr2_q_self"].append(_rel_l1(hr2_q_sols[N], _downsample(hr2_q_sols[2 * N], 2)))

    for k in ("rusanov", "hr1", "muscl_hll", "muscl_hll_q", "hr2", "hr2_l2", "hr2_q", "hr2_self", "hr2_q_self"):
        res[f"rates_{k}"] = _rates(res[k])
    return res


def run_high_friction_convergence_study() -> dict:
    """中高摩阻 (n=0.20, 0.50) 加密至 N=640, 1280 收敛验证：
       含 (1) 面对偶摩阻分区 HR2；(2) 无分区对照（full interface drag）；(3) 固定小 CFL=0.10 空间/时间误差分离。
    """
    Ns = [40, 80, 160, 320, 640, 1280]
    N_ref = 5120
    out: dict = {"N": Ns, "dx": [10.0 / n for n in Ns], "cases": {}}
    for n_val in (0.20, 0.50):
        def _init_fast(N: int):
            dx = 10.0 / N
            x = (np.arange(N) + 0.5) * dx
            b = 0.20 * np.sin(math.pi * x / 10.0) ** 2
            h0 = 1.0 + 0.15 * np.cos(2.0 * math.pi * x / 10.0) - b
            q0 = h0 * (0.60 + 0.30 * np.sin(2.0 * math.pi * x / 10.0))
            return dx, b, h0, q0

        dxr, br, h0r, q0r = _init_fast(N_ref)
        ref = solve_1d_muscl_hll(h0r, q0r, br, dxr, 0.5, n_val, "periodic", cfl=0.38)
        href, qref = ref["h"], ref["q"]

        c_res: dict[str, list[float]] = {
            "hr2_h": [], "hr2_q": [], "hr2_h_self": [], "hr2_q_self": [],
            "nopart_h": [], "nopart_q": [],
            "smallcfl_h": [], "smallcfl_q": [],
            "mhll_h": [], "mhll_q": [],
            "gamma_ap_mean": [],
        }
        sols_h, sols_q = {}, {}
        for N in Ns + [2560]:
            dx, b, h0, q0 = _init_fast(N)
            o2 = solve_1d_ap_suliciu(h0, q0, b, dx, 0.5, n_val, "periodic", order=2, cfl=CFL_CERT, use_friction_partition=True)
            sols_h[N], sols_q[N] = o2["h"], o2["q"]
            if N in Ns:
                fac = N_ref // N
                hr, qr = _downsample(href, fac), _downsample(qref, fac)
                o_np = solve_1d_ap_suliciu(h0, q0, b, dx, 0.5, n_val, "periodic", order=2, cfl=CFL_CERT, use_friction_partition=False)
                om = solve_1d_muscl_hll(h0, q0, b, dx, 0.5, n_val, "periodic", cfl=0.38)
                h83 = np.power(h0, 8.0 / 3.0)
                gam_mean = float(np.mean(h83 / (h83 + (dx * G * n_val * n_val) ** 2)))
                c_res["gamma_ap_mean"].append(gam_mean)
                c_res["hr2_h"].append(_rel_l1(o2["h"], hr))
                c_res["hr2_q"].append(_rel_l1(o2["q"], qr))
                c_res["nopart_h"].append(_rel_l1(o_np["h"], hr))
                c_res["nopart_q"].append(_rel_l1(o_np["q"], qr))
                c_res["mhll_h"].append(_rel_l1(om["h"], hr))
                c_res["mhll_q"].append(_rel_l1(om["q"], qr))
                if abs(n_val - 0.50) < 1e-9:
                    o_sc = solve_1d_ap_suliciu(h0, q0, b, dx, 0.5, n_val, "periodic", order=2, cfl=0.10, use_friction_partition=True)
                    c_res["smallcfl_h"].append(_rel_l1(o_sc["h"], hr))
                    c_res["smallcfl_q"].append(_rel_l1(o_sc["q"], qr))
        for N in Ns:
            c_res["hr2_h_self"].append(_rel_l1(sols_h[N], _downsample(sols_h[2 * N], 2)))
            c_res["hr2_q_self"].append(_rel_l1(sols_q[N], _downsample(sols_q[2 * N], 2)))
        for k in list(c_res.keys()):
            if k != "gamma_ap_mean" and len(c_res[k]) >= 2:
                c_res[f"rates_{k}"] = _rates(c_res[k])
        out["cases"][f"{n_val:.2f}"] = c_res
    return out


def run_ap_epsilon_sweep_and_barenblatt() -> dict:
    """验证定理 3.5（eps 扫频 + 全方程 n 扫频）并用精确解析 Barenblatt 自相似移动干湿前沿解作零同源偏差独立检验。"""
    hL, hR, bL, bR, dx, ntilde = 1.2, 1.1, 0.2, 0.15, 0.1, 0.05
    bstar = max(bL, bR)
    hLs = max(hL + bL - bstar, 0.0)
    hRs = max(hR + bR - bstar, 0.0)
    hbar = 0.5 * (hLs + hRs)
    deta = hRs - hLs
    q_dw_upw = -(hLs * (hbar ** (2.0 / 3.0)) / ntilde) * (deta / dx) / math.sqrt(abs(deta) / dx)

    eps_list = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6]
    err_ap, err_rus, err_ap_degen = [], [], []
    ntilde_deg = 0.5
    for eps in eps_list:
        u0 = eps * 0.2
        Fh_ap = float(
            ap_suliciu_flux_1d(
                np.array([hL]), np.array([u0]), np.array([bL]),
                np.array([hR]), np.array([u0]), np.array([bR]),
                dx, ntilde / eps, G, certified_speed=True,
            )[0][0]
        )
        # 退化平坦自由液面界面 (Delta eta* = 0, u = 0.5*eps): 验证 O(sqrt(eps)) 收敛阶
        Fh_deg = float(
            ap_suliciu_flux_1d(
                np.array([1.0]), np.array([0.5 * eps]), np.array([0.0]),
                np.array([1.0]), np.array([0.5 * eps]), np.array([0.0]),
                dx, ntilde_deg / eps, G, certified_speed=True,
            )[0][0]
        )
        a_rus = max(abs(u0) + math.sqrt(G * hLs), abs(u0) + math.sqrt(G * hRs))
        Fh_rus = 0.5 * (hLs * u0 + hRs * u0) - 0.5 * a_rus * (hRs - hLs)
        err_ap.append(abs(Fh_ap / eps - q_dw_upw) / abs(q_dw_upw))
        err_rus.append(abs(Fh_rus / eps - q_dw_upw) / abs(q_dw_upw))
        err_ap_degen.append(abs(Fh_deg / eps))

    # 全方程 n 扫描 (N=80 vs N_ref=640)
    n_vals = [0.2, 0.5, 1.0, 2.5, 5.0]
    pde_err_rus, pde_err_aphll, pde_err_mhll, pde_err_hr1, pde_err_hr2 = [], [], [], [], []
    N_c, N_f = 80, 640
    xc = (np.arange(N_c) + 0.5) * (10.0 / N_c)
    xf = (np.arange(N_f) + 0.5) * (10.0 / N_f)
    bc_bed = -0.05 * xc + 0.15 * np.exp(-2.0 * (xc - 5.0) ** 2)
    bf_bed = -0.05 * xf + 0.15 * np.exp(-2.0 * (xf - 5.0) ** 2)
    h0c = 0.10 + 0.35 * np.exp(-1.5 * (xc - 3.5) ** 2)
    h0f = 0.10 + 0.35 * np.exp(-1.5 * (xf - 3.5) ** 2)
    for n_val in n_vals:
        T_end = min(2.0 * n_val, 8.0)
        hf, _ = _solve_ref_swe(h0f, np.zeros(N_f), bf_bed, 10.0 / N_f, T_end, n_val, "transmissive", cfl=0.38)
        hr = _downsample(hf, N_f // N_c)
        o_r = solve_1d_baseline_rusanov(h0c, np.zeros(N_c), bc_bed, 10.0 / N_c, T_end, n_val, "transmissive")
        o_a = solve_1d_ap_hll(h0c, np.zeros(N_c), bc_bed, 10.0 / N_c, T_end, n_val, "transmissive")
        o_m = solve_1d_muscl_hll(h0c, np.zeros(N_c), bc_bed, 10.0 / N_c, T_end, n_val, "transmissive")
        o_1 = solve_1d_ap_suliciu(h0c, np.zeros(N_c), bc_bed, 10.0 / N_c, T_end, n_val, "transmissive", order=1, cfl=CFL_CERT)
        o_2 = solve_1d_ap_suliciu(h0c, np.zeros(N_c), bc_bed, 10.0 / N_c, T_end, n_val, "transmissive", order=2, cfl=CFL_CERT)
        pde_err_rus.append(_rel_l1(o_r["h"], hr))
        pde_err_aphll.append(_rel_l1(o_a["h"], hr))
        pde_err_mhll.append(_rel_l1(o_m["h"], hr))
        pde_err_hr1.append(_rel_l1(o_1["h"], hr))
        pde_err_hr2.append(_rel_l1(o_2["h"], hr))

    # 精确解析 Barenblatt 非线性曼宁扩散波自相似移动前沿解 (零同源偏差独立参照!)
    N_bb = 100
    dx_bb = 10.0 / N_bb
    x_bb = (np.arange(N_bb) + 0.5) * dx_bb
    x0_bb, n_tilde_bb, eps_bb, C0_bb = 5.0, 0.5, 0.1, 0.5  # n = 5.0
    tau0_bb, tau1_bb = 0.25, 0.75
    T_bb = (tau1_bb - tau0_bb) / eps_bb  # 5.0 s
    h0_bb = _barenblatt_exact(x_bb, tau0_bb, x0_bb, n_tilde_bb, C0_bb)
    h_ex_bb = _barenblatt_exact(x_bb, tau1_bb, x0_bb, n_tilde_bb, C0_bb)
    b_bb = np.zeros(N_bb)
    q0_bb = np.zeros(N_bb)

    ob_rus = solve_1d_baseline_rusanov(h0_bb, q0_bb, b_bb, dx_bb, T_bb, n_tilde_bb / eps_bb, "reflective")
    ob_aph = solve_1d_ap_hll(h0_bb, q0_bb, b_bb, dx_bb, T_bb, n_tilde_bb / eps_bb, "reflective")
    ob_mhl = solve_1d_muscl_hll(h0_bb, q0_bb, b_bb, dx_bb, T_bb, n_tilde_bb / eps_bb, "reflective")
    ob_hr1 = solve_1d_ap_suliciu(h0_bb, q0_bb, b_bb, dx_bb, T_bb, n_tilde_bb / eps_bb, "reflective", order=1, cfl=CFL_CERT)
    ob_hr2 = solve_1d_ap_suliciu(h0_bb, q0_bb, b_bb, dx_bb, T_bb, n_tilde_bb / eps_bb, "reflective", order=2, cfl=CFL_CERT)

    R_ex = ((64.0 * C0_bb) / (7.0 * n_tilde_bb * n_tilde_bb)) ** (1.0 / 3.0) * (tau1_bb ** (3.0 / 8.0))

    def _front_radius_on(xv: np.ndarray, hv: np.ndarray) -> float:
        wet_idx = np.where(hv > 5e-3)[0]
        return float(xv[wet_idx[-1]] - x0_bb) if len(wet_idx) > 0 else 0.0

    # Barenblatt 多网格 (N=50,100,200 at eps=0.1) 与多刚度 (eps=0.2,0.1,0.05 at N=100) 收敛分析
    bb_grid_sweep = []
    for N_g in (50, 100, 200):
        dx_g = 10.0 / N_g
        x_g = (np.arange(N_g) + 0.5) * dx_g
        h0_g = _barenblatt_exact(x_g, tau0_bb, x0_bb, n_tilde_bb, C0_bb)
        hex_g = _barenblatt_exact(x_g, tau1_bb, x0_bb, n_tilde_bb, C0_bb)
        z_g = np.zeros(N_g)
        og_rus = solve_1d_baseline_rusanov(h0_g, z_g, z_g, dx_g, T_bb, n_tilde_bb / eps_bb, "reflective")
        og_mhl = solve_1d_muscl_hll(h0_g, z_g, z_g, dx_g, T_bb, n_tilde_bb / eps_bb, "reflective")
        og_hr2 = solve_1d_ap_suliciu(h0_g, z_g, z_g, dx_g, T_bb, n_tilde_bb / eps_bb, "reflective", order=2, cfl=CFL_CERT)
        bb_grid_sweep.append({
            "N": N_g, "eps": eps_bb, "n": n_tilde_bb / eps_bb,
            "err_rus": _rel_l1(og_rus["h"], hex_g),
            "err_mhll": _rel_l1(og_mhl["h"], hex_g),
            "err_hr2": _rel_l1(og_hr2["h"], hex_g),
            "front_err_hr2": abs(_front_radius_on(x_g, og_hr2["h"]) - float(R_ex)),
            "mass_err_hr2": abs(float(np.sum(og_hr2["h"]) - np.sum(h0_g))) / float(np.sum(h0_g)),
        })

    bb_eps_sweep = []
    for eps_v in (0.2, 0.1, 0.05):
        T_v = (tau1_bb - tau0_bb) / eps_v
        n_v = n_tilde_bb / eps_v
        oe_rus = solve_1d_baseline_rusanov(h0_bb, q0_bb, b_bb, dx_bb, T_v, n_v, "reflective")
        oe_mhl = solve_1d_muscl_hll(h0_bb, q0_bb, b_bb, dx_bb, T_v, n_v, "reflective")
        oe_hr2 = solve_1d_ap_suliciu(h0_bb, q0_bb, b_bb, dx_bb, T_v, n_v, "reflective", order=2, cfl=CFL_CERT)
        bb_eps_sweep.append({
            "N": N_bb, "eps": eps_v, "n": n_v,
            "err_rus": _rel_l1(oe_rus["h"], h_ex_bb),
            "err_mhll": _rel_l1(oe_mhl["h"], h_ex_bb),
            "err_hr2": _rel_l1(oe_hr2["h"], h_ex_bb),
            "front_err_hr2": abs(_front_radius_on(x_bb, oe_hr2["h"]) - float(R_ex)),
            "mass_err_hr2": abs(float(np.sum(oe_hr2["h"]) - np.sum(h0_bb))) / float(np.sum(h0_bb)),
        })

    bb_metrics = {
        "err_rus": _rel_l1(ob_rus["h"], h_ex_bb),
        "err_aphll": _rel_l1(ob_aph["h"], h_ex_bb),
        "err_mhll": _rel_l1(ob_mhl["h"], h_ex_bb),
        "err_hr1": _rel_l1(ob_hr1["h"], h_ex_bb),
        "err_hr2": _rel_l1(ob_hr2["h"], h_ex_bb),
        "R_exact": float(R_ex),
        "R_hr2": _front_radius_on(x_bb, ob_hr2["h"]),
        "R_rus": _front_radius_on(x_bb, ob_rus["h"]),
        "R_mhll": _front_radius_on(x_bb, ob_mhl["h"]),
        "R_aphll": _front_radius_on(x_bb, ob_aph["h"]),
        "mass_err_hr2": abs(float(np.sum(ob_hr2["h"]) - np.sum(h0_bb))) / float(np.sum(h0_bb)),
        "hr2_max_dE": float(ob_hr2["max_energy_increase"]),
        "grid_sweep": bb_grid_sweep,
        "eps_sweep": bb_eps_sweep,
    }
    bb_arrays = {
        "bb_x": x_bb, "bb_h0": h0_bb, "bb_h_exact": h_ex_bb,
        "bb_h_rus": ob_rus["h"], "bb_h_aphll": ob_aph["h"],
        "bb_h_mhll": ob_mhl["h"], "bb_h_hr2": ob_hr2["h"],
    }

    return {
        "eps": eps_list,
        "flux_err_ap": err_ap,
        "flux_err_ap_degen": err_ap_degen,
        "flux_err_rus": err_rus,
        "n_vals": n_vals,
        "pde_err_rus": pde_err_rus,
        "pde_err_aphll": pde_err_aphll,
        "pde_err_mhll": pde_err_mhll,
        "pde_err_hr1": pde_err_hr1,
        "pde_err_hr2": pde_err_hr2,
        "barenblatt_metrics": bb_metrics,
        "_bb_arrays": bb_arrays,
    }


def run_x_regime_and_thacker_refinement() -> dict:
    """定量映射无量纲摩阻刚度 X = dx*g*n^2/h^(4/3) 与误差/阶数/声学衰减的退化边界，并补充 Thacker 移动干湿海岸线网格加密阶。"""
    # (1) X-regime 定量扫描 (smooth N=80->160 order + 1D acoustic pulse peak retention)
    X_targets = [0.01, 0.1, 0.5, 1.0, 3.0, 10.0, 30.0]
    dx_ord = 10.0 / 80.0  # 0.125 m, mean h ~ 0.90 m
    h_typ = 0.90
    rows_x = []
    for X_val in X_targets:
        n_val = math.sqrt(X_val * (h_typ ** (4.0 / 3.0)) / (dx_ord * G))
        gam_ap = 1.0 / (1.0 + X_val * X_val)
        # 光滑周期波 (N=80, 160, 320 self-convergence) 测实际收敛阶
        sols = {}
        for N_x in (80, 160, 320):
            dx_x = 10.0 / N_x
            xx = (np.arange(N_x) + 0.5) * dx_x
            bx = 0.20 * np.sin(math.pi * xx / 10.0) ** 2
            hx0 = 1.0 + 0.15 * np.cos(2.0 * math.pi * xx / 10.0) - bx
            qx0 = hx0 * (0.50 + 0.25 * np.sin(2.0 * math.pi * xx / 10.0))
            sols[N_x] = solve_1d_ap_suliciu(hx0, qx0, bx, dx_x, 0.35, n_val, "periodic", order=2, cfl=CFL_CERT)["h"]
        e80 = _rel_l1(sols[80], _downsample(sols[160], 2))
        e160 = _rel_l1(sols[160], _downsample(sols[320], 2))
        p_emp = math.log2(e80 / max(e160, 1e-15))
        # 短时声学微扰动衰减比 (dx=0.02m, h=1.0m, 匹配相同 X_val; 精确有限体积单元平均保持 10 格/0.20m 积分质量守恒)
        dx_p = 2.0 / 100.0
        n_pulse = math.sqrt(X_val * (1.0 ** (4.0 / 3.0)) / (dx_p * G))
        xp = (np.arange(100) + 0.5) * dx_p
        hp0 = 1.0 + 0.01 * _boxcar_cell_avg(xp, dx_p, 0.45, 0.65)
        dx_pf = 2.0 / 400.0
        xp_f = (np.arange(400) + 0.5) * dx_pf
        hp0_f = 1.0 + 0.01 * _boxcar_cell_avg(xp_f, dx_pf, 0.45, 0.65)
        o_p = solve_1d_ap_suliciu(hp0, np.zeros(100), np.zeros(100), dx_p, 0.25, n_pulse, "transmissive", order=2, cfl=CFL_CERT)
        o_pf = solve_1d_muscl_hll(hp0_f, np.zeros(400), np.zeros(400), 2.0 / 400.0, 0.25, n_pulse, "transmissive", cfl=0.38)
        peak_hr2 = float(np.max(np.abs(o_p["h"] - 1.0)))
        peak_ref = float(np.max(np.abs(o_pf["h"] - 1.0)))
        rows_x.append({
            "X": X_val, "n_smooth": n_val, "gamma_ap": gam_ap,
            "err_80": e80, "emp_order": p_emp,
            "pulse_retention": peak_hr2 / max(peak_ref, 1e-12),
        })

    # (2) Thacker 移动干湿海岸线网格加密阶 (N=50, 100, 200, 400)
    th_Ns = [50, 100, 200, 400]
    th_errs_hr1, th_errs_hr2 = [], []
    h0_p, a_p, B_p = 0.5, 2.0, 0.5
    omega_p = math.sqrt(2.0 * G * h0_p) / a_p
    T_th = math.pi / omega_p
    for N_t in th_Ns:
        dx_t = 8.0 / N_t
        xt = -4.0 + (np.arange(N_t) + 0.5) * dx_t
        bt = 0.5 * (xt / a_p) ** 2
        ht0 = np.maximum(h0_p - (h0_p / (a_p ** 2)) * (xt + B_p / omega_p) ** 2, 0.0)
        ht_ex = np.maximum(h0_p - (h0_p / (a_p ** 2)) * (xt - B_p / omega_p) ** 2, 0.0)
        o1 = solve_1d_ap_suliciu(ht0, np.zeros(N_t), bt, dx_t, T_th, 0.0, "reflective", order=1, cfl=CFL_CERT)
        o2 = solve_1d_ap_suliciu(ht0, np.zeros(N_t), bt, dx_t, T_th, 0.0, "reflective", order=2, cfl=CFL_CERT)
        th_errs_hr1.append(_rel_l1(o1["h"], ht_ex))
        th_errs_hr2.append(_rel_l1(o2["h"], ht_ex))

    return {
        "x_regime": rows_x,
        "thacker_N": th_Ns,
        "thacker_hr1": th_errs_hr1,
        "thacker_hr2": th_errs_hr2,
        "thacker_rates_hr1": _rates(th_errs_hr1),
        "thacker_rates_hr2": _rates(th_errs_hr2),
    }


def run_realistic_sheet_and_joint_tests() -> dict:
    """现实物理尺度薄水层坡面漫流 (L=400m, dx=5m, n=0.08, h~0.02-0.05m) + 1D/2D 刚性摩阻+移动干湿锋面联合压测。"""
    # (A) 现实物理尺度米级薄水层坡面流 (n=0.08, dx=5m, h~0.015-0.05m => X in [17, 60] 自然进入 AP 区!)
    def _init_sheet(N: int):
        L = 400.0
        dx = L / N
        x = (np.arange(N) + 0.5) * dx
        b = -0.01 * x + 0.08 * np.exp(-((x - 210.0) / 30.0) ** 2)
        h0 = np.where(x < 190.0, 0.05 * np.cos(0.5 * math.pi * np.clip((x - 90.0) / 100.0, -1.0, 1.0)) ** 2, 0.0)
        return x, dx, b, h0, np.zeros(N)

    T_sh = 120.0
    n_sh = 0.08
    _, dxf_s, bf_s, h0f_s, q0f_s = _init_sheet(640)
    ref_sh = solve_1d_muscl_hll(h0f_s, q0f_s, bf_s, dxf_s, T_sh, n_sh, "transmissive", cfl=0.38)
    href_sh = _downsample(ref_sh["h"], 8)
    xc_s, dxc_s, bc_s, h0c_s, q0c_s = _init_sheet(80)

    os_rus = solve_1d_baseline_rusanov(h0c_s, q0c_s, bc_s, dxc_s, T_sh, n_sh, "transmissive")
    os_aph = solve_1d_ap_hll(h0c_s, q0c_s, bc_s, dxc_s, T_sh, n_sh, "transmissive")
    os_mhl = solve_1d_muscl_hll(h0c_s, q0c_s, bc_s, dxc_s, T_sh, n_sh, "transmissive")
    os_hr1 = solve_1d_ap_suliciu(h0c_s, q0c_s, bc_s, dxc_s, T_sh, n_sh, "transmissive", order=1, cfl=CFL_CERT)
    os_hr2 = solve_1d_ap_suliciu(h0c_s, q0c_s, bc_s, dxc_s, T_sh, n_sh, "transmissive", order=2, cfl=CFL_CERT)
    os_ec = solve_1d_ap_suliciu(h0c_s, q0c_s, bc_s, dxc_s, T_sh, n_sh, "transmissive", order=2, cfl=CFL_CERT, entropy_cert=True)
    os_h05 = solve_1d_ap_suliciu(h0c_s, q0c_s, bc_s, dxc_s, T_sh, n_sh, "transmissive", order=2, cfl=CFL_CERT, sharp_hi=True, entropy_cert=True)
    sheet_ec_audit = {
        "hr2_ec_strict": int(os_ec["ec_strict_steps"]),
        "hr2_ec_tol": int(os_ec["ec_tol_steps"]),
        "hr2_ec_uncert": int(os_ec["ec_uncertified_steps"]),
        "hr2_ec_steps": int(os_ec["n_steps"]),
        "h05_strict": int(os_h05["ec_strict_steps"]),
        "h05_tol": int(os_h05["ec_tol_steps"]),
        "h05_uncert": int(os_h05["ec_uncertified_steps"]),
        "h05_steps": int(os_h05["n_steps"]),
    }

    # (B) 1D 干床变地形刚性漫流推进 (n=2.5, T=6.0s)
    def _init_1d_joint(N: int):
        dx = 10.0 / N
        x = (np.arange(N) + 0.5) * dx
        b = -0.05 * x + 0.12 * np.exp(-2.0 * (x - 6.2) ** 2)
        h0 = np.where(x < 4.5, 0.45 * np.cos(0.5 * math.pi * np.clip((x - 1.5) / 3.0, -1.0, 1.0)) ** 2, 0.0)
        return x, dx, b, h0, np.zeros(N)

    _, dxf, bf, h0f, q0f = _init_1d_joint(640)
    ref_j = solve_1d_muscl_hll(h0f, q0f, bf, dxf, 6.0, 2.5, "transmissive", cfl=0.38)
    href_j = _downsample(ref_j["h"], 8)
    xc, dxc, bc, h0c, q0c = _init_1d_joint(80)

    o_rus = solve_1d_baseline_rusanov(h0c, q0c, bc, dxc, 6.0, 2.5, "transmissive")
    o_aph = solve_1d_ap_hll(h0c, q0c, bc, dxc, 6.0, 2.5, "transmissive")
    o_mhl = solve_1d_muscl_hll(h0c, q0c, bc, dxc, 6.0, 2.5, "transmissive")
    o_hr1 = solve_1d_ap_suliciu(h0c, q0c, bc, dxc, 6.0, 2.5, "transmissive", order=1, cfl=CFL_CERT)
    o_hr2 = solve_1d_ap_suliciu(h0c, q0c, bc, dxc, 6.0, 2.5, "transmissive", order=2, cfl=CFL_CERT)

    # (C) 2D 干床刚性摩阻径向扩散 (n=2.5, T=2.5s, 64^2)
    N_2dj = 64
    d_2dj = 10.0 / N_2dj
    c_2dj = (np.arange(N_2dj) + 0.5) * d_2dj
    Xj, Yj = np.meshgrid(c_2dj, c_2dj, indexing="ij")
    r2_j = (Xj - 5.0) ** 2 + (Yj - 5.0) ** 2
    h0_2dj = np.maximum(0.45 - 0.12 * r2_j, 0.0)
    z_2dj = np.zeros_like(h0_2dj)
    o_iso_j = solve_2d_ap_suliciu(h0_2dj, z_2dj, z_2dj, z_2dj, d_2dj, d_2dj, 2.5, 2.5, bc="reflective", order=2, cfl=CFL_CERT, isotropic=True)
    o_unc_j = solve_2d_ap_suliciu(h0_2dj, z_2dj, z_2dj, z_2dj, d_2dj, d_2dj, 2.5, 2.5, bc="reflective", order=2, cfl=CFL_CERT, isotropic=False)

    def _interp_ray(H: np.ndarray, r_grid: np.ndarray, ang_deg: float) -> np.ndarray:
        rad = math.radians(ang_deg)
        out_v = np.zeros_like(r_grid)
        for k, rv in enumerate(r_grid):
            fi = (5.0 + rv * math.cos(rad)) / d_2dj - 0.5
            fj = (5.0 + rv * math.sin(rad)) / d_2dj - 0.5
            i0, j0 = int(math.floor(fi)), int(math.floor(fj))
            tx, ty = fi - i0, fj - j0
            out_v[k] = (
                (1 - tx) * (1 - ty) * H[i0, j0]
                + tx * (1 - ty) * H[i0 + 1, j0]
                + (1 - tx) * ty * H[i0, j0 + 1]
                + tx * ty * H[i0 + 1, j0 + 1]
            )
        return out_v

    r_prof = np.linspace(0.0, 2.8, 70)
    iso_rays = {str(a): _interp_ray(o_iso_j["h"], r_prof, a) for a in (0, 30, 45)}
    unc_rays = {str(a): _interp_ray(o_unc_j["h"], r_prof, a) for a in (0, 30, 45)}

    def _spread_at(H: np.ndarray, r_eval: float) -> float:
        vals = [float(_interp_ray(H, np.array([r_eval]), a)[0]) for a in (0, 30, 45)]
        return float((max(vals) - min(vals)) / max(float(np.mean(vals)), 1e-12))

    spread_iso = _spread_at(o_iso_j["h"], 1.8)
    spread_unc = _spread_at(o_unc_j["h"], 1.8)
    mass_err_2dj = abs(float(np.sum(o_iso_j["h"]) - np.sum(h0_2dj))) / float(np.sum(h0_2dj))
    sym_2dj = float(np.max(np.abs(o_iso_j["h"] - o_iso_j["h"].T)))

    return {
        "metrics": {
            "sheet_err_rus": _rel_l1(os_rus["h"], href_sh),
            "sheet_err_aphll": _rel_l1(os_aph["h"], href_sh),
            "sheet_err_mhll": _rel_l1(os_mhl["h"], href_sh),
            "sheet_err_hr1": _rel_l1(os_hr1["h"], href_sh),
            "sheet_err_hr2": _rel_l1(os_hr2["h"], href_sh),
            "sheet_hr2_min_h": float(os_hr2["min_h_ever"]),
            "sheet_hr2_max_dq": float(os_hr2["max_dry_q_ever"]),
            "sheet_hr2_max_dE": float(os_hr2["max_energy_increase"]),
            "sheet_ec_audit": sheet_ec_audit,
            "err_1d_rus": _rel_l1(o_rus["h"], href_j),
            "err_1d_aphll": _rel_l1(o_aph["h"], href_j),
            "err_1d_mhll": _rel_l1(o_mhl["h"], href_j),
            "err_1d_hr1": _rel_l1(o_hr1["h"], href_j),
            "err_1d_hr2": _rel_l1(o_hr2["h"], href_j),
            "hr2_1d_min_h": float(o_hr2["min_h_ever"]),
            "hr2_1d_max_dq": float(o_hr2["max_dry_q_ever"]),
            "hr2_1d_max_dE": float(o_hr2["max_energy_increase"]),
            "hr2_2d_min_h": float(o_iso_j["min_h_ever"]),
            "hr2_2d_max_dq": float(o_iso_j["max_dry_q_ever"]),
            "hr2_2d_mass_err": mass_err_2dj,
            "hr2_2d_max_dE": float(o_iso_j["max_energy_increase"]),
            "hr2_2d_sym": sym_2dj,
            "spread_2d_iso": spread_iso,
            "spread_2d_unc": spread_unc,
        },
        "arrays": {
            "sheet1d_x": xc_s, "sheet1d_b": bc_s, "sheet1d_h0": h0c_s, "sheet1d_h_ref": href_sh,
            "sheet1d_h_rus": os_rus["h"], "sheet1d_h_aphll": os_aph["h"], "sheet1d_h_mhll": os_mhl["h"],
            "sheet1d_h_hr2": os_hr2["h"],
            "joint1d_x": xc, "joint1d_b": bc, "joint1d_h0": h0c, "joint1d_h_ref": href_j,
            "joint1d_h_rus": o_rus["h"], "joint1d_h_aphll": o_aph["h"], "joint1d_h_mhll": o_mhl["h"],
            "joint1d_h_hr2": o_hr2["h"],
            "joint2d_X": Xj, "joint2d_Y": Yj, "joint2d_h_iso": o_iso_j["h"], "joint2d_h_unc": o_unc_j["h"],
            "joint2d_r": r_prof,
            "joint2d_iso_0": iso_rays["0"], "joint2d_iso_30": iso_rays["30"], "joint2d_iso_45": iso_rays["45"],
            "joint2d_unc_0": unc_rays["0"], "joint2d_unc_30": unc_rays["30"], "joint2d_unc_45": unc_rays["45"],
        },
    }


def run_work_precision_study() -> dict:
    """精度–耗时与实现无关工作量 (Work-Precision)：记录 CPU 耗时、时间步数与界面通量计算次数。"""
    Ns = [40, 80, 160, 320]

    def _time_run(fn) -> tuple[dict, float]:
        out = fn()
        ts = []
        for _ in range(3):
            t0 = time.perf_counter()
            out = fn()
            ts.append(time.perf_counter() - t0)
        return out, float(np.median(ts))

    def _init_st(N: int):
        dx = 10.0 / N
        x = (np.arange(N) + 0.5) * dx
        b = -0.05 * x + 0.15 * np.exp(-2.0 * (x - 5.0) ** 2)
        h0 = 0.10 + 0.35 * np.exp(-1.5 * (x - 3.5) ** 2)
        return dx, b, h0, np.zeros(N)

    dxrs, brs, h0rs, q0rs = _init_st(640)
    ref_st = solve_1d_muscl_hll(h0rs, q0rs, brs, dxrs, 4.0, 2.5, "transmissive", cfl=0.38)["h"]

    methods = ("rus", "aphll", "mhll", "hr1", "hr2", "h05")
    wp = {"N": Ns, "stiff": {m: {"err": [], "cpu_ms": [], "steps": [], "flux_evals": []} for m in methods}}

    for N in Ns:
        dx, b, h0, q0 = _init_st(N)
        hr = _downsample(ref_st, 640 // N)
        calls = {
            "rus": lambda: solve_1d_baseline_rusanov(h0, q0, b, dx, 4.0, 2.5, "transmissive"),
            "aphll": lambda: solve_1d_ap_hll(h0, q0, b, dx, 4.0, 2.5, "transmissive"),
            "mhll": lambda: solve_1d_muscl_hll(h0, q0, b, dx, 4.0, 2.5, "transmissive"),
            "hr1": lambda: solve_1d_ap_suliciu(h0, q0, b, dx, 4.0, 2.5, "transmissive", order=1, cfl=CFL_CERT),
            "hr2": lambda: solve_1d_ap_suliciu(h0, q0, b, dx, 4.0, 2.5, "transmissive", order=2, cfl=CFL_CERT),
            "h05": lambda: solve_1d_ap_suliciu(h0, q0, b, dx, 4.0, 2.5, "transmissive", order=2, cfl=CFL_CERT, sharp_hi=True, entropy_cert=True),
        }
        for m, fn in calls.items():
            o, sec = _time_run(fn)
            wp["stiff"][m]["err"].append(_rel_l1(o["h"], hr))
            wp["stiff"][m]["cpu_ms"].append(round(1000.0 * sec, 3))
            wp["stiff"][m]["steps"].append(int(o["n_steps"]))
            wp["stiff"][m]["flux_evals"].append(int(o["flux_evals"]))
    return wp


def run_energy_and_steep_step_test() -> dict:
    """严格在 CFL <= 0.40（满足定理 3.4(1) & 定理 4.2 波扇条件）下审计能量耗散、陡坎 O(CFL^2) 残差与平底双溃坝 HR2-EC。"""
    N = 120
    dx = 10.0 / N
    x = (np.arange(N) + 0.5) * dx
    b = np.zeros(N)
    h = np.where(x < 5.0, 1.0, 0.0)
    q = np.zeros(N)
    times = [0.0]
    E_hr2 = [float(np.sum(cell_energy_1d(h, q, b, G)) * dx)]
    E_hr1 = [E_hr2[0]]
    h1, q1 = h.copy(), q.copy()
    h2, q2 = h.copy(), q.copy()
    for step in range(1, 17):
        dt_chunk = 0.05
        o1 = solve_1d_ap_suliciu(h1, q1, b, dx, dt_chunk, 0.05, "reflective", order=1, cfl=CFL_CERT)
        o2 = solve_1d_ap_suliciu(h2, q2, b, dx, dt_chunk, 0.05, "reflective", order=2, cfl=CFL_CERT)
        h1, q1 = o1["h"], o1["q"]
        h2, q2 = o2["h"], o2["q"]
        times.append(step * dt_chunk)
        E_hr1.append(float(np.sum(cell_energy_1d(h1, q1, b, G)) * dx))
        E_hr2.append(float(np.sum(cell_energy_1d(h2, q2, b, G)) * dx))

    # 陡坎能量残差压力测试：采用严格二分 CFL 序列 {0.40, 0.20, 0.10, 0.05}
    N_s = 80
    dx_s = 10.0 / N_s
    x_s = (np.arange(N_s) + 0.5) * dx_s
    b_step = np.where((x_s > 4.0) & (x_s < 6.0), 0.35, 0.0)
    h_step = np.maximum(0.9 - b_step, 0.0)
    q_step = h_step * 2.5
    cfls = [0.40, 0.20, 0.10, 0.05]
    step_dE_n0_hr1, step_dE_n0_hr2, step_dE_n05_hr2 = [], [], []
    E0_step = float(np.sum(cell_energy_1d(h_step, q_step, b_step, G)))
    for cfl in cfls:
        o1_0 = solve_1d_ap_suliciu(h_step, q_step, b_step, dx_s, 0.3, 0.0, "periodic", order=1, cfl=cfl)
        o2_0 = solve_1d_ap_suliciu(h_step, q_step, b_step, dx_s, 0.3, 0.0, "periodic", order=2, cfl=cfl)
        o2_f = solve_1d_ap_suliciu(h_step, q_step, b_step, dx_s, 0.3, 0.05, "periodic", order=2, cfl=cfl)
        step_dE_n0_hr1.append(o1_0["max_energy_increase"] / E0_step)
        step_dE_n0_hr2.append(o2_0["max_energy_increase"] / E0_step)
        step_dE_n05_hr2.append(o2_f["max_energy_increase"] / E0_step)

    # 陡坎变床 HR2-EC / H05 后验熵认证审计 (CFL=0.38, n=0 与 n=0.05)
    o_st_ec0 = solve_1d_ap_suliciu(h_step, q_step, b_step, dx_s, 0.3, 0.0, "periodic", order=2, cfl=CFL_CERT, entropy_cert=True)
    o_st_h50 = solve_1d_ap_suliciu(h_step, q_step, b_step, dx_s, 0.3, 0.0, "periodic", order=2, cfl=CFL_CERT, sharp_hi=True, entropy_cert=True)
    o_st_ecf = solve_1d_ap_suliciu(h_step, q_step, b_step, dx_s, 0.3, 0.05, "periodic", order=2, cfl=CFL_CERT, entropy_cert=True)
    o_st_h5f = solve_1d_ap_suliciu(h_step, q_step, b_step, dx_s, 0.3, 0.05, "periodic", order=2, cfl=CFL_CERT, sharp_hi=True, entropy_cert=True)
    steep_ec_audit = {
        "n0_hr2_ec_strict": int(o_st_ec0["ec_strict_steps"]),
        "n0_hr2_ec_tol": int(o_st_ec0["ec_tol_steps"]),
        "n0_hr2_ec_uncert": int(o_st_ec0["ec_uncertified_steps"]),
        "n0_hr2_ec_steps": int(o_st_ec0["n_steps"]),
        "n0_hr2_ec_max_dE": float(o_st_ec0["max_energy_increase"]),
        "n0_h05_strict": int(o_st_h50["ec_strict_steps"]),
        "n0_h05_tol": int(o_st_h50["ec_tol_steps"]),
        "n0_h05_uncert": int(o_st_h50["ec_uncertified_steps"]),
        "n0_h05_steps": int(o_st_h50["n_steps"]),
        "n0_h05_max_dE": float(o_st_h50["max_energy_increase"]),
        "n05_hr2_ec_strict": int(o_st_ecf["ec_strict_steps"]),
        "n05_hr2_ec_tol": int(o_st_ecf["ec_tol_steps"]),
        "n05_hr2_ec_uncert": int(o_st_ecf["ec_uncertified_steps"]),
        "n05_hr2_ec_steps": int(o_st_ecf["n_steps"]),
        "n05_h05_strict": int(o_st_h5f["ec_strict_steps"]),
        "n05_h05_tol": int(o_st_h5f["ec_tol_steps"]),
        "n05_h05_uncert": int(o_st_h5f["ec_uncertified_steps"]),
        "n05_h05_steps": int(o_st_h5f["n_steps"]),
    }

    # 平底无摩阻双干床溃坝对撞 HR2-EC 审计 (b=0, n=0, 严格 CFL=0.38 < 0.40!)
    N_f = 100
    dx_f = 10.0 / N_f
    x_f = (np.arange(N_f) + 0.5) * dx_f
    b_f = np.zeros(N_f)
    h_ddb = np.where((x_f < 2.5) | (x_f > 7.5), 1.0, 0.0)
    q_ddb = np.zeros(N_f)
    o_hr2_flat = solve_1d_ap_suliciu(h_ddb, q_ddb, b_f, dx_f, 0.6, 0.0, "reflective", order=2, cfl=CFL_CERT, entropy_cert=True)
    o_h03_flat = solve_1d_ap_suliciu(h_ddb, q_ddb, b_f, dx_f, 0.6, 0.0, "reflective", order=2, cfl=CFL_CERT, sharp_hi=True, entropy_cert=False)
    o_h05_flat = solve_1d_ap_suliciu(h_ddb, q_ddb, b_f, dx_f, 0.6, 0.0, "reflective", order=2, cfl=CFL_CERT, sharp_hi=True, entropy_cert=True)
    gams = o_h05_flat["ec_gammas"]
    flat_ec_audit = {
        "cfl": CFL_CERT,
        "hr2_ec_activations": int(o_hr2_flat["ec_activations"]),
        "hr2_ec_n_steps": int(o_hr2_flat["n_steps"]),
        "hr2_ec_max_dE": float(o_hr2_flat["max_energy_increase"]),
        "h03_raw_max_dE": float(o_h03_flat["max_energy_increase"]),
        "h05_ec_max_dE": float(o_h05_flat["max_energy_increase"]),
        "h05_ec_activations": int(o_h05_flat["ec_activations"]),
        "h05_ec_n_steps": int(o_h05_flat["n_steps"]),
        "h05_phi0_gt_tol": int(o_h05_flat["ec_phi0_gt_tol"]),
        "h05_strict_steps": int(o_h05_flat["ec_strict_steps"]),
        "h05_tol_steps": int(o_h05_flat["ec_tol_steps"]),
        "h05_uncertified_steps": int(o_h05_flat["ec_uncertified_steps"]),
        "h05_gamma_min": float(min(gams)) if gams else 1.0,
        "h05_gamma_median": float(np.median(gams)) if gams else 1.0,
        "h05_gamma_max": float(max(gams)) if gams else 1.0,
        "h05_rel_diff_h": _rel_l1(o_h05_flat["h"], o_h03_flat["h"]),
        "h05_gammas": [float(g) for g in gams],
    }

    return {
        "times": times,
        "E_hr1": E_hr1,
        "E_hr2": E_hr2,
        "cfls": cfls,
        "step_rel_dE_n0_hr1": step_dE_n0_hr1,
        "step_rel_dE_n0_hr2": step_dE_n0_hr2,
        "step_rel_dE_n05_hr2": step_dE_n05_hr2,
        "steep_ec_audit": steep_ec_audit,
        "flat_ec_audit": flat_ec_audit,
    }


def run_2d_convergence_study() -> dict:
    """二维真正 x<->y 非对称光滑周期粗糙地形全变量 (h, qx, qy) 网格加密与高摩阻自收敛研究。"""
    def _init_2d_asym(N: int, u_shift: float = 0.0, v_shift: float = 0.0):
        d = 10.0 / N
        c = (np.arange(N) + 0.5) * d
        X, Y = np.meshgrid(c, c, indexing="ij")
        # 真正非对称的地形、水深与速度场（使 qx 与 qy 互为独立验证）
        b = 0.15 * (np.sin(math.pi * X / 10.0) ** 2) * (np.sin(math.pi * Y / 10.0) ** 2) + 0.05 * np.cos(2.0 * math.pi * X / 10.0)
        h = 1.0 + 0.12 * np.cos(2.0 * math.pi * X / 10.0) * np.cos(2.0 * math.pi * Y / 10.0) + 0.04 * np.sin(2.0 * math.pi * X / 10.0) - b
        qx = h * (u_shift + 0.25 * np.sin(2.0 * math.pi * X / 10.0) + 0.08 * np.cos(2.0 * math.pi * Y / 10.0))
        qy = h * (v_shift + 0.15 * np.cos(2.0 * math.pi * Y / 10.0) - 0.10 * np.sin(2.0 * math.pi * X / 10.0))
        return d, b, h, qx, qy

    ref_cache = ROOT / "artifacts" / "ref_2d_512_asym_v4.npz"
    if ref_cache.is_file() and "--force-ref" not in sys.argv:
        zref = np.load(ref_cache)
        h256, qx256, qy256 = zref["h_256"], zref["qx_256"], zref["qy_256"]
        h512, qx512, qy512 = zref["h_512"], zref["qx_512"], zref["qy_512"]
    else:
        d256, b256, h0_256, qx0_256, qy0_256 = _init_2d_asym(256)
        r256 = solve_2d_muscl_hll(h0_256, qx0_256, qy0_256, b256, d256, d256, 0.25, 0.03, bc="periodic", cfl=0.38)
        d512, b512, h0_512, qx0_512, qy0_512 = _init_2d_asym(512)
        r512 = solve_2d_muscl_hll(h0_512, qx0_512, qy0_512, b512, d512, d512, 0.25, 0.03, bc="periodic", cfl=0.38)
        h256, qx256, qy256 = r256["h"], r256["qx"], r256["qy"]
        h512, qx512, qy512 = r512["h"], r512["qx"], r512["qy"]
        ref_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            ref_cache, h_256=h256, qx_256=qx256, qy_256=qy256, h_512=h512, qx_512=qx512, qy_512=qy512
        )

    N_ref = 512
    T_end = 0.25
    ref_unc_h = _rel_l1(h256, h512.reshape(256, 2, 256, 2).mean(axis=(1, 3)))
    ref_unc_qx = _rel_l1(qx256, qx512.reshape(256, 2, 256, 2).mean(axis=(1, 3)))
    ref_unc_qy = _rel_l1(qy256, qy512.reshape(256, 2, 256, 2).mean(axis=(1, 3)))

    Ns = [16, 32, 64, 128]
    res = {
        "N": Ns, "dx": [10.0 / n for n in Ns],
        "rusanov": [], "hr1": [], "hr2": [], "hr2_l2": [],
        "hr2_qx": [], "hr2_qy": [], "hr2_self": [],
        "ref_uncertainty": ref_unc_h, "ref_uncertainty_qx": ref_unc_qx, "ref_uncertainty_qy": ref_unc_qy,
    }
    hr2_sols = {}
    for N in Ns + [256]:
        d, b, h0, qx0, qy0 = _init_2d_asym(N)
        o_2 = solve_2d_ap_suliciu(h0, qx0, qy0, b, d, d, T_end, 0.03, bc="periodic", order=2, cfl=CFL_CERT)
        hr2_sols[N] = o_2["h"]
        if N in Ns:
            fac = N_ref // N
            hr = h512.reshape(N, fac, N, fac).mean(axis=(1, 3))
            qxr = qx512.reshape(N, fac, N, fac).mean(axis=(1, 3))
            qyr = qy512.reshape(N, fac, N, fac).mean(axis=(1, 3))
            o_rus = solve_2d_baseline_rusanov(h0, qx0, qy0, b, d, d, T_end, 0.03, bc="periodic")
            o_1 = solve_2d_ap_suliciu(h0, qx0, qy0, b, d, d, T_end, 0.03, bc="periodic", order=1, cfl=CFL_CERT)
            res["rusanov"].append(_rel_l1(o_rus["h"], hr))
            res["hr1"].append(_rel_l1(o_1["h"], hr))
            res["hr2"].append(_rel_l1(o_2["h"], hr))
            res["hr2_l2"].append(_rel_l2(o_2["h"], hr))
            res["hr2_qx"].append(_rel_l1(o_2["qx"], qxr))
            res["hr2_qy"].append(_rel_l1(o_2["qy"], qyr))

    for N in Ns:
        res["hr2_self"].append(_rel_l1(hr2_sols[N], hr2_sols[2 * N].reshape(N, 2, N, 2).mean(axis=(1, 3))))

    for k in ("rusanov", "hr1", "hr2", "hr2_l2", "hr2_qx", "hr2_qy", "hr2_self"):
        res[f"rates_{k}"] = _rates(res[k])

    high_n_2d = {}
    for n_val in (0.20, 0.50):
        sols = {}
        for N2 in (16, 32, 64, 128):
            d, b, h0, qx0, qy0 = _init_2d_asym(N2, u_shift=0.40, v_shift=0.25)
            o2 = solve_2d_ap_suliciu(h0, qx0, qy0, b, d, d, 0.25, n_val, bc="periodic", order=2, cfl=CFL_CERT)
            sols[N2] = (o2["h"], o2["qx"], o2["qy"])
        entry = {"N": [16, 32, 64]}
        for idx, vname in enumerate(("h", "qx", "qy")):
            errs = [_rel_l1(sols[N2][idx], sols[2 * N2][idx].reshape(N2, 2, N2, 2).mean(axis=(1, 3))) for N2 in (16, 32, 64)]
            entry[vname] = errs
            entry[f"rates_{vname}"] = _rates(errs)
        high_n_2d[f"{n_val:.2f}"] = entry
    res["high_n_self"] = high_n_2d
    return res


def run_2d_benchmarks() -> dict:
    """运行 2D 六大基准（含 2D V 型粗糙汇水区现实地形 + 椭圆土丘 200x100 独立细网格参考解）。"""
    # (1) 2D 静水孤岛
    nx1 = ny1 = 48
    dx1 = dy1 = 10.0 / nx1
    x1 = (np.arange(nx1) + 0.5) * dx1
    X1, Y1 = np.meshgrid(x1, x1, indexing="ij")
    b_wb = 1.35 * np.exp(-0.6 * ((X1 - 5.0) ** 2 + (Y1 - 5.0) ** 2))
    h_wb0 = np.maximum(1.0 - b_wb, 0.0)
    z1 = np.zeros_like(h_wb0)
    out_wb = solve_2d_ap_suliciu(h_wb0, z1, z1, b_wb, dx1, dy1, 0.3, manning_n=0.2, bc="reflective", order=2, cfl=CFL_CERT)
    wb2d_h_err = float(np.max(np.abs(out_wb["h"] - h_wb0)))
    wb2d_q_err = float(max(np.max(np.abs(out_wb["qx"])), np.max(np.abs(out_wb["qy"]))))

    # (2) 2D 45° 刚性坡面漫流 (64^2 vs 独立 256^2 Strang 2D MUSCL-HLL 参考解)
    def _init_2d_ap(N: int):
        d = 10.0 / N
        c = (np.arange(N) + 0.5) * d
        X, Y = np.meshgrid(c, c, indexing="ij")
        b = -0.035 * (X + Y) + 0.12 * np.exp(-0.8 * ((X - 5.5) ** 2 + (Y - 5.5) ** 2))
        h = 0.08 + 0.32 * np.exp(-0.8 * ((X - 3.5) ** 2 + (Y - 3.5) ** 2))
        z = np.zeros_like(h)
        return X, Y, d, b, h, z

    T_ap2d = 3.0
    ap_ref_cache = ROOT / "artifacts" / "ref_2d_ap_256_v2.npz"
    if ap_ref_cache.is_file() and "--force-ref" not in sys.argv:
        z_ap = np.load(ap_ref_cache)
        h_ap_128, h_ap_256 = z_ap["h_128"], z_ap["h_256"]
    else:
        _, _, d128, b128, h128, z128 = _init_2d_ap(128)
        h_ap_128 = solve_2d_muscl_hll(h128, z128, z128, b128, d128, d128, T_ap2d, manning_n=2.5, bc="transmissive", cfl=0.38)["h"]
        _, _, d256, b256, h256, z256 = _init_2d_ap(256)
        h_ap_256 = solve_2d_muscl_hll(h256, z256, z256, b256, d256, d256, T_ap2d, manning_n=2.5, bc="transmissive", cfl=0.38)["h"]
        ap_ref_cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(ap_ref_cache, h_128=h_ap_128, h_256=h_ap_256)

    ap2d_ref_uncert = _rel_l1(h_ap_128, h_ap_256.reshape(128, 2, 128, 2).mean(axis=(1, 3)))

    N2_c = 64
    Xc, Yc, dxc, bc_2d, h0c, zc = _init_2d_ap(N2_c)
    t0 = time.perf_counter()
    out_ap2d_hr2 = solve_2d_ap_suliciu(h0c, zc, zc, bc_2d, dxc, dxc, T_ap2d, manning_n=2.5, bc="transmissive", order=2, cfl=CFL_CERT, isotropic=True)
    out_ap2d_aniso = solve_2d_ap_suliciu(h0c, zc, zc, bc_2d, dxc, dxc, T_ap2d, manning_n=2.5, bc="transmissive", order=2, cfl=CFL_CERT, isotropic=False)
    out_ap2d_rus = solve_2d_baseline_rusanov(h0c, zc, zc, bc_2d, dxc, dxc, T_ap2d, manning_n=2.5, bc="transmissive")
    out_ap2d_mhll = solve_2d_muscl_hll(h0c, zc, zc, bc_2d, dxc, dxc, T_ap2d, manning_n=2.5, bc="transmissive")
    t_ap2d = time.perf_counter() - t0

    h_ap2d_ref = h_ap_256.reshape(N2_c, 4, N2_c, 4).mean(axis=(1, 3))
    err_2d_ap_rus = _rel_l1(out_ap2d_rus["h"], h_ap2d_ref)
    err_2d_ap_mhll = _rel_l1(out_ap2d_mhll["h"], h_ap2d_ref)
    err_2d_ap_aniso = _rel_l1(out_ap2d_aniso["h"], h_ap2d_ref)
    err_2d_ap_hr2 = _rel_l1(out_ap2d_hr2["h"], h_ap2d_ref)
    sym_2d_ap_hr2 = float(np.max(np.abs(out_ap2d_hr2["h"] - out_ap2d_hr2["h"].T)))

    # (3) 有限网格全角度 (theta = 0, 10, ..., 90 deg) + 多网格 (N=32, 48, 64, 96) 旋转各向异性收敛检验
    dense_angles = list(range(0, 91, 10))

    def _interp_rot_grid(H: np.ndarray, d_g: float, r_arr: np.ndarray, ang: float) -> np.ndarray:
        rad = math.radians(ang)
        vals = np.zeros_like(r_arr)
        for k, rv in enumerate(r_arr):
            fi, fj = (5.0 + rv * math.cos(rad)) / d_g - 0.5, (5.0 + rv * math.sin(rad)) / d_g - 0.5
            i0, j0 = int(math.floor(fi)), int(math.floor(fj))
            tx, ty = fi - i0, fj - j0
            vals[k] = (
                (1 - tx) * (1 - ty) * H[i0, j0]
                + tx * (1 - ty) * H[i0 + 1, j0]
                + (1 - tx) * ty * H[i0, j0 + 1]
                + tx * ty * H[i0 + 1, j0 + 1]
            )
        return vals

    rot_grid_Ns = [32, 48, 64, 96]
    rot_e_aniso_iso, rot_e_aniso_unc = [], []
    rot_iso_rays, rot_unc_rays = {}, {}
    rot_iso_lo = rot_iso_hi = rot_unc_lo = rot_unc_hi = None
    r_rot_grid = np.linspace(0.0, 3.2, 65)
    Xr = Yr = o_rot_iso = o_rot_aniso = None
    rot_aniso_err_iso = rot_aniso_err_uncoupled = 0.0
    for N_r in rot_grid_Ns:
        d_r = 10.0 / N_r
        c_r = (np.arange(N_r) + 0.5) * d_r
        X_tmp, Y_tmp = np.meshgrid(c_r, c_r, indexing="ij")
        h_r0 = 0.08 + 0.35 * np.exp(-0.9 * ((X_tmp - 5.0) ** 2 + (Y_tmp - 5.0) ** 2))
        z_r = np.zeros_like(h_r0)
        oi = solve_2d_ap_suliciu(h_r0, z_r, z_r, z_r, d_r, d_r, 1.5, manning_n=2.5, bc="reflective", order=2, cfl=CFL_CERT, isotropic=True)
        ou = solve_2d_ap_suliciu(h_r0, z_r, z_r, z_r, d_r, d_r, 1.5, manning_n=2.5, bc="reflective", order=2, cfl=CFL_CERT, isotropic=False)
        vi_all = [float(_interp_rot_grid(oi["h"], d_r, np.array([1.5]), a)[0]) for a in dense_angles]
        vu_all = [float(_interp_rot_grid(ou["h"], d_r, np.array([1.5]), a)[0]) for a in dense_angles]
        ei = float((max(vi_all) - min(vi_all)) / np.mean(vi_all))
        eu = float((max(vu_all) - min(vu_all)) / np.mean(vu_all))
        rot_e_aniso_iso.append(ei)
        rot_e_aniso_unc.append(eu)
        if N_r == 48:
            Xr, Yr, o_rot_iso, o_rot_aniso = X_tmp, Y_tmp, oi, ou
            rot_iso_rays = {str(a): _interp_rot_grid(oi["h"], d_r, r_rot_grid, a) for a in (0, 30, 45)}
            rot_unc_rays = {str(a): _interp_rot_grid(ou["h"], d_r, r_rot_grid, a) for a in (0, 30, 45)}
            all_iso_rays = [_interp_rot_grid(oi["h"], d_r, r_rot_grid, a) for a in dense_angles]
            all_unc_rays = [_interp_rot_grid(ou["h"], d_r, r_rot_grid, a) for a in dense_angles]
            rot_iso_lo = np.minimum.reduce(all_iso_rays)
            rot_iso_hi = np.maximum.reduce(all_iso_rays)
            rot_unc_lo = np.minimum.reduce(all_unc_rays)
            rot_unc_hi = np.maximum.reduce(all_unc_rays)
            rot_aniso_err_iso = ei
            rot_aniso_err_uncoupled = eu

    # (4) 2D 干床径向溃坝绕出露孤岛 + 曼宁摩阻 (n=0.05) + 能量演化曲线
    N3 = 64
    dx3 = 10.0 / N3
    c3 = (np.arange(N3) + 0.5) * dx3
    X3, Y3 = np.meshgrid(c3, c3, indexing="ij")
    b3 = 0.85 * np.exp(-1.5 * ((X3 - 6.8) ** 2 + (Y3 - 5.0) ** 2))
    r2_dam = (X3 - 3.5) ** 2 + (Y3 - 5.0) ** 2
    h3_0 = np.where(r2_dam < 1.6 ** 2, np.maximum(1.2 - b3, 0.0), 0.0)
    z3 = np.zeros_like(h3_0)
    dam2d_times = [0.0]
    dam2d_E = [float(np.sum(cell_energy_2d(h3_0, z3, z3, b3, G)) * dx3 * dx3)]
    h_d, qx_d, qy_d = h3_0.copy(), z3.copy(), z3.copy()
    min_h_d, max_dq_d, max_dE_d, retries_d = float(np.min(h_d)), 0.0, 0.0, 0
    for k in range(1, 14):
        dt_c = 0.05
        od = solve_2d_ap_suliciu(h_d, qx_d, qy_d, b3, dx3, dx3, dt_c, manning_n=0.05, bc="reflective", order=2, cfl=CFL_CERT)
        h_d, qx_d, qy_d = od["h"], od["qx"], od["qy"]
        min_h_d = min(min_h_d, float(od["min_h_ever"]))
        max_dq_d = max(max_dq_d, float(od["max_dry_q_ever"]))
        max_dE_d = max(max_dE_d, float(od["max_energy_increase"]))
        retries_d += int(od["cfl_retries"])
        dam2d_times.append(round(k * dt_c, 4))
        dam2d_E.append(float(np.sum(cell_energy_2d(h_d, qx_d, qy_d, b3, G)) * dx3 * dx3))
    mass_err_2d = abs(float(np.sum(h_d) - np.sum(h3_0))) / float(np.sum(h3_0))
    sym_y_2d = float(np.max(np.abs(h_d - h_d[:, ::-1])))

    # (5) 2D 椭圆粗糙凸起微扰动传播 (100x50 + 独立 200x100 细网格参考解定量校验)
    def _init_ellip(nx_e: int, ny_e: int):
        dx_e, dy_e = 2.0 / nx_e, 1.0 / ny_e
        xe = (np.arange(nx_e) + 0.5) * dx_e
        ye = (np.arange(ny_e) + 0.5) * dy_e
        Xe, Ye = np.meshgrid(xe, ye, indexing="ij")
        be = 0.8 * np.exp(-5.0 * (Xe - 0.9) ** 2 - 50.0 * (Ye - 0.5) ** 2)
        eta_e0 = 1.0 + 0.01 * _boxcar_cell_avg(Xe, dx_e, 0.05, 0.15)
        he0 = eta_e0 - be
        return Xe, Ye, dx_e, dy_e, be, he0, np.zeros_like(he0)

    ellip_cache = ROOT / "artifacts" / "ref_2d_ellip_200_v4.npz"
    if ellip_cache.is_file() and "--force-ref" not in sys.argv:
        zel = np.load(ellip_cache)
        eta_ref_005, eta_ref_250 = zel["eta_005"], zel["eta_250"]
    else:
        _, _, dxf_e, dyf_e, bef, hef0, zef0 = _init_ellip(200, 100)
        rf005 = solve_2d_muscl_hll(hef0, zef0, zef0, bef, dxf_e, dyf_e, 0.36, 0.05, bc="transmissive", cfl=0.38)
        rf250 = solve_2d_muscl_hll(hef0, zef0, zef0, bef, dxf_e, dyf_e, 0.36, 2.50, bc="transmissive", cfl=0.38)
        eta_ref_005 = (rf005["h"] + bef).reshape(100, 2, 50, 2).mean(axis=(1, 3))
        eta_ref_250 = (rf250["h"] + bef).reshape(100, 2, 50, 2).mean(axis=(1, 3))
        np.savez_compressed(ellip_cache, eta_005=eta_ref_005, eta_250=eta_ref_250)

    Xe, Ye, dx_e, dy_e, be, he0, ze0 = _init_ellip(100, 50)
    oe_005 = solve_2d_ap_suliciu(he0, ze0, ze0, be, dx_e, dy_e, 0.36, 0.05, bc="transmissive", order=2, cfl=CFL_CERT)
    oe_250 = solve_2d_ap_suliciu(he0, ze0, ze0, be, dx_e, dy_e, 0.36, 2.50, bc="transmissive", order=2, cfl=CFL_CERT)
    # 100x50 vs 200x100 MUSCL-HLL reference discretization uncertainty on the same perturbation metric
    om_e005 = solve_2d_muscl_hll(he0, ze0, ze0, be, dx_e, dy_e, 0.36, 0.05, bc="transmissive", cfl=0.38)
    om_e250 = solve_2d_muscl_hll(he0, ze0, ze0, be, dx_e, dy_e, 0.36, 2.50, bc="transmissive", cfl=0.38)
    eta_m005 = om_e005["h"] + be
    eta_m250 = om_e250["h"] + be
    eta_e005 = oe_005["h"] + be
    eta_e250 = oe_250["h"] + be
    ellip_sym_005 = float(np.max(np.abs(eta_e005 - eta_e005[:, ::-1])))
    ellip_sym_250 = float(np.max(np.abs(eta_e250 - eta_e250[:, ::-1])))
    ellip_peak_005 = float(np.max(np.abs(eta_e005 - 1.0)))
    ellip_peak_250 = float(np.max(np.abs(eta_e250 - 1.0)))
    ellip_ref_peak_005 = float(np.max(np.abs(eta_ref_005 - 1.0)))
    ellip_ref_peak_250 = float(np.max(np.abs(eta_ref_250 - 1.0)))
    ellip_err_005 = _rel_l1(eta_e005 - 1.0, eta_ref_005 - 1.0)
    ellip_err_250 = _rel_l1(eta_e250 - 1.0, eta_ref_250 - 1.0)
    ellip_abs_l1_005 = float(np.mean(np.abs(eta_e005 - eta_ref_005)))
    ellip_abs_l1_250 = float(np.mean(np.abs(eta_e250 - eta_ref_250)))
    ellip_abs_linf_005 = float(np.max(np.abs(eta_e005 - eta_ref_005)))
    ellip_abs_linf_250 = float(np.max(np.abs(eta_e250 - eta_ref_250)))
    ellip_rel_h_005 = _rel_l1(oe_005["h"], eta_ref_005 - be)
    ellip_rel_h_250 = _rel_l1(oe_250["h"], eta_ref_250 - be)
    ellip_ref_uncert_005 = _rel_l1(eta_m005 - 1.0, eta_ref_005 - 1.0)
    ellip_ref_uncert_250 = _rel_l1(eta_m250 - 1.0, eta_ref_250 - 1.0)

    # (6) 2D 现实米级 V 型粗糙汇水区漫流 (80x80 on [0,400]^2 m, dx=5m, n=0.08, 薄水层+干脊+主河道)
    N_vc = 80
    L_vc = 400.0
    d_vc = L_vc / N_vc
    c_vc = (np.arange(N_vc) + 0.5) * d_vc
    Xvc, Yvc = np.meshgrid(c_vc, c_vc, indexing="ij")
    # 经典 V 型汇水区：两侧 5% 边坡汇入 x=200m 中心河道（2% 纵坡）+ 干脊与微地形起伏
    b_vc = 0.05 * np.abs(Xvc - 200.0) + 0.02 * (400.0 - Yvc)
    # 初始薄层降雨径流带分布在两坡中上部（两侧干脊与下游主槽初态全干）
    h0_vc = np.where((Yvc > 160.0) & (Yvc < 360.0) & (np.abs(Xvc - 200.0) < 160.0), 0.04, 0.0)
    z_vc = np.zeros_like(h0_vc)
    o_vc_hr2 = solve_2d_ap_suliciu(h0_vc, z_vc, z_vc, b_vc, d_vc, d_vc, 60.0, manning_n=0.08, bc="reflective", order=2, cfl=CFL_CERT, isotropic=True)
    o_vc_rus = solve_2d_baseline_rusanov(h0_vc, z_vc, z_vc, b_vc, d_vc, d_vc, 60.0, manning_n=0.08, bc="reflective")
    vc_mass_err = abs(float(np.sum(o_vc_hr2["h"]) - np.sum(h0_vc))) / float(np.sum(h0_vc))
    vc_sym_x = float(np.max(np.abs(o_vc_hr2["h"] - o_vc_hr2["h"][::-1, :])))

    return {
        "wb2d_h_err": wb2d_h_err,
        "wb2d_q_err": wb2d_q_err,
        "ap2d_X": Xc, "ap2d_Y": Yc, "ap2d_b": bc_2d, "ap2d_h0": h0c,
        "ap2d_h_ref": h_ap2d_ref, "ap2d_h_hr2": out_ap2d_hr2["h"], "ap2d_h_aniso": out_ap2d_aniso["h"],
        "ap2d_h_rus": out_ap2d_rus["h"], "ap2d_h_mhll": out_ap2d_mhll["h"],
        "ap2d_ref_uncert": ap2d_ref_uncert,
        "err_2d_ap_rus": err_2d_ap_rus,
        "err_2d_ap_mhll": err_2d_ap_mhll,
        "err_2d_ap_aniso": err_2d_ap_aniso,
        "err_2d_ap_hr2": err_2d_ap_hr2,
        "sym_2d_ap_hr2": sym_2d_ap_hr2,
        "rot_aniso_err_iso": rot_aniso_err_iso,
        "rot_aniso_err_uncoupled": rot_aniso_err_uncoupled,
        "rot_grid_Ns": rot_grid_Ns,
        "rot_e_aniso_iso": rot_e_aniso_iso,
        "rot_e_aniso_unc": rot_e_aniso_unc,
        "rot_X": Xr, "rot_Y": Yr, "rot_h_iso": o_rot_iso["h"], "rot_h_unc": o_rot_aniso["h"],
        "rot_r": r_rot_grid,
        "rot_iso_0": rot_iso_rays["0"], "rot_iso_30": rot_iso_rays["30"], "rot_iso_45": rot_iso_rays["45"],
        "rot_unc_0": rot_unc_rays["0"], "rot_unc_30": rot_unc_rays["30"], "rot_unc_45": rot_unc_rays["45"],
        "rot_iso_lo": rot_iso_lo, "rot_iso_hi": rot_iso_hi,
        "rot_unc_lo": rot_unc_lo, "rot_unc_hi": rot_unc_hi,
        "t_ap2d_sec": t_ap2d,
        "dam2d_X": X3, "dam2d_Y": Y3, "dam2d_b": b3, "dam2d_h0": h3_0,
        "dam2d_h": h_d, "dam2d_qx": qx_d, "dam2d_qy": qy_d,
        "dam2d_times": dam2d_times, "dam2d_E": dam2d_E,
        "dam2d_min_h": min_h_d, "dam2d_max_dry_q": max_dq_d,
        "dam2d_mass_err": mass_err_2d, "dam2d_max_dE": max_dE_d,
        "dam2d_sym_y": sym_y_2d, "dam2d_cfl_retries": retries_d,
        "ellip_X": Xe, "ellip_Y": Ye, "ellip_b": be,
        "ellip_eta_005": eta_e005, "ellip_eta_250": eta_e250,
        "ellip_sym_005": ellip_sym_005, "ellip_sym_250": ellip_sym_250,
        "ellip_peak_005": ellip_peak_005, "ellip_peak_250": ellip_peak_250,
        "ellip_ref_peak_005": ellip_ref_peak_005, "ellip_ref_peak_250": ellip_ref_peak_250,
        "ellip_err_005": ellip_err_005, "ellip_err_250": ellip_err_250,
        "ellip_abs_l1_005": ellip_abs_l1_005, "ellip_abs_l1_250": ellip_abs_l1_250,
        "ellip_abs_linf_005": ellip_abs_linf_005, "ellip_abs_linf_250": ellip_abs_linf_250,
        "ellip_rel_h_005": ellip_rel_h_005, "ellip_rel_h_250": ellip_rel_h_250,
        "ellip_ref_uncert_005": ellip_ref_uncert_005, "ellip_ref_uncert_250": ellip_ref_uncert_250,
        "vc_X": Xvc, "vc_Y": Yvc, "vc_b": b_vc, "vc_h_hr2": o_vc_hr2["h"], "vc_h_rus": o_vc_rus["h"],
        "vc_min_h": float(o_vc_hr2["min_h_ever"]), "vc_max_dq": float(o_vc_hr2["max_dry_q_ever"]),
        "vc_mass_err": vc_mass_err, "vc_sym_x": vc_sym_x, "vc_max_dE": float(o_vc_hr2["max_energy_increase"]),
        "vc_chan_max_hr2": float(np.max(o_vc_hr2["h"][N_vc // 2, :])),
        "vc_chan_max_rus": float(np.max(o_vc_rus["h"][N_vc // 2, :])),
    }


def _fmt_sci(val: float, digits: int = 1) -> str:
    if abs(val) == 0.0:
        return "0"
    s = f"{val:.{digits}e}"
    mant, exp = s.split("e")
    return f"{mant} \\times 10^{{{int(exp)}}}"


def _write_tex_artifacts(
    conv: dict, conv_hn: dict, conv2d: dict, eng: dict, b2d: dict, ec_stats: dict, b1d: dict,
    joint: dict, ap_sw: dict, wp: dict, xreg: dict,
) -> None:
    gen_dir = ROOT / "report" / "generated"
    gen_dir.mkdir(parents=True, exist_ok=True)
    acts = ec_stats["activations_by_case"]
    phi0_gt = ec_stats["phi0_gt_tol_by_case"]
    fec = eng["flat_ec_audit"]
    hn02 = conv_hn["cases"]["0.20"]
    hn05 = conv_hn["cases"]["0.50"]
    c2_02 = conv2d["high_n_self"]["0.20"]
    c2_05 = conv2d["high_n_self"]["0.50"]
    jm = joint["metrics"]
    bm = ap_sw["barenblatt_metrics"]

    macros = [
        "% Auto-generated by tools/run_paper_experiments.py — DO NOT EDIT MANUALLY",
        f"\\newcommand{{\\BaseComposite}}{{{b1d['rus_composite']:.6f}}}",
        f"\\newcommand{{\\APHLLComposite}}{{{b1d['aphll_composite']:.6f}}}",
        f"\\newcommand{{\\MHLLComposite}}{{{b1d['mhll_composite']:.6f}}}",
        f"\\newcommand{{\\HRoneComposite}}{{{b1d['hr1_composite']:.6f}}}",
        f"\\newcommand{{\\HRtwoComposite}}{{{b1d['hr2_composite']:.6f}}}",
        f"\\newcommand{{\\HthreeComposite}}{{{b1d['h03_composite']:.6f}}}",
        f"\\newcommand{{\\HfourComposite}}{{{b1d['h04_composite']:.6f}}}",
        f"\\newcommand{{\\HfiveComposite}}{{{b1d['h05_composite']:.6f}}}",
        f"\\newcommand{{\\RelReductionPct}}{{{100.0 * (b1d['rus_composite'] - b1d['hr2_composite']) / b1d['rus_composite']:.1f}\\%}}",
        f"\\newcommand{{\\BaseAPErr}}{{{b1d['rus']['ap_diffusive']:.4f}}}",
        f"\\newcommand{{\\BaseDBErr}}{{{b1d['rus']['dambreak_dry']:.4f}}}",
        f"\\newcommand{{\\BaseThackerErr}}{{{b1d['rus']['thacker_bowl']:.4f}}}",
        f"\\newcommand{{\\BaseSmoothErr}}{{{b1d['rus']['smooth_topo']:.4f}}}",
        f"\\newcommand{{\\APHLLAPErr}}{{{b1d['aphll']['ap_diffusive']:.4f}}}",
        f"\\newcommand{{\\MHLLAPErr}}{{{b1d['mhll']['ap_diffusive']:.4f}}}",
        f"\\newcommand{{\\HRoneAPErr}}{{{b1d['hr1']['ap_diffusive']:.4f}}}",
        f"\\newcommand{{\\HRoneDBErr}}{{{b1d['hr1']['dambreak_dry']:.4f}}}",
        f"\\newcommand{{\\HRoneThackerErr}}{{{b1d['hr1']['thacker_bowl']:.4f}}}",
        f"\\newcommand{{\\HRoneSmoothErr}}{{{b1d['hr1']['smooth_topo']:.4f}}}",
        f"\\newcommand{{\\HRtwoAPErr}}{{{b1d['hr2']['ap_diffusive']:.4f}}}",
        f"\\newcommand{{\\APGainRatio}}{{{b1d['rus']['ap_diffusive'] / b1d['hr2']['ap_diffusive']:.1f}\\times}}",
        f"\\newcommand{{\\MHLLAPGainRatio}}{{{b1d['mhll']['ap_diffusive'] / b1d['hr2']['ap_diffusive']:.1f}\\times}}",
        f"\\newcommand{{\\APHLLAPGainRatio}}{{{b1d['aphll']['ap_diffusive'] / b1d['hr2']['ap_diffusive']:.1f}\\times}}",
        f"\\newcommand{{\\MHLLDBErr}}{{{b1d['mhll']['dambreak_dry']:.4f}}}",
        f"\\newcommand{{\\MHLLThackerErr}}{{{b1d['mhll']['thacker_bowl']:.4f}}}",
        f"\\newcommand{{\\MHLLSmoothErr}}{{{b1d['mhll']['smooth_topo']:.4f}}}",
        f"\\newcommand{{\\MHLLWorstErr}}{{{b1d['mhll_worst']:.4f}}}",
        f"\\newcommand{{\\APHLLDBErr}}{{{b1d['aphll']['dambreak_dry']:.4f}}}",
        f"\\newcommand{{\\APHLLThackerErr}}{{{b1d['aphll']['thacker_bowl']:.4f}}}",
        f"\\newcommand{{\\APHLLSmoothErr}}{{{b1d['aphll']['smooth_topo']:.4f}}}",
        f"\\newcommand{{\\APHLLWorstErr}}{{{b1d['aphll_worst']:.4f}}}",
        f"\\newcommand{{\\HRtwoDBErr}}{{{b1d['hr2']['dambreak_dry']:.4f}}}",
        f"\\newcommand{{\\HRtwoThackerErr}}{{{b1d['hr2']['thacker_bowl']:.4f}}}",
        f"\\newcommand{{\\HRtwoSmoothErr}}{{{b1d['hr2']['smooth_topo']:.4f}}}",
        f"\\newcommand{{\\HRtwoWorstErr}}{{{b1d['hr2_worst']:.4f}}}",
        f"\\newcommand{{\\HRtwoWBErr}}{{{_fmt_sci(b1d['hr2_wb'])}}}",
        f"\\newcommand{{\\HRtwoCFLRetries}}{{{b1d['hr2_cfl_retries']}}}",
        f"\\newcommand{{\\StepsRus}}{{{b1d['step_counts']['rus']}}}",
        f"\\newcommand{{\\StepsAPHLL}}{{{b1d['step_counts']['aphll']}}}",
        f"\\newcommand{{\\StepsMHLL}}{{{b1d['step_counts']['mhll']}}}",
        f"\\newcommand{{\\StepsHRone}}{{{b1d['step_counts']['hr1']}}}",
        f"\\newcommand{{\\StepsHRtwo}}{{{b1d['step_counts']['hr2']}}}",
        f"\\newcommand{{\\StepsHfour}}{{{b1d['step_counts']['h04']}}}",
        f"\\newcommand{{\\StepsHfive}}{{{b1d['step_counts']['h05']}}}",
        f"\\newcommand{{\\FluxKRus}}{{{round(b1d['flux_evals']['rus'] / 1000)}}}",
        f"\\newcommand{{\\FluxKAPHLL}}{{{round(b1d['flux_evals']['aphll'] / 1000)}}}",
        f"\\newcommand{{\\FluxKMHLL}}{{{round(b1d['flux_evals']['mhll'] / 1000)}}}",
        f"\\newcommand{{\\FluxKHRone}}{{{round(b1d['flux_evals']['hr1'] / 1000)}}}",
        f"\\newcommand{{\\FluxKHRtwo}}{{{round(b1d['flux_evals']['hr2'] / 1000)}}}",
        f"\\newcommand{{\\FluxKHfour}}{{{round(b1d['flux_evals']['h04'] / 1000)}}}",
        f"\\newcommand{{\\FluxKHfive}}{{{round(b1d['flux_evals']['h05'] / 1000)}}}",
        f"\\newcommand{{\\HthreeDBErr}}{{{b1d['h03']['dambreak_dry']:.4f}}}",
        f"\\newcommand{{\\HthreeAPErr}}{{{b1d['h03']['ap_diffusive']:.4f}}}",
        f"\\newcommand{{\\HthreeThackerErr}}{{{b1d['h03']['thacker_bowl']:.4f}}}",
        f"\\newcommand{{\\HthreeSmoothErr}}{{{b1d['h03']['smooth_topo']:.4f}}}",
        f"\\newcommand{{\\HthreeWorstErr}}{{{b1d['h03_worst']:.4f}}}",
        f"\\newcommand{{\\HfourDBErr}}{{{b1d['h04']['dambreak_dry']:.4f}}}",
        f"\\newcommand{{\\HfourAPErr}}{{{b1d['h04']['ap_diffusive']:.4f}}}",
        f"\\newcommand{{\\HfourThackerErr}}{{{b1d['h04']['thacker_bowl']:.4f}}}",
        f"\\newcommand{{\\HfourSmoothErr}}{{{b1d['h04']['smooth_topo']:.4f}}}",
        f"\\newcommand{{\\HfourWorstErr}}{{{b1d['h04_worst']:.4f}}}",
        f"\\newcommand{{\\HfiveDBErr}}{{{b1d['h05']['dambreak_dry']:.4f}}}",
        f"\\newcommand{{\\HfiveAPErr}}{{{b1d['h05']['ap_diffusive']:.4f}}}",
        f"\\newcommand{{\\HfiveThackerErr}}{{{b1d['h05']['thacker_bowl']:.4f}}}",
        f"\\newcommand{{\\HfiveSmoothErr}}{{{b1d['h05']['smooth_topo']:.4f}}}",
        f"\\newcommand{{\\HfiveWorstErr}}{{{b1d['h05_worst']:.4f}}}",
        f"\\newcommand{{\\ConvOrderHRtwo}}{{{conv['rates_hr2'][-1]:.2f}}}",
        f"\\newcommand{{\\ConvOrderHRtwoQ}}{{{conv['rates_hr2_q'][-1]:.2f}}}",
        f"\\newcommand{{\\ConvOrderHRtwoSelf}}{{{conv['rates_hr2_self'][-1]:.2f}}}",
        f"\\newcommand{{\\ConvOrderHRtwoQSelf}}{{{conv['rates_hr2_q_self'][-1]:.2f}}}",
        f"\\newcommand{{\\OneDRefUncert}}{{{_fmt_sci(conv['ref_uncertainty'], 2)}}}",
        f"\\newcommand{{\\OneDRefUncertQ}}{{{_fmt_sci(conv['ref_uncertainty_q'], 2)}}}",
        f"\\newcommand{{\\ConvOrderHRone}}{{{conv['rates_hr1'][-1]:.2f}}}",
        f"\\newcommand{{\\HighNZeroTwoRateH}}{{{hn02['rates_hr2_h'][-1]:.2f}}}",
        f"\\newcommand{{\\HighNZeroTwoRateQ}}{{{hn02['rates_hr2_q'][-1]:.2f}}}",
        f"\\newcommand{{\\HighNZeroFiveRateH}}{{{hn05['rates_hr2_h'][-1]:.2f}}}",
        f"\\newcommand{{\\HighNZeroFiveRateQ}}{{{hn05['rates_hr2_q'][-1]:.2f}}}",
        f"\\newcommand{{\\NoPartZeroTwoRateH}}{{{hn02['rates_nopart_h'][-1]:.2f}}}",
        f"\\newcommand{{\\NoPartZeroTwoRateQ}}{{{hn02['rates_nopart_q'][-1]:.2f}}}",
        f"\\newcommand{{\\NoPartZeroFiveRateH}}{{{hn05['rates_nopart_h'][-1]:.2f}}}",
        f"\\newcommand{{\\NoPartZeroFiveRateQ}}{{{hn05['rates_nopart_q'][-1]:.2f}}}",
        f"\\newcommand{{\\SmallCFLFiveRateH}}{{{hn05['rates_smallcfl_h'][-1]:.2f}}}",
        f"\\newcommand{{\\SmallCFLFiveRateQ}}{{{hn05['rates_smallcfl_q'][-1]:.2f}}}",
        f"\\newcommand{{\\TwoDConvOrderHRtwo}}{{{conv2d['rates_hr2'][-1]:.2f}}}",
        f"\\newcommand{{\\TwoDConvOrderHRtwoQx}}{{{conv2d['rates_hr2_qx'][-1]:.2f}}}",
        f"\\newcommand{{\\TwoDConvOrderHRtwoQy}}{{{conv2d['rates_hr2_qy'][-1]:.2f}}}",
        f"\\newcommand{{\\TwoDConvOrderHRtwoSelf}}{{{conv2d['rates_hr2_self'][-1]:.2f}}}",
        f"\\newcommand{{\\TwoDRefUncert}}{{{_fmt_sci(conv2d['ref_uncertainty'], 2)}}}",
        f"\\newcommand{{\\TwoDConvOrderHRone}}{{{conv2d['rates_hr1'][-1]:.2f}}}",
        f"\\newcommand{{\\TwoDHighNTwoRateH}}{{{c2_02['rates_h'][-1]:.2f}}}",
        f"\\newcommand{{\\TwoDHighNTwoRateQx}}{{{c2_02['rates_qx'][-1]:.2f}}}",
        f"\\newcommand{{\\TwoDHighNTwoRateQy}}{{{c2_02['rates_qy'][-1]:.2f}}}",
        f"\\newcommand{{\\TwoDHighNFiveRateH}}{{{c2_05['rates_h'][-1]:.2f}}}",
        f"\\newcommand{{\\TwoDHighNFiveRateQx}}{{{c2_05['rates_qx'][-1]:.2f}}}",
        f"\\newcommand{{\\TwoDHighNFiveRateQy}}{{{c2_05['rates_qy'][-1]:.2f}}}",
        f"\\newcommand{{\\TwoDWBErrH}}{{{_fmt_sci(b2d['wb2d_h_err'])}}}",
        f"\\newcommand{{\\TwoDWBErrQ}}{{{_fmt_sci(b2d['wb2d_q_err'])}}}",
        f"\\newcommand{{\\TwoDAPRefUncert}}{{{_fmt_sci(b2d['ap2d_ref_uncert'], 2)}}}",
        f"\\newcommand{{\\TwoDAPRusErr}}{{{b2d['err_2d_ap_rus']:.4f}}}",
        f"\\newcommand{{\\TwoDAPMHLLErr}}{{{b2d['err_2d_ap_mhll']:.4f}}}",
        f"\\newcommand{{\\TwoDAPAnisoErr}}{{{b2d['err_2d_ap_aniso']:.4f}}}",
        f"\\newcommand{{\\TwoDAPHRtwoErr}}{{{b2d['err_2d_ap_hr2']:.4f}}}",
        f"\\newcommand{{\\TwoDAPGainRatio}}{{{b2d['err_2d_ap_rus'] / b2d['err_2d_ap_hr2']:.1f}\\times}}",
        f"\\newcommand{{\\TwoDAPMHLLGain}}{{{b2d['err_2d_ap_mhll'] / b2d['err_2d_ap_hr2']:.1f}\\times}}",
        f"\\newcommand{{\\TwoDAPAnisoGain}}{{{b2d['err_2d_ap_aniso'] / b2d['err_2d_ap_hr2']:.1f}\\times}}",
        f"\\newcommand{{\\TwoDAPSymErr}}{{{_fmt_sci(b2d['sym_2d_ap_hr2'])}}}",
        f"\\newcommand{{\\TwoDRotIsoPct}}{{{100.0 * b2d['rot_aniso_err_iso']:.2f}\\%}}",
        f"\\newcommand{{\\TwoDRotUncoupledPct}}{{{100.0 * b2d['rot_aniso_err_uncoupled']:.2f}\\%}}",
        f"\\newcommand{{\\TwoDDamMassErr}}{{{_fmt_sci(b2d['dam2d_mass_err'])}}}",
        f"\\newcommand{{\\TwoDDamSymErr}}{{{_fmt_sci(b2d['dam2d_sym_y'])}}}",
        f"\\newcommand{{\\EllipSymLowN}}{{{_fmt_sci(b2d['ellip_sym_005'])}}}",
        f"\\newcommand{{\\EllipSymHighN}}{{{_fmt_sci(b2d['ellip_sym_250'])}}}",
        f"\\newcommand{{\\EllipAmpRatio}}{{{b2d['ellip_peak_005'] / b2d['ellip_peak_250']:.1f}\\times}}",
        f"\\newcommand{{\\EllipRefAttenHighN}}{{{b2d['ellip_ref_peak_250'] / b2d['ellip_peak_250']:.1f}\\times}}",
        f"\\newcommand{{\\EllipPeakLowN}}{{{_fmt_sci(b2d['ellip_peak_005'], 2)}}}",
        f"\\newcommand{{\\EllipPeakHighN}}{{{_fmt_sci(b2d['ellip_peak_250'], 2)}}}",
        f"\\newcommand{{\\EllipRefPeakLowN}}{{{_fmt_sci(b2d['ellip_ref_peak_005'], 2)}}}",
        f"\\newcommand{{\\EllipRefPeakHighN}}{{{_fmt_sci(b2d['ellip_ref_peak_250'], 2)}}}",
        f"\\newcommand{{\\EllipPeakRetLowN}}{{{100.0 * b2d['ellip_peak_005'] / b2d['ellip_ref_peak_005']:.1f}\\%}}",
        f"\\newcommand{{\\EllipPeakRetHighN}}{{{100.0 * b2d['ellip_peak_250'] / b2d['ellip_ref_peak_250']:.1f}\\%}}",
        f"\\newcommand{{\\EllipAbsLOneLowN}}{{{_fmt_sci(b2d['ellip_abs_l1_005'], 2)}}}",
        f"\\newcommand{{\\EllipAbsLOneHighN}}{{{_fmt_sci(b2d['ellip_abs_l1_250'], 2)}}}",
        f"\\newcommand{{\\EllipAbsLInfLowN}}{{{_fmt_sci(b2d['ellip_abs_linf_005'], 2)}}}",
        f"\\newcommand{{\\EllipAbsLInfHighN}}{{{_fmt_sci(b2d['ellip_abs_linf_250'], 2)}}}",
        f"\\newcommand{{\\EllipRelHLowN}}{{{_fmt_sci(b2d['ellip_rel_h_005'], 2)}}}",
        f"\\newcommand{{\\EllipRelHHighN}}{{{_fmt_sci(b2d['ellip_rel_h_250'], 2)}}}",
        f"\\newcommand{{\\EllipRefUncertLowN}}{{{b2d['ellip_ref_uncert_005']:.2f}}}",
        f"\\newcommand{{\\EllipRefUncertHighN}}{{{b2d['ellip_ref_uncert_250']:.2f}}}",
        f"\\newcommand{{\\EllipErrLowN}}{{{b2d['ellip_err_005']:.4f}}}",
        f"\\newcommand{{\\EllipErrHighN}}{{{b2d['ellip_err_250']:.4f}}}",
        f"\\newcommand{{\\VCMassErr}}{{{_fmt_sci(b2d['vc_mass_err'])}}}",
        f"\\newcommand{{\\VCSymErr}}{{{_fmt_sci(b2d['vc_sym_x'])}}}",
        f"\\newcommand{{\\VCChanMaxHRtwo}}{{{b2d['vc_chan_max_hr2']:.4f}}}",
        f"\\newcommand{{\\VCChanMaxRus}}{{{b2d['vc_chan_max_rus']:.4f}}}",
        f"\\newcommand{{\\WPMHLLErrCoarse}}{{{wp['stiff']['mhll']['err'][0]:.4f}}}",
        f"\\newcommand{{\\WPHRtwoErrCoarse}}{{{wp['stiff']['hr2']['err'][0]:.4f}}}",
        f"\\newcommand{{\\WPMHLLErrFine}}{{{wp['stiff']['mhll']['err'][-1]:.4f}}}",
        f"\\newcommand{{\\WPHRtwoErrFine}}{{{wp['stiff']['hr2']['err'][-1]:.4f}}}",
        f"\\newcommand{{\\WPCoarseGainMHLL}}{{{wp['stiff']['mhll']['err'][0] / wp['stiff']['hr2']['err'][0]:.1f}\\times}}",
        f"\\newcommand{{\\SheetRusErr}}{{{jm['sheet_err_rus']:.4f}}}",
        f"\\newcommand{{\\SheetAPHLLErr}}{{{jm['sheet_err_aphll']:.4f}}}",
        f"\\newcommand{{\\SheetMHLLErr}}{{{jm['sheet_err_mhll']:.4f}}}",
        f"\\newcommand{{\\SheetHRtwoErr}}{{{jm['sheet_err_hr2']:.4f}}}",
        f"\\newcommand{{\\SheetGainRus}}{{{jm['sheet_err_rus'] / jm['sheet_err_hr2']:.1f}\\times}}",
        f"\\newcommand{{\\SheetGainMHLL}}{{{jm['sheet_err_mhll'] / jm['sheet_err_hr2']:.1f}\\times}}",
        f"\\newcommand{{\\JointOneDRusErr}}{{{jm['err_1d_rus']:.4f}}}",
        f"\\newcommand{{\\JointOneDAPHLL}}{{{jm['err_1d_aphll']:.4f}}}",
        f"\\newcommand{{\\JointOneDMHLL}}{{{jm['err_1d_mhll']:.4f}}}",
        f"\\newcommand{{\\JointOneDHRtwo}}{{{jm['err_1d_hr2']:.4f}}}",
        f"\\newcommand{{\\JointOneDGainRus}}{{{jm['err_1d_rus'] / jm['err_1d_hr2']:.1f}\\times}}",
        f"\\newcommand{{\\JointTwoDSpreadIso}}{{{100.0 * jm['spread_2d_iso']:.2f}\\%}}",
        f"\\newcommand{{\\JointTwoDSpreadUnc}}{{{100.0 * jm['spread_2d_unc']:.2f}\\%}}",
        f"\\newcommand{{\\JointTwoDSpreadGain}}{{{jm['spread_2d_unc'] / jm['spread_2d_iso']:.1f}\\times}}",
        f"\\newcommand{{\\JointTwoDSymErr}}{{{_fmt_sci(jm['hr2_2d_sym'])}}}",
        f"\\newcommand{{\\BBErrRus}}{{{bm['err_rus']:.4f}}}",
        f"\\newcommand{{\\BBErrAPHLL}}{{{bm['err_aphll']:.4f}}}",
        f"\\newcommand{{\\BBErrMHLL}}{{{bm['err_mhll']:.4f}}}",
        f"\\newcommand{{\\BBErrHRone}}{{{bm['err_hr1']:.4f}}}",
        f"\\newcommand{{\\BBErrHRtwo}}{{{bm['err_hr2']:.4f}}}",
        f"\\newcommand{{\\BBGainRus}}{{{bm['err_rus'] / bm['err_hr2']:.1f}\\times}}",
        f"\\newcommand{{\\BBGainMHLL}}{{{bm['err_mhll'] / bm['err_hr2']:.1f}\\times}}",
        f"\\newcommand{{\\BBRadExact}}{{{bm['R_exact']:.2f}}}",
        f"\\newcommand{{\\BBRadHRtwo}}{{{bm['R_hr2']:.2f}}}",
        f"\\newcommand{{\\BBRadRus}}{{{bm['R_rus']:.2f}}}",
        f"\\newcommand{{\\BBMassErr}}{{{_fmt_sci(bm['mass_err_hr2'])}}}",
        f"\\newcommand{{\\StepDEa}}{{{_fmt_sci(eng['step_rel_dE_n0_hr1'][0], 2)}}}",
        f"\\newcommand{{\\StepDEb}}{{{_fmt_sci(eng['step_rel_dE_n0_hr1'][1], 2)}}}",
        f"\\newcommand{{\\StepDEc}}{{{_fmt_sci(eng['step_rel_dE_n0_hr1'][2], 2)}}}",
        f"\\newcommand{{\\StepDEd}}{{{_fmt_sci(eng['step_rel_dE_n0_hr1'][3], 2)}}}",
        f"\\newcommand{{\\HRtwoECComposite}}{{{ec_stats['composite_error']:.6f}}}",
        f"\\newcommand{{\\HRtwoECDBErr}}{{{ec_stats['per_case']['dambreak_dry']:.4f}}}",
        f"\\newcommand{{\\HRtwoECAPErr}}{{{ec_stats['per_case']['ap_diffusive']:.4f}}}",
        f"\\newcommand{{\\HRtwoECThackerErr}}{{{ec_stats['per_case']['thacker_bowl']:.4f}}}",
        f"\\newcommand{{\\HRtwoECSmoothErr}}{{{ec_stats['per_case']['smooth_topo']:.4f}}}",
        f"\\newcommand{{\\HRtwoECWorstErr}}{{{max(ec_stats['per_case'].values()):.4f}}}",
        f"\\newcommand{{\\HRtwoECActivations}}{{{ec_stats['total_activations']}}}",
        f"\\newcommand{{\\HRtwoECActWB}}{{{acts.get('lake_at_rest', 0)}}}",
        f"\\newcommand{{\\HRtwoECActDB}}{{{acts.get('dambreak_dry', 0)}}}",
        f"\\newcommand{{\\HRtwoECActAP}}{{{acts.get('ap_diffusive', 0)}}}",
        f"\\newcommand{{\\HRtwoECActThacker}}{{{acts.get('thacker_bowl', 0)}}}",
        f"\\newcommand{{\\HRtwoECActSmooth}}{{{acts.get('smooth_topo', 0)}}}",
        f"\\newcommand{{\\HRtwoECPhiZeroThacker}}{{{phi0_gt.get('thacker_bowl', 0)}}}",
        f"\\newcommand{{\\HRtwoECPhiZeroTotal}}{{{sum(phi0_gt.values())}}}",
        f"\\newcommand{{\\HRtwoECTotalSteps}}{{{sum(ec_stats['n_steps_by_case'].values())}}}",
        f"\\newcommand{{\\HRtwoECStrictSteps}}{{{ec_stats['total_strict_steps']}}}",
        f"\\newcommand{{\\HRtwoECTolSteps}}{{{ec_stats['total_tol_steps']}}}",
        f"\\newcommand{{\\HRtwoECUncertSteps}}{{{ec_stats['total_uncertified_steps']}}}",
        f"\\newcommand{{\\HRtwoECStrictPct}}{{{100.0 * ec_stats['total_strict_steps'] / max(sum(ec_stats['n_steps_by_case'].values()), 1):.2f}\\%}}",
        f"\\newcommand{{\\HRtwoECTolPct}}{{{100.0 * ec_stats['total_tol_steps'] / max(sum(ec_stats['n_steps_by_case'].values()), 1):.2f}\\%}}",
        f"\\newcommand{{\\HRtwoECUncertPct}}{{{100.0 * ec_stats['total_uncertified_steps'] / max(sum(ec_stats['n_steps_by_case'].values()), 1):.2f}\\%}}",
        f"\\newcommand{{\\HRtwoECActPct}}{{{100.0 * ec_stats['total_activations'] / max(sum(ec_stats['n_steps_by_case'].values()), 1):.2f}\\%}}",
        f"\\newcommand{{\\FlatECRawMaxDE}}{{{_fmt_sci(fec['h03_raw_max_dE'], 2)}}}",
        f"\\newcommand{{\\FlatECActCount}}{{{fec['h05_ec_activations']}}}",
        f"\\newcommand{{\\FlatECStepCount}}{{{fec['h05_ec_n_steps']}}}",
        f"\\newcommand{{\\FlatECStrictSteps}}{{{fec['h05_strict_steps']}}}",
        f"\\newcommand{{\\FlatECTolSteps}}{{{fec['h05_tol_steps']}}}",
        f"\\newcommand{{\\FlatECUncertSteps}}{{{fec['h05_uncertified_steps']}}}",
        f"\\newcommand{{\\FlatECActPct}}{{{100.0 * fec['h05_ec_activations'] / max(fec['h05_ec_n_steps'], 1):.1f}\\%}}",
        f"\\newcommand{{\\FlatECGammaMin}}{{{fec['h05_gamma_min']:.4f}}}",
        f"\\newcommand{{\\FlatECGammaMed}}{{{fec['h05_gamma_median']:.4f}}}",
        f"\\newcommand{{\\FlatECRelDiff}}{{{_fmt_sci(fec['h05_rel_diff_h'], 2)}}}",
        f"\\newcommand{{\\TwoDRotIsoFinePct}}{{{100.0 * b2d['rot_e_aniso_iso'][-1]:.2f}\\%}}",
        f"\\newcommand{{\\TwoDRotUncFinePct}}{{{100.0 * b2d['rot_e_aniso_unc'][-1]:.2f}\\%}}",
        f"\\newcommand{{\\ThackerRateFine}}{{{xreg['thacker_rates_hr2'][-1]:.2f}}}",
        f"\\newcommand{{\\XPulseRetTen}}{{{[r for r in xreg['x_regime'] if abs(r['X'] - 10.0) < 1e-9][0]['pulse_retention']:.2f}}}",
    ]
    h5c = ec_stats.get("h05_core")
    if h5c:
        macros.extend([
            f"\\newcommand{{\\HfiveECStrictSteps}}{{{h5c['strict_steps']}}}",
            f"\\newcommand{{\\HfiveECTotalSteps}}{{{h5c['total_steps']}}}",
            f"\\newcommand{{\\HfiveECActivations}}{{{h5c['activations']}}}",
        ])
    sea = eng.get("steep_ec_audit")
    if sea:
        macros.extend([
            f"\\newcommand{{\\SteepECZeroStrict}}{{{sea['n0_hr2_ec_strict']}}}",
            f"\\newcommand{{\\SteepECZeroTotal}}{{{sea['n0_hr2_ec_steps']}}}",
            f"\\newcommand{{\\SteepECZeroStrictPct}}{{{100.0 * sea['n0_hr2_ec_strict'] / max(sea['n0_hr2_ec_steps'], 1):.2f}\\%}}",
            f"\\newcommand{{\\SteepECZeroUncert}}{{{sea['n0_hr2_ec_uncert']}}}",
            f"\\newcommand{{\\SteepECZeroUncertPct}}{{{100.0 * sea['n0_hr2_ec_uncert'] / max(sea['n0_hr2_ec_steps'], 1):.2f}\\%}}",
            f"\\newcommand{{\\SteepHfiveZeroStrict}}{{{sea['n0_h05_strict']}}}",
            f"\\newcommand{{\\SteepHfiveZeroTotal}}{{{sea['n0_h05_steps']}}}",
            f"\\newcommand{{\\SteepHfiveZeroUncert}}{{{sea['n0_h05_uncert']}}}",
            f"\\newcommand{{\\SteepECFricStrict}}{{{sea['n05_hr2_ec_strict']}}}",
            f"\\newcommand{{\\SteepECFricTotal}}{{{sea['n05_hr2_ec_steps']}}}",
            f"\\newcommand{{\\SteepHfiveFricStrict}}{{{sea['n05_h05_strict']}}}",
            f"\\newcommand{{\\SteepHfiveFricTotal}}{{{sea['n05_h05_steps']}}}",
        ])
    shea = jm.get("sheet_ec_audit")
    if shea:
        macros.extend([
            f"\\newcommand{{\\SheetECStrict}}{{{shea['hr2_ec_strict']}}}",
            f"\\newcommand{{\\SheetECTotal}}{{{shea['hr2_ec_steps']}}}",
            f"\\newcommand{{\\SheetHfiveStrict}}{{{shea['h05_strict']}}}",
            f"\\newcommand{{\\SheetHfiveTotal}}{{{shea['h05_steps']}}}",
        ])
    (gen_dir / "paper_metrics.tex").write_text("\n".join(macros) + "\n", encoding="utf-8")

    # 1D convergence table (n=0.03, N=40..1280)
    rows_1d = []
    for i, N in enumerate(conv["N"]):
        r_1 = "--" if i == 0 else f"{conv['rates_hr1'][i - 1]:.2f}"
        r_mh = "--" if i == 0 else f"{conv['rates_muscl_hll'][i - 1]:.2f}"
        r_2h = "--" if i == 0 else f"{conv['rates_hr2'][i - 1]:.2f}"
        r_2q = "--" if i == 0 else f"{conv['rates_hr2_q'][i - 1]:.2f}"
        r_self = "--" if i == 0 else f"{conv['rates_hr2_self'][i - 1]:.2f}"
        rows_1d.append(
            f"{N} & ${_fmt_sci(conv['hr1'][i], 2)}$ & {r_1} & ${_fmt_sci(conv['muscl_hll'][i], 2)}$ & {r_mh} & "
            f"${_fmt_sci(conv['hr2'][i], 2)}$ & {r_2h} & ${_fmt_sci(conv['hr2_q'][i], 2)}$ & {r_2q} & "
            f"${_fmt_sci(conv['hr2_self'][i], 2)}$ & {r_self} \\\\"
        )
    conv_1d_tex = (
        "\\begin{tabular}{rcccccccccc}\n\\toprule\n"
        "$N$ & \\multicolumn{2}{c}{HR1 ($h$)} & \\multicolumn{2}{c}{MUSCL--HLL ($h$)} & "
        "\\multicolumn{2}{c}{HR2 ($h$ vs.\\ ref)} & \\multicolumn{2}{c}{HR2 ($q$ vs.\\ ref)} & "
        "\\multicolumn{2}{c}{HR2 self ($h$, $N$ vs.\\ $2N$)} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n"
        " & Rel.\\ $L^1$ & Rate & Rel.\\ $L^1$ & Rate & Rel.\\ $L^1$ & Rate & Rel.\\ $L^1$ & Rate & Self $L^1$ & Rate \\\\\n"
        "\\midrule\n" + "\n".join(rows_1d) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (gen_dir / "convergence_table.tex").write_text(conv_1d_tex, encoding="utf-8")

    # 1D high-friction convergence table (n=0.20, 0.50, N=40..1280) WITH Unpartitioned Ablation!
    rows_hn = []
    for n_key in ("0.20", "0.50"):
        c = conv_hn["cases"][n_key]
        for i, N in enumerate(conv_hn["N"]):
            r_np_h = "--" if i == 0 else f"{c['rates_nopart_h'][i - 1]:.2f}"
            r_np_q = "--" if i == 0 else f"{c['rates_nopart_q'][i - 1]:.2f}"
            rh = "--" if i == 0 else f"{c['rates_hr2_h'][i - 1]:.2f}"
            rq = "--" if i == 0 else f"{c['rates_hr2_q'][i - 1]:.2f}"
            gam_s = f"{c['gamma_ap_mean'][i]:.3f}"
            n_str = f"${n_key}$" if i == 0 else ""
            rows_hn.append(
                f"{n_str} & {N} & {gam_s} & "
                f"${_fmt_sci(c['nopart_h'][i], 2)}$ & {r_np_h} & ${_fmt_sci(c['nopart_q'][i], 2)}$ & {r_np_q} & "
                f"${_fmt_sci(c['hr2_h'][i], 2)}$ & {rh} & ${_fmt_sci(c['hr2_q'][i], 2)}$ & {rq} \\\\"
            )
        if n_key == "0.20":
            rows_hn.append("\\midrule")
    conv_hn_tex = (
        "\\begin{tabular}{crccccccccc}\n\\toprule\n"
        "$n$ & $N$ & $\\overline{\\gamma^{\\mathrm{AP}}}$ & "
        "\\multicolumn{2}{c}{No-part.\\ $h$} & \\multicolumn{2}{c}{No-part.\\ $q$} & "
        "\\multicolumn{2}{c}{Dual-part.\\ HR2 $h$} & \\multicolumn{2}{c}{Dual-part.\\ HR2 $q$} \\\\\n"
        "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n"
        " & & & Rel.\\ $L^1$ & Rate & Rel.\\ $L^1$ & Rate & Rel.\\ $L^1$ & Rate & Rel.\\ $L^1$ & Rate \\\\\n"
        "\\midrule\n" + "\n".join(rows_hn) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (gen_dir / "convergence_high_n_table.tex").write_text(conv_hn_tex, encoding="utf-8")

    # 2D asymmetric convergence table (n=0.03 full h, qx, qy + self)
    rows_2d = []
    for i, N in enumerate(conv2d["N"]):
        r_1 = "--" if i == 0 else f"{conv2d['rates_hr1'][i - 1]:.2f}"
        r_2h = "--" if i == 0 else f"{conv2d['rates_hr2'][i - 1]:.2f}"
        r_2qx = "--" if i == 0 else f"{conv2d['rates_hr2_qx'][i - 1]:.2f}"
        r_2qy = "--" if i == 0 else f"{conv2d['rates_hr2_qy'][i - 1]:.2f}"
        r_self = "--" if i == 0 else f"{conv2d['rates_hr2_self'][i - 1]:.2f}"
        rows_2d.append(
            f"${N}\\times{N}$ & ${_fmt_sci(conv2d['hr1'][i], 2)}$ & {r_1} & "
            f"${_fmt_sci(conv2d['hr2'][i], 2)}$ & {r_2h} & ${_fmt_sci(conv2d['hr2_qx'][i], 2)}$ & {r_2qx} & "
            f"${_fmt_sci(conv2d['hr2_qy'][i], 2)}$ & {r_2qy} & ${_fmt_sci(conv2d['hr2_self'][i], 2)}$ & {r_self} \\\\"
        )
    conv_2d_tex = (
        "\\begin{tabular}{rcccccccccc}\n\\toprule\n"
        "Grid & \\multicolumn{2}{c}{HR1 ($h$)} & \\multicolumn{2}{c}{HR2 ($h$ vs.\\ ref)} & "
        "\\multicolumn{2}{c}{HR2 ($q_x$ vs.\\ ref)} & \\multicolumn{2}{c}{HR2 ($q_y$ vs.\\ ref)} & "
        "\\multicolumn{2}{c}{HR2 self ($h$)} \\\\\n"
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\\cmidrule(lr){8-9}\\cmidrule(lr){10-11}\n"
        " & Rel.\\ $L^1$ & Rate & Rel.\\ $L^1$ & Rate & Rel.\\ $L^1$ & Rate & Rel.\\ $L^1$ & Rate & Self $L^1$ & Rate \\\\\n"
        "\\midrule\n" + "\n".join(rows_2d) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (gen_dir / "convergence_2d_table.tex").write_text(conv_2d_tex, encoding="utf-8")

    # Barenblatt multi-N & multi-eps convergence table
    bb_rows = []
    for row in bm["grid_sweep"]:
        bb_rows.append(
            f"Grid ($\\varepsilon{{=}}0.1$) & {row['N']} & {row['n']:.1f} & "
            f"{row['err_rus']:.4f} & {row['err_mhll']:.4f} & {row['err_hr2']:.4f} & "
            f"{row['front_err_hr2']:.3f} & ${_fmt_sci(row['mass_err_hr2'], 1)}$ \\\\"
        )
    bb_rows.append("\\midrule")
    for row in bm["eps_sweep"]:
        bb_rows.append(
            f"Stiffness ($N{{=}}100$) & {row['N']} & {row['n']:.1f} & "
            f"{row['err_rus']:.4f} & {row['err_mhll']:.4f} & {row['err_hr2']:.4f} & "
            f"{row['front_err_hr2']:.3f} & ${_fmt_sci(row['mass_err_hr2'], 1)}$ \\\\"
        )
    bb_tex = (
        "\\begin{tabular}{lrcccccc}\n\\toprule\n"
        "Sweep & $N$ & $n = \\tilde{n}/\\varepsilon$ & Rusanov $e_1$ & MUSCL--HLL $e_1$ & "
        "HR2 $e_1$ & $|R_{\\mathrm{HR2}}{-}R_{\\mathrm{ex}}|$ (m) & Mass err. \\\\\n"
        "\\midrule\n" + "\n".join(bb_rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (gen_dir / "barenblatt_conv_table.tex").write_text(bb_tex, encoding="utf-8")

    # X = dx*g*n^2/h^(4/3) stiffness-regime & high-friction degeneration table
    xr_rows = []
    for r in xreg["x_regime"]:
        xr_rows.append(
            f"{r['X']:.2g} & {r['gamma_ap']:.3f} & {r['n_smooth']:.3f} & "
            f"${_fmt_sci(r['err_80'], 2)}$ & {r['emp_order']:.2f} & {r['pulse_retention']:.2f} \\\\"
        )
    xr_tex = (
        "\\begin{tabular}{cccccc}\n\\toprule\n"
        "$X = \\Delta x\\,g n^2 / h^{4/3}$ & $\\gamma^{\\mathrm{AP}}(X)$ & $n$ ($N{=}80$) & "
        "Self $L^1$ ($N{=}80$) & Emp.\\ order $p$ & Pulse peak ratio \\\\\n"
        "\\midrule\n" + "\n".join(xr_rows) + "\n\\bottomrule\n\\end{tabular}\n"
    )
    (gen_dir / "x_regime_table.tex").write_text(xr_tex, encoding="utf-8")


def main() -> int:
    if "--refresh-tex" in sys.argv:
        summary = json.loads((ROOT / "artifacts" / "paper_metrics.json").read_text(encoding="utf-8"))
        _write_tex_artifacts(
            summary["convergence"], summary["convergence_high_n"], summary["convergence_2d"],
            summary["energy"], summary["bench_2d"], summary["hr2_ec"], summary["bench_1d"],
            {"metrics": summary["joint_stiff_wetdry"]}, summary["ap_sweep"], summary["work_precision"],
            summary["x_regime_and_thacker"],
        )
        print("[paper_exp] Refreshed report/generated/*.tex.")
        return 0

    t_start = time.perf_counter()
    print("[paper_exp] 1/8 Running 1D benchmark suite (CFL=0.38, asymmetric AP-HLL, flux eval counts, a-posteriori EC stats)...")
    cases = build_case_specs()
    refs = load_reference_solutions()
    profiles = {}
    rus_errs, aphll_errs, mhll_errs, hr1_errs, hr2_errs, ec_errs, h03_errs, h04_errs, h05_errs = {}, {}, {}, {}, {}, {}, {}, {}, {}
    ec_acts_by_case, ec_nsteps_by_case, ec_phi0_gt_by_case, ec_phi0_skip_by_case = {}, {}, {}, {}
    ec_strict_by_case, ec_tol_by_case, ec_uncert_by_case = {}, {}, {}
    h05_ec_strict = h05_ec_tol = h05_ec_uncert = h05_ec_acts = h05_ec_steps = 0
    step_counts = {k: 0 for k in ("rus", "aphll", "mhll", "hr1", "hr2", "ec", "h03", "h04", "h05")}
    flux_evals = {k: 0 for k in step_counts}
    cpu_sec = {k: 0.0 for k in step_counts}
    hr2_wb, hr2_cfl_retries = 0.0, 0

    for c in cases:
        t0 = time.perf_counter()
        o_rus = solve_1d_baseline_rusanov(c["h0"], c["q0"], c["b"], c["dx"], c["T"], c["manning_n"], c["bc"], c["g"])
        cpu_sec["rus"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        o_aphll = solve_1d_ap_hll(c["h0"], c["q0"], c["b"], c["dx"], c["T"], c["manning_n"], c["bc"], c["g"])
        cpu_sec["aphll"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        o_mhll = solve_1d_muscl_hll(c["h0"], c["q0"], c["b"], c["dx"], c["T"], c["manning_n"], c["bc"], c["g"])
        cpu_sec["mhll"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        o_hr1 = solve_1d_ap_suliciu(c["h0"], c["q0"], c["b"], c["dx"], c["T"], c["manning_n"], c["bc"], c["g"], order=1, cfl=CFL_CERT)
        cpu_sec["hr1"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        o_hr2 = solve_1d_ap_suliciu(c["h0"], c["q0"], c["b"], c["dx"], c["T"], c["manning_n"], c["bc"], c["g"], order=2, cfl=CFL_CERT)
        cpu_sec["hr2"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        o_ec = solve_1d_ap_suliciu(c["h0"], c["q0"], c["b"], c["dx"], c["T"], c["manning_n"], c["bc"], c["g"], order=2, cfl=CFL_CERT, entropy_cert=True)
        cpu_sec["ec"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        o_h03 = solve_1d_ap_suliciu(c["h0"], c["q0"], c["b"], c["dx"], c["T"], c["manning_n"], c["bc"], c["g"], order=2, cfl=CFL_CERT, sharp_hi=True)
        cpu_sec["h03"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        o_h04 = _solve_1d_h04(c["h0"], c["q0"], c["b"], c["dx"], c["T"], c["manning_n"], c["bc"], c["g"], cfl=CFL_CERT)
        cpu_sec["h04"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        o_h05 = solve_1d_ap_suliciu(c["h0"], c["q0"], c["b"], c["dx"], c["T"], c["manning_n"], c["bc"], c["g"], order=2, cfl=CFL_CERT, sharp_hi=True, entropy_cert=True)
        cpu_sec["h05"] += time.perf_counter() - t0

        for k, o in (("rus", o_rus), ("aphll", o_aphll), ("mhll", o_mhll), ("hr1", o_hr1),
                     ("hr2", o_hr2), ("ec", o_ec), ("h03", o_h03), ("h04", o_h04), ("h05", o_h05)):
            step_counts[k] += int(o["n_steps"])
            flux_evals[k] += int(o.get("flux_evals", 0))

        hr2_cfl_retries += int(o_hr2["cfl_retries"])
        ec_acts_by_case[c["name"]] = int(o_ec["ec_activations"])
        ec_nsteps_by_case[c["name"]] = int(o_ec["n_steps"])
        ec_phi0_gt_by_case[c["name"]] = int(o_ec["ec_phi0_gt_tol"])
        ec_phi0_skip_by_case[c["name"]] = int(o_ec["ec_phi0_skipped"])
        ec_strict_by_case[c["name"]] = int(o_ec["ec_strict_steps"])
        ec_tol_by_case[c["name"]] = int(o_ec["ec_tol_steps"])
        ec_uncert_by_case[c["name"]] = int(o_ec["ec_uncertified_steps"])
        h05_ec_strict += int(o_h05["ec_strict_steps"])
        h05_ec_tol += int(o_h05["ec_tol_steps"])
        h05_ec_uncert += int(o_h05["ec_uncertified_steps"])
        h05_ec_acts += int(o_h05["ec_activations"])
        h05_ec_steps += int(o_h05["n_steps"])
        if c["name"] == "lake_at_rest":
            hr2_wb = max(float(np.max(np.abs(o_hr2["h"] - c["h0"]))), float(np.max(np.abs(o_hr2["q"]))))
        else:
            rus_errs[c["name"]] = _rel_l1(o_rus["h"], refs[c["name"]]["h"])
            aphll_errs[c["name"]] = _rel_l1(o_aphll["h"], refs[c["name"]]["h"])
            mhll_errs[c["name"]] = _rel_l1(o_mhll["h"], refs[c["name"]]["h"])
            hr1_errs[c["name"]] = _rel_l1(o_hr1["h"], refs[c["name"]]["h"])
            hr2_errs[c["name"]] = _rel_l1(o_hr2["h"], refs[c["name"]]["h"])
            ec_errs[c["name"]] = _rel_l1(o_ec["h"], refs[c["name"]]["h"])
            h03_errs[c["name"]] = _rel_l1(o_h03["h"], refs[c["name"]]["h"])
            h04_errs[c["name"]] = _rel_l1(o_h04["h"], refs[c["name"]]["h"])
            h05_errs[c["name"]] = _rel_l1(o_h05["h"], refs[c["name"]]["h"])
        profiles[c["name"]] = {
            "x": c["x"], "b": c["b"], "h0": c["h0"],
            "h_ref": refs[c["name"]]["h"],
            "h_rus": o_rus["h"], "h_aphll": o_aphll["h"], "h_mhll": o_mhll["h"],
            "h_hr1": o_hr1["h"], "h_hr2": o_hr2["h"],
        }

    b1d = {
        "rus": rus_errs, "aphll": aphll_errs, "mhll": mhll_errs,
        "hr1": hr1_errs, "hr2": hr2_errs, "h03": h03_errs, "h04": h04_errs, "h05": h05_errs,
        "rus_composite": float(np.mean(list(rus_errs.values()))),
        "aphll_composite": float(np.mean(list(aphll_errs.values()))),
        "mhll_composite": float(np.mean(list(mhll_errs.values()))),
        "hr1_composite": float(np.mean(list(hr1_errs.values()))),
        "hr2_composite": float(np.mean(list(hr2_errs.values()))),
        "h03_composite": float(np.mean(list(h03_errs.values()))),
        "h04_composite": float(np.mean(list(h04_errs.values()))),
        "h05_composite": float(np.mean(list(h05_errs.values()))),
        "aphll_worst": float(max(aphll_errs.values())),
        "mhll_worst": float(max(mhll_errs.values())),
        "hr2_worst": float(max(hr2_errs.values())),
        "h03_worst": float(max(h03_errs.values())),
        "h04_worst": float(max(h04_errs.values())),
        "h05_worst": float(max(h05_errs.values())),
        "hr2_wb": hr2_wb,
        "hr2_cfl_retries": hr2_cfl_retries,
        "step_counts": step_counts,
        "flux_evals": flux_evals,
        "cpu_sec": {k: round(v, 4) for k, v in cpu_sec.items()},
    }
    ec_stats = {
        "composite_error": float(np.mean(list(ec_errs.values()))),
        "per_case": ec_errs,
        "total_activations": int(sum(ec_acts_by_case.values())),
        "activations_by_case": ec_acts_by_case,
        "phi0_gt_tol_by_case": ec_phi0_gt_by_case,
        "phi0_skipped_by_case": ec_phi0_skip_by_case,
        "strict_steps_by_case": ec_strict_by_case,
        "tol_steps_by_case": ec_tol_by_case,
        "uncertified_steps_by_case": ec_uncert_by_case,
        "total_strict_steps": int(sum(ec_strict_by_case.values())),
        "total_tol_steps": int(sum(ec_tol_by_case.values())),
        "total_uncertified_steps": int(sum(ec_uncert_by_case.values())),
        "n_steps_by_case": ec_nsteps_by_case,
        "h05_core": {
            "strict_steps": h05_ec_strict,
            "tol_steps": h05_ec_tol,
            "uncertified_steps": h05_ec_uncert,
            "activations": h05_ec_acts,
            "total_steps": h05_ec_steps,
        },
    }

    print("[paper_exp] 2/8 Running 1D grid convergence study (n=0.03, N=40..1280 vs 5120)...")
    conv = run_convergence_study()

    print("[paper_exp] 3/8 Running 1D high-friction convergence (n=0.20, 0.50, N=40..1280, partitioned vs unpartitioned + small-CFL)...")
    conv_hn = run_high_friction_convergence_study()

    print("[paper_exp] 4/8 Running AP epsilon-sweep & exact analytical Barenblatt self-similar diffusive-wave verification...")
    ap_sw = run_ap_epsilon_sweep_and_barenblatt()

    print("[paper_exp] 5/8 Running realistic meter-scale sheet flow (n=0.08, dx=5m) & 1D/2D joint stiff+wet-dry tests...")
    joint = run_realistic_sheet_and_joint_tests()

    print("[paper_exp] 6/8 Running Work-Precision (CPU + flux evals) & strict CFL<=0.40 energy / flat-bed HR2-EC audit...")
    wp = run_work_precision_study()
    eng = run_energy_and_steep_step_test()

    print("[paper_exp] 7/8 Running 2D asymmetric grid convergence study (n=0.03 vs 512^2 + n=0.20, 0.50 self)...")
    conv2d = run_2d_convergence_study()

    print("[paper_exp] 8/9 Running 2D benchmarks (256^2 45deg AP, 0..90deg multi-grid anisotropy, dry island, elliptical 200x100 ref, V-catchment 80^2)...")
    b2d = run_2d_benchmarks()

    print("[paper_exp] 9/9 Running X-stiffness accuracy boundary & Thacker moving-shoreline refinement...")
    xreg = run_x_regime_and_thacker_refinement()

    out_npz = ROOT / "artifacts" / "paper_experiments.npz"
    save_dict = {}
    for cname, d in profiles.items():
        for k, v in d.items():
            save_dict[f"prof_{cname}_{k}"] = v
    for k, v in ap_sw["_bb_arrays"].items():
        save_dict[k] = v
    for k, v in joint["arrays"].items():
        save_dict[k] = v
    for k, v in b2d.items():
        if isinstance(v, np.ndarray):
            save_dict[k] = v
    np.savez_compressed(out_npz, **save_dict)

    ap_sw_json = {k: v for k, v in ap_sw.items() if k != "_bb_arrays"}
    summary = {
        "bench_1d": b1d,
        "convergence": conv,
        "convergence_high_n": conv_hn,
        "convergence_2d": conv2d,
        "ap_sweep": ap_sw_json,
        "joint_stiff_wetdry": joint["metrics"],
        "work_precision": wp,
        "energy": eng,
        "hr2_ec": ec_stats,
        "bench_2d": {k: v for k, v in b2d.items() if not isinstance(v, np.ndarray)},
        "x_regime_and_thacker": xreg,
        "total_sec": round(time.perf_counter() - t_start, 2),
    }
    (ROOT / "artifacts" / "paper_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _write_tex_artifacts(conv, conv_hn, conv2d, eng, b2d, ec_stats, b1d, joint, ap_sw_json, wp, xreg)

    print(f"[paper_exp] DONE in {summary['total_sec']}s")
    print(f"  1D n=0.50 rates (N=40..1280): dual-part h={[round(r,2) for r in conv_hn['cases']['0.50']['rates_hr2_h']]} | no-part h={[round(r,2) for r in conv_hn['cases']['0.50']['rates_nopart_h']]}")
    print(f"  1D n=0.50 small-CFL=0.10 rates: h={[round(r,2) for r in conv_hn['cases']['0.50']['rates_smallcfl_h']]}")
    print(f"  Barenblatt exact analytical AP: Rus={ap_sw['barenblatt_metrics']['err_rus']:.4f} | AP-HLL={ap_sw['barenblatt_metrics']['err_aphll']:.4f} | MUSCL={ap_sw['barenblatt_metrics']['err_mhll']:.4f} | HR2={ap_sw['barenblatt_metrics']['err_hr2']:.4f}")
    print(f"  Realistic sheet flow (n=0.08, dx=5m): Rus={joint['metrics']['sheet_err_rus']:.4f} | AP-HLL={joint['metrics']['sheet_err_aphll']:.4f} | MUSCL={joint['metrics']['sheet_err_mhll']:.4f} | HR2={joint['metrics']['sheet_err_hr2']:.4f}")
    print(f"  Flat-bed EC audit (CFL=0.38): H03 raw max dE={eng['flat_ec_audit']['h03_raw_max_dE']:.2e} | H05 acts={eng['flat_ec_audit']['h05_ec_activations']}/{eng['flat_ec_audit']['h05_ec_n_steps']} | min_gamma={eng['flat_ec_audit']['h05_gamma_min']:.4f}")
    print(f"  Steep step HR1 (CFL=0.40,0.20,0.10,0.05): {[f'{v:.2e}' for v in eng['step_rel_dE_n0_hr1']]}")
    print(f"  2D asym conv (128^2): h={conv2d['rates_hr2'][-1]:.2f}, qx={conv2d['rates_hr2_qx'][-1]:.2f}, qy={conv2d['rates_hr2_qy'][-1]:.2f}")
    print(f"  2D Elliptical vs 200x100 ref: n=0.05 err={b2d['ellip_err_005']:.4f}, n=2.50 err={b2d['ellip_err_250']:.4f}")
    print(f"  2D V-catchment (80^2, n=0.08, dx=5m): mass_err={b2d['vc_mass_err']:.2e}, sym_x={b2d['vc_sym_x']:.2e}, max_dE={b2d['vc_max_dE']:.2e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
