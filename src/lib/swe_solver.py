"""src/lib/swe_solver.py —— 【L1 固化库】1D 与 2D AP-Suliciu-HR1 / AP-Suliciu-HR2 求解器及基线对照。

涵盖：
  - 1D / 2D 无除法界面内嵌非线性曼宁-Suliciu 静水重构求解器（一阶 AP-Suliciu-HR1 与二阶 AP-Suliciu-HR2）；
  - 2D 各向同性曼宁阻尼因子（式 (27)），保证二维强摩阻极限精确收敛至各向同性曼宁扩散波方程；
  - 经典 Audusse-Rusanov + 分裂点隐式曼宁摩阻对照基线（1D 与 2D）。
"""
from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# 通用工具函数
# --------------------------------------------------------------------------- #
def pad_1d(arr: np.ndarray, bc: str, ng: int, negate: bool = False) -> np.ndarray:
    if bc == "periodic":
        return np.concatenate([arr[-ng:], arr, arr[:ng]])
    if bc == "reflective":
        s = -1.0 if negate else 1.0
        return np.concatenate([s * arr[ng - 1 :: -1], arr, s * arr[: -ng - 1 : -1]])
    return np.concatenate([np.repeat(arr[:1], ng), arr, np.repeat(arr[-1:], ng)])


def pad_2d(arr: np.ndarray, bc: str, ng: int, axis: int, negate: bool = False) -> np.ndarray:
    if bc == "periodic":
        return np.pad(arr, [(ng, ng), (0, 0)] if axis == 0 else [(0, 0), (ng, ng)], mode="wrap")
    if bc == "reflective":
        s = -1.0 if negate else 1.0
        if axis == 0:
            left = s * arr[ng - 1 :: -1, :]
            right = s * arr[: -ng - 1 : -1, :]
            return np.concatenate([left, arr, right], axis=0)
        left = s * arr[:, ng - 1 :: -1]
        right = s * arr[:, : -ng - 1 : -1]
        return np.concatenate([left, arr, right], axis=1)
    return np.pad(arr, [(ng, ng), (0, 0)] if axis == 0 else [(0, 0), (ng, ng)], mode="edge")


def vanleer(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = a * b
    denom = np.where(ab > 0.0, a + b, 1.0)
    return np.where(ab > 0.0, 2.0 * ab / denom, 0.0)


def cell_energy_1d(h: np.ndarray, q: np.ndarray, b: np.ndarray, g: float = 9.81) -> np.ndarray:
    wet = h > 0.0
    ke = np.zeros_like(h)
    ke[wet] = 0.5 * q[wet] * q[wet] / h[wet]
    return ke + 0.5 * g * h * h + g * h * b


def cell_energy_2d(
    h: np.ndarray, qx: np.ndarray, qy: np.ndarray, b: np.ndarray, g: float = 9.81
) -> np.ndarray:
    wet = h > 0.0
    ke = np.zeros_like(h)
    ke[wet] = 0.5 * (qx[wet] * qx[wet] + qy[wet] * qy[wet]) / h[wet]
    return ke + 0.5 * g * h * h + g * h * b


# --------------------------------------------------------------------------- #
# 1D AP-Suliciu-HR1 / HR2 核心算子
# --------------------------------------------------------------------------- #
def ap_suliciu_flux_1d(
    hL: np.ndarray,
    uL: np.ndarray,
    bL: np.ndarray,
    hR: np.ndarray,
    uR: np.ndarray,
    bR: np.ndarray,
    dx: float,
    n_man: float,
    g: float = 9.81,
    certified_speed: bool = True,
    friction_scale: float | np.ndarray = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bstar = np.maximum(bL, bR)
    hLs = np.maximum(hL + bL - bstar, 0.0)
    hRs = np.maximum(hR + bR - bstar, 0.0)
    hbar = 0.5 * (hLs + hRs)
    active = hbar > 0.0

    Umax = np.maximum(np.abs(uL), np.abs(uR))
    Hmax = np.maximum(hLs, hRs)
    if certified_speed:
        a = np.where(active, 4.0 * Umax + 3.0 * np.sqrt(g * Hmax), 0.0)
    else:
        a_phys = np.maximum(np.abs(uL) + np.sqrt(g * hLs), np.abs(uR) + np.sqrt(g * hRs))
        a = np.where(active, np.maximum(1.05 * a_phys, 1.5 * Umax + np.sqrt(g * Hmax)), 0.0)
    a_safe = np.where(active, a, 1.0)
    hsum_safe = np.where(active, hLs + hRs, 1.0)

    cL = hLs * a
    cR = hRs * a
    piL = 0.5 * g * hLs * hLs
    piR = 0.5 * g * hRs * hRs

    uSul = np.where(
        active,
        (hLs * uL + hRs * uR) / hsum_safe - g * (hRs - hLs) / (2.0 * a_safe),
        0.0,
    )
    if n_man > 0.0:
        s = np.power(np.maximum(hbar, 0.0), 2.0 / 3.0)
        rad = np.sqrt(s * s + (2.0 * dx * g * n_man * n_man * friction_scale / a_safe) * np.abs(uSul))
        theta = np.where(active, (2.0 * s) / np.maximum(s + rad, 1e-30), 0.0)
        uAP = theta * uSul
    else:
        uAP = uSul

    dL = np.maximum(a + uAP - uL, 0.25 * a_safe)
    dR = np.maximum(a + uR - uAP, 0.25 * a_safe)
    hLss = np.where(hLs > 0.0, a * hLs / dL, 0.0)
    hRss = np.where(hRs > 0.0, a * hRs / dR, 0.0)
    piLs = piL + cL * (uL - uAP)
    piRs = piR + cR * (uAP - uR)

    upw_L = uAP >= 0.0
    h_upw = np.where(upw_L, hLss, hRss)
    Fh = np.where(active, h_upw * uAP, 0.0)
    Fq_left = np.where(active, Fh * uAP + piLs, 0.0) + 0.5 * g * (hL * hL - hLs * hLs)
    Fq_right = np.where(active, Fh * uAP + piRs, 0.0) + 0.5 * g * (hR * hR - hRs * hRs)

    h_side = np.where(upw_L, hLs, hRs)
    d_side = np.where(upw_L, dL, dR)
    pi_side = np.where(upw_L, piLs, piRs)
    du_side = np.where(upw_L, uL - uAP, uAP - uR)
    delta_p = 0.5 * g * h_side + a * du_side - 0.5 * g * (a * a * h_side) / (d_side * d_side)
    G = np.where(
        active,
        Fh * (0.5 * uAP * uAP + g * (h_upw + bstar))
        + uAP * (pi_side - 0.5 * g * h_upw * h_upw)
        + (uAP * h_side / (2.0 * a_safe * d_side)) * delta_p * delta_p,
        0.0,
    )
    return Fh, Fq_left, Fq_right, G, a


def _euler_stage_1d_hr2(
    h: np.ndarray,
    q: np.ndarray,
    b: np.ndarray,
    dx: float,
    dt: float,
    n_man: float,
    bc: str,
    g: float,
    kappa: float = 1.0 - 1e-6,
    sharp_hi: bool = False,
    use_friction_partition: bool = True,
) -> tuple[np.ndarray, np.ndarray, tuple]:
    lam = dt / dx
    hp = pad_1d(h, bc, 2)
    qp = pad_1d(q, bc, 2, negate=True)
    bp = pad_1d(b, bc, 2)
    up = np.where(hp > 0.0, qp / np.where(hp > 0.0, hp, 1.0), 0.0)
    etap = hp + bp

    Fh_lo, FqL_lo, FqR_lo, G_lo, _ = ap_suliciu_flux_1d(
        hp[1:-2], up[1:-2], bp[1:-2], hp[2:-1], up[2:-1], bp[2:-1], dx, n_man, g, certified_speed=True
    )
    h_lo = h - lam * (Fh_lo[1:] - Fh_lo[:-1])

    dh = vanleer(hp[1:-1] - hp[:-2], hp[2:] - hp[1:-1])
    deta = vanleer(etap[1:-1] - etap[:-2], etap[2:] - etap[1:-1])
    du = vanleer(up[1:-1] - up[:-2], up[2:] - up[1:-1])
    dry_nbr = (hp[:-2] <= 0.0) | (hp[1:-1] <= 0.0) | (hp[2:] <= 0.0)
    if n_man > 0.0:
        # 单元局部 AP 权重 gamma_AP = h^(8/3) / (h^(8/3) + (dx*g*n^2)^2)
        h83 = np.power(np.maximum(hp[1:-1], 0.0), 8.0 / 3.0)
        gam_ap = h83 / (h83 + (dx * g * n_man * n_man) ** 2)
    else:
        gam_ap = np.ones_like(hp[1:-1])
    slope_w = np.where(dry_nbr, 0.0, gam_ap)
    dh = slope_w * dh
    deta = slope_w * deta
    du = slope_w * du

    h_rm = np.maximum(hp[1:-1] + 0.5 * dh, 0.0)
    h_lp = np.maximum(hp[1:-1] - 0.5 * dh, 0.0)
    b_rm = (etap[1:-1] + 0.5 * deta) - h_rm
    b_lp = (etap[1:-1] - 0.5 * deta) - h_lp
    u_rm = up[1:-1] + 0.5 * du
    u_lp = up[1:-1] - 0.5 * du

    if use_friction_partition:
        # 面对偶乘积分配（Face-First Dual Partition）：
        #   gamma_face_{i+1/2} = gamma_eff_i * gamma_eff_{i+1} in [0, 1]
        #   sigma_hi_{i+1/2}   = 1 - gamma_face_{i+1/2}
        #   gamma_cell_i       = 0.5 * (gamma_face_{i-1/2} + gamma_face_{i+1/2})
        #                      = gamma_eff_i * 0.5 * (gamma_eff_{i-1} + gamma_eff_{i+1})
        # 恒满足精确逐单元单位分解：gamma_cell_i + 0.5*sigma_{i-1/2} + 0.5*sigma_{i+1/2} == 1，
        # 彻底消除干湿前沿跳跃处的 +-25% 摩阻错配，且解析析出 gamma_AP_i、零 h 除法、无条件非刚性。
        gam_face = slope_w[:-1] * slope_w[1:]
        sigma_face = 1.0 - gam_face
    else:
        # 消融对照：无摩阻分区（高阶通量直接承担全部界面摩阻，无互补单元中心摩阻）
        sigma_face = np.ones(len(slope_w) - 1, dtype=float)

    Fh_hi, FqL_hi, FqR_hi, G_hi, _ = ap_suliciu_flux_1d(
        h_rm[:-1], u_rm[:-1], b_rm[:-1], h_lp[1:], u_lp[1:], b_lp[1:], dx, n_man, g,
        certified_speed=(not sharp_hi), friction_scale=sigma_face,
    )
    S_cen = -0.5 * g * (h_lp[1:-1] + h_rm[1:-1]) * (b_rm[1:-1] - b_lp[1:-1])

    # 互补无除法单元中心非刚性曼宁源项：S_fric_hi = -0.5*(slope_w_{i-1}+slope_w_{i+1}) * gamma_eff_i * g*n^2*|q|*q/h^(7/3)
    if n_man > 0.0 and use_friction_partition:
        h_c = np.maximum(h, 0.0)
        denom_c = np.power(h_c, 8.0 / 3.0) + (dx * g * n_man * n_man) ** 2
        nbr_avg = 0.5 * (slope_w[:-2] + slope_w[2:])
        S_fric_hi = np.where(
            dry_nbr[1:-1], 0.0,
            -nbr_avg * (np.power(h_c, 1.0 / 3.0) * g * n_man * n_man / denom_c) * np.abs(q) * q,
        )
    else:
        S_fric_hi = np.zeros_like(q)

    Ah = Fh_hi - Fh_lo
    P_out = lam * (np.maximum(Ah[1:], 0.0) + np.maximum(-Ah[:-1], 0.0))
    # 严格凸裕度 kappa in (0,1)：凡 h_lo > 0 必有 hn >= (1-kappa)*h_lo > 0；
    # 凡 h_lo == 0 则干邻域退阶保证 Ah=Aq=S_cen=S_fric_hi=0，故 qn == 0 自然成立（无需事后清零）
    R_cell = np.where(P_out > 0.0, np.minimum(1.0, (kappa * np.maximum(h_lo, 0.0)) / np.maximum(P_out, 1e-30)), 1.0)
    R_pad = pad_1d(R_cell, bc, 1)
    beta = np.minimum(R_pad[:-1], R_pad[1:])
    beta_cell = np.minimum(beta[:-1], beta[1:])

    Fh = Fh_lo + beta * Ah
    FqL = FqL_lo + beta * (FqL_hi - FqL_lo)
    FqR = FqR_lo + beta * (FqR_hi - FqR_lo)
    G = G_lo + beta * (G_hi - G_lo)

    hn = h - lam * (Fh[1:] - Fh[:-1])
    qn = q - lam * (FqL[1:] - FqR[:-1]) + lam * beta_cell * S_cen + dt * beta_cell * S_fric_hi
    aux = (Fh, FqL, FqR, G, beta_cell * S_cen, Fh_lo, FqL_lo, FqR_lo, G_lo, beta_cell * S_fric_hi)
    return hn, qn, aux


def _max_wave_speed_1d(h: np.ndarray, q: np.ndarray, b: np.ndarray, bc: str, g: float) -> float:
    hp = pad_1d(h, bc, 1)
    qp = pad_1d(q, bc, 1, negate=True)
    bp = pad_1d(b, bc, 1)
    up = np.where(hp > 0.0, qp / np.where(hp > 0.0, hp, 1.0), 0.0)
    bstar = np.maximum(bp[:-1], bp[1:])
    hLs = np.maximum(hp[:-1] + bp[:-1] - bstar, 0.0)
    hRs = np.maximum(hp[1:] + bp[1:] - bstar, 0.0)
    a = 4.0 * np.maximum(np.abs(up[:-1]), np.abs(up[1:])) + 3.0 * np.sqrt(g * np.maximum(hLs, hRs))
    return float(np.max(a)) + 1e-12


def solve_1d_ap_suliciu(
    h0: np.ndarray,
    q0: np.ndarray,
    b: np.ndarray,
    dx: float,
    T: float,
    manning_n: float,
    bc: str,
    g: float = 9.81,
    order: int = 2,
    cfl: float = 0.38,
    entropy_cert: bool = False,
    ec_rel_tol: float = 1e-13,
    sharp_hi: bool = False,
    use_friction_partition: bool = True,
    stiff_bypass: bool = False,
) -> dict:
    """运行 1D AP-Suliciu-HR1 (order=1)、AP-Suliciu-HR2 (order=2) 或全局熵认证变体 HR2-EC (entropy_cert=True)。
    默认 cfl=0.38 (< 0.40)，严格满足定理 4.4(1) 与定理 4.9 的无相交波扇熵稳定 CFL 条件 lambda*(a_{i-1/2}+a_{i+1/2}) <= 0.8。
    当 stiff_bypass=True 且为一致波速 HR2 (not sharp_hi, manning_n > 0) 且所有湿单元满足 max(gamma^AP) < 1e-3
    (Remark 3.1 / Algorithm 1 Step 3) 时，直接采纳低阶预测步 U^low，减少 75% 界面通量评估。
    """
    h = h0.astype(float).copy()
    q = q0.astype(float).copy()
    b_work = b.astype(float) - float(np.min(b))
    t = 0.0
    min_h_ever = float(np.min(h))
    max_dry_q_ever = 0.0
    max_energy_inc = 0.0
    n_steps = 0
    flux_evals = 0
    cfl_retries = 0
    stiff_bypass_steps = 0
    ec_activations = 0
    ec_phi0_gt_tol = 0
    ec_phi0_skipped = 0
    ec_strict_steps = 0
    ec_tol_steps = 0
    ec_uncertified_steps = 0
    ec_gammas: list[float] = []
    e_prev = float(np.sum(cell_energy_1d(h, q, b_work, g)))
    n_faces = len(h) + 1
    stage2_cfl_cap = 0.40 if (cfl <= 0.40 or entropy_cert) else 0.50

    while t < T - 1e-14:
        amax = _max_wave_speed_1d(h, q, b_work, bc, g)
        dt = min(cfl * dx / amax, T - t)
        do_bypass = False
        if order == 2 and stiff_bypass and (not sharp_hi) and manning_n > 0.0:
            wet = h > 0.0
            if np.any(wet):
                h83 = np.power(h[wet], 8.0 / 3.0)
                gam_ap_max = float(np.max(h83 / (h83 + (dx * g * manning_n * manning_n) ** 2)))
                do_bypass = gam_ap_max < 1e-3

        if order == 1 or do_bypass:
            lam = dt / dx
            hp = pad_1d(h, bc, 1)
            qp = pad_1d(q, bc, 1, negate=True)
            bp = pad_1d(b_work, bc, 1)
            up = np.where(hp > 0.0, qp / np.where(hp > 0.0, hp, 1.0), 0.0)
            Fh, FqL, FqR, G_lo, _ = ap_suliciu_flux_1d(
                hp[:-1], up[:-1], bp[:-1], hp[1:], up[1:], bp[1:], dx, manning_n, g, certified_speed=True
            )
            flux_evals += n_faces
            hn = h - lam * (Fh[1:] - Fh[:-1])
            qn = q - lam * (FqL[1:] - FqR[:-1])
            min_h_ever = min(min_h_ever, float(np.min(hn)))
            if np.any(hn <= 0.0):
                max_dry_q_ever = max(max_dry_q_ever, float(np.max(np.abs(qn[hn <= 0.0]))))
            if do_bypass:
                stiff_bypass_steps += 1
                if entropy_cert:
                    e_old_sum = float(np.sum(cell_energy_1d(h, q, b_work, g)))
                    tol_ec = ec_rel_tol * max(e_old_sum, 1e-30)
                    phi0_val = float(np.sum(cell_energy_1d(hn, qn, b_work, g))) - e_old_sum + lam * (G_lo[-1] - G_lo[0])
                    if phi0_val > tol_ec:
                        ec_phi0_gt_tol += 1
                        ec_uncertified_steps += 1
                        ec_phi0_skipped += 1
                    elif phi0_val <= 0.0:
                        ec_strict_steps += 1
                    else:
                        ec_tol_steps += 1
            h, q = hn, qn
        else:
            # 定理 4.7(1)：检验两阶段 CFL 条件（含熵稳定波扇界），若 Stage-1 违背则回退缩小 dt 重算 Stage-1
            while True:
                h1, q1, aux1 = _euler_stage_1d_hr2(
                    h, q, b_work, dx, dt, manning_n, bc, g,
                    sharp_hi=sharp_hi, use_friction_partition=use_friction_partition,
                )
                flux_evals += 2 * n_faces
                amax1 = _max_wave_speed_1d(h1, q1, b_work, bc, g)
                if dt * amax1 <= stage2_cfl_cap * dx + 1e-14:
                    break
                dt = min(0.5 * dt, cfl * dx / amax1)
                cfl_retries += 1

            lam = dt / dx
            min_h_ever = min(min_h_ever, float(np.min(h1)))
            if np.any(h1 <= 0.0):
                max_dry_q_ever = max(max_dry_q_ever, float(np.max(np.abs(q1[h1 <= 0.0]))))

            h2, q2, aux2 = _euler_stage_1d_hr2(
                h1, q1, b_work, dx, dt, manning_n, bc, g,
                sharp_hi=sharp_hi, use_friction_partition=use_friction_partition,
            )
            flux_evals += 2 * n_faces
            min_h_ever = min(min_h_ever, float(np.min(h2)))
            if np.any(h2 <= 0.0):
                max_dry_q_ever = max(max_dry_q_ever, float(np.max(np.abs(q2[h2 <= 0.0]))))

            h_cand = 0.5 * (h + h2)
            q_cand = 0.5 * (q + q2)

            if entropy_cert:
                # 定理 4.9：平底由定理 4.4(1) 先验保证 Phi(0) <= 0，变床逐步后验检验 Phi(0) <= tol_ec
                Fh_lo, FqL_lo, FqR_lo, G_lo = aux1[5], aux1[6], aux1[7], aux1[8]
                G_bar = 0.5 * (aux1[3] + aux2[3])
                h_lo = h - lam * (Fh_lo[1:] - Fh_lo[:-1])
                q_lo = q - lam * (FqL_lo[1:] - FqR_lo[:-1])
                e_old_sum = float(np.sum(cell_energy_1d(h, q, b_work, g)))
                tol_ec = ec_rel_tol * max(e_old_sum, 1e-30)

                def _phi_global(gam: float) -> float:
                    hg = (1.0 - gam) * h_lo + gam * h_cand
                    qg = (1.0 - gam) * q_lo + gam * q_cand
                    Gg_0 = (1.0 - gam) * G_lo[0] + gam * G_bar[0]
                    Gg_N = (1.0 - gam) * G_lo[-1] + gam * G_bar[-1]
                    return float(np.sum(cell_energy_1d(hg, qg, b_work, g))) - e_old_sum + lam * (Gg_N - Gg_0)

                phi0_val = _phi_global(0.0)
                phi1_val = _phi_global(1.0)
                if phi0_val > tol_ec:
                    ec_phi0_gt_tol += 1
                    ec_uncertified_steps += 1
                    if phi1_val > tol_ec:
                        ec_phi0_skipped += 1
                elif phi1_val <= 0.0:
                    ec_strict_steps += 1
                elif phi1_val <= tol_ec:
                    ec_tol_steps += 1
                else:
                    ec_activations += 1
                    lo_g, hi_g = 0.0, 1.0
                    for _ in range(12):
                        mid = 0.5 * (lo_g + hi_g)
                        if _phi_global(mid) <= 0.0:
                            lo_g = mid
                        else:
                            hi_g = mid
                    ec_gammas.append(lo_g)
                    h_cand = (1.0 - lo_g) * h_lo + lo_g * h_cand
                    q_cand = (1.0 - lo_g) * q_lo + lo_g * q_cand
                    if phi0_val <= 0.0 or lo_g > 0.0:
                        ec_strict_steps += 1
                    else:
                        ec_tol_steps += 1

            h, q = h_cand, q_cand

        e_now = float(np.sum(cell_energy_1d(h, q, b_work, g)))
        max_energy_inc = max(max_energy_inc, e_now - e_prev)
        e_prev = e_now
        t += dt
        n_steps += 1

    return {
        "h": h,
        "q": q,
        "min_h_ever": min_h_ever,
        "max_dry_q_ever": max_dry_q_ever,
        "max_energy_increase": max_energy_inc,
        "n_steps": n_steps,
        "flux_evals": flux_evals,
        "cfl_retries": cfl_retries,
        "stiff_bypass_steps": stiff_bypass_steps,
        "ec_activations": ec_activations,
        "ec_phi0_gt_tol": ec_phi0_gt_tol,
        "ec_phi0_skipped": ec_phi0_skipped,
        "ec_strict_steps": ec_strict_steps,
        "ec_tol_steps": ec_tol_steps,
        "ec_uncertified_steps": ec_uncertified_steps,
        "ec_gammas": ec_gammas,
    }


def solve_1d_baseline_rusanov(
    h0: np.ndarray,
    q0: np.ndarray,
    b: np.ndarray,
    dx: float,
    T: float,
    manning_n: float,
    bc: str,
    g: float = 9.81,
    cfl: float = 0.45,
) -> dict:
    """经典 1D 一阶 Audusse-Rusanov + 分裂点隐式曼宁摩阻（对照基线）。"""
    h = h0.astype(float).copy()
    q = q0.astype(float).copy()
    t = 0.0
    min_h_ever = float(np.min(h))
    max_energy_inc = 0.0
    n_steps = 0
    eps_dry = 1e-6
    e_prev = float(np.sum(cell_energy_1d(h, q, b, g)))

    while t < T - 1e-14:
        u = np.where(h > eps_dry, q / np.maximum(h, eps_dry), 0.0)
        smax = float(np.max(np.abs(u) + np.sqrt(g * np.maximum(h, 0.0)))) + 1e-12
        dt = min(cfl * dx / smax, T - t)
        lam = dt / dx
        hp = pad_1d(h, bc, 1)
        qp = pad_1d(q, bc, 1, negate=True)
        bp = pad_1d(b, bc, 1)
        up = np.where(hp > eps_dry, qp / np.maximum(hp, eps_dry), 0.0)

        bstar = np.maximum(bp[:-1], bp[1:])
        hLs = np.maximum(hp[:-1] + bp[:-1] - bstar, 0.0)
        hRs = np.maximum(hp[1:] + bp[1:] - bstar, 0.0)
        qLs, qRs = hLs * up[:-1], hRs * up[1:]
        a = np.maximum(np.abs(up[:-1]) + np.sqrt(g * hLs), np.abs(up[1:]) + np.sqrt(g * hRs))
        Fh = 0.5 * (qLs + qRs) - 0.5 * a * (hRs - hLs)
        Fq = 0.5 * (qLs * up[:-1] + 0.5 * g * hLs * hLs + qRs * up[1:] + 0.5 * g * hRs * hRs) - 0.5 * a * (qRs - qLs)
        S_r = 0.5 * g * (hLs[1:] ** 2 - h * h)
        S_l = 0.5 * g * (h * h - hRs[:-1] ** 2)

        hn = h - lam * (Fh[1:] - Fh[:-1])
        qn = q - lam * (Fq[1:] - Fq[:-1]) + lam * (S_r + S_l)
        if manning_n > 0.0:
            wet = hn > eps_dry
            if np.any(wet):
                denom = 1.0 + dt * g * (manning_n ** 2) * (np.abs(qn[wet]) / hn[wet]) / np.power(hn[wet], 4.0 / 3.0)
                qn[wet] = qn[wet] / denom
            qn[~wet] = 0.0

        min_h_ever = min(min_h_ever, float(np.min(hn)))
        h = np.maximum(hn, 0.0)
        q = np.where(h > 0.0, qn, 0.0)
        e_now = float(np.sum(cell_energy_1d(h, q, b, g)))
        max_energy_inc = max(max_energy_inc, e_now - e_prev)
        e_prev = e_now
        t += dt
        n_steps += 1

    return {
        "h": h, "q": q, "min_h_ever": min_h_ever,
        "max_energy_increase": max_energy_inc, "n_steps": n_steps,
        "flux_evals": n_steps * (len(h) + 1),
    }


# --------------------------------------------------------------------------- #
# 2D 各向同性 AP-Suliciu-HR1 / HR2 求解器（式 (25)-(30)）
# --------------------------------------------------------------------------- #
def ap_suliciu_flux_2d_dir(
    hL: np.ndarray,
    unL: np.ndarray,
    utL: np.ndarray,
    bL: np.ndarray,
    hR: np.ndarray,
    unR: np.ndarray,
    utR: np.ndarray,
    bR: np.ndarray,
    deta_tan: np.ndarray,
    dn: float,
    dtan: float,
    n_man: float,
    g: float = 9.81,
    isotropic: bool = True,
    friction_scale: float | np.ndarray = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """沿法向界面计算 2D 非线性曼宁-Suliciu 通量（isotropic=True 为各向同性式 (27)；False 为方向解耦对照）。"""
    bstar = np.maximum(bL, bR)
    hLs = np.maximum(hL + bL - bstar, 0.0)
    hRs = np.maximum(hR + bR - bstar, 0.0)
    hbar = 0.5 * (hLs + hRs)
    active = hbar > 0.0

    Umax = np.maximum(np.abs(unL), np.abs(unR))
    Hmax = np.maximum(hLs, hRs)
    a = np.where(active, 4.0 * Umax + 3.0 * np.sqrt(g * Hmax), 0.0)
    a_safe = np.where(active, a, 1.0)
    hsum_safe = np.where(active, hLs + hRs, 1.0)

    cL = hLs * a
    cR = hRs * a
    piL = 0.5 * g * hLs * hLs
    piR = 0.5 * g * hRs * hRs

    uSul = np.where(
        active,
        (hLs * unL + hRs * unR) / hsum_safe - g * (hRs - hLs) / (2.0 * a_safe),
        0.0,
    )
    if n_man > 0.0:
        if isotropic:
            vSul = np.where(
                active,
                (hLs * utL + hRs * utR) / hsum_safe - (g * dn / (2.0 * a_safe * dtan)) * deta_tan,
                0.0,
            )
            u_mag = np.sqrt(uSul * uSul + vSul * vSul)
        else:
            u_mag = np.abs(uSul)
        s = np.power(np.maximum(hbar, 0.0), 2.0 / 3.0)
        rad = np.sqrt(s * s + (2.0 * dn * g * n_man * n_man * friction_scale / a_safe) * u_mag)
        theta = np.where(active, (2.0 * s) / np.maximum(s + rad, 1e-30), 0.0)
        uAP = theta * uSul
    else:
        uAP = uSul

    dL = np.maximum(a + uAP - unL, 0.25 * a_safe)
    dR = np.maximum(a + unR - uAP, 0.25 * a_safe)
    hLss = np.where(hLs > 0.0, a * hLs / dL, 0.0)
    hRss = np.where(hRs > 0.0, a * hRs / dR, 0.0)
    piLs = piL + cL * (unL - uAP)
    piRs = piR + cR * (uAP - unR)

    upw_L = uAP >= 0.0
    h_upw = np.where(upw_L, hLss, hRss)
    ut_upw = np.where(upw_L, utL, utR)
    Fh = np.where(active, h_upw * uAP, 0.0)
    Fqn_L = np.where(active, Fh * uAP + piLs, 0.0) + 0.5 * g * (hL * hL - hLs * hLs)
    Fqn_R = np.where(active, Fh * uAP + piRs, 0.0) + 0.5 * g * (hR * hR - hRs * hRs)
    Fqt = np.where(active, Fh * ut_upw, 0.0)
    return Fh, Fqn_L, Fqn_R, Fqt, a


def _euler_stage_2d(
    h: np.ndarray,
    qx: np.ndarray,
    qy: np.ndarray,
    b: np.ndarray,
    dx: float,
    dy: float,
    dt: float,
    n_man: float,
    bc: str,
    g: float,
    order: int,
    isotropic: bool = True,
    kappa: float = 1.0 - 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """无分裂 2D 有限体积前向欧拉步（含二阶静水 MUSCL 与严格凸裕度 2D Zalesak 非负限幅）。"""
    lamx, lamy = dt / dx, dt / dy
    ux = np.where(h > 0.0, qx / np.where(h > 0.0, h, 1.0), 0.0)
    uy = np.where(h > 0.0, qy / np.where(h > 0.0, h, 1.0), 0.0)
    eta = h + b

    # 横向自由面中心差分（要求中心单元与两侧邻元皆湿，防止单网格干堤产生跨障虚假梯度，并保证静水态恒为 0）
    eta_py = pad_2d(eta, bc, 1, axis=1)
    h_py = pad_2d(h, bc, 1, axis=1)
    wet_y = (h > 0.0) & (h_py[:, :-2] > 0.0) & (h_py[:, 2:] > 0.0)
    deta_y_cell = np.where(wet_y, 0.5 * (eta_py[:, 2:] - eta_py[:, :-2]), 0.0)
    deta_y_xface = 0.5 * (pad_2d(deta_y_cell, bc, 1, axis=0)[:-1, :] + pad_2d(deta_y_cell, bc, 1, axis=0)[1:, :])

    eta_px = pad_2d(eta, bc, 1, axis=0)
    h_px = pad_2d(h, bc, 1, axis=0)
    wet_x = (h > 0.0) & (h_px[:-2, :] > 0.0) & (h_px[2:, :] > 0.0)
    deta_x_cell = np.where(wet_x, 0.5 * (eta_px[2:, :] - eta_px[:-2, :]), 0.0)
    deta_x_yface = 0.5 * (pad_2d(deta_x_cell, bc, 1, axis=1)[:, :-1] + pad_2d(deta_x_cell, bc, 1, axis=1)[:, 1:])

    # --- X 方向一阶底盘 ---
    hx = pad_2d(h, bc, 2, axis=0)
    ux_x = pad_2d(ux, bc, 2, axis=0, negate=True)
    uy_x = pad_2d(uy, bc, 2, axis=0)
    bx = pad_2d(b, bc, 2, axis=0)
    etax = hx + bx
    Fhx_lo, FqxxL_lo, FqxxR_lo, Fqxy_lo, _ = ap_suliciu_flux_2d_dir(
        hx[1:-2, :], ux_x[1:-2, :], uy_x[1:-2, :], bx[1:-2, :],
        hx[2:-1, :], ux_x[2:-1, :], uy_x[2:-1, :], bx[2:-1, :],
        deta_y_xface, dx, dy, n_man, g, isotropic=isotropic,
    )

    # --- Y 方向一阶底盘 ---
    hy = pad_2d(h, bc, 2, axis=1)
    uy_y = pad_2d(uy, bc, 2, axis=1, negate=True)
    ux_y = pad_2d(ux, bc, 2, axis=1)
    by = pad_2d(b, bc, 2, axis=1)
    etay = hy + by
    Fhy_lo, FqyyL_lo, FqyyR_lo, Fqyx_lo, _ = ap_suliciu_flux_2d_dir(
        hy[:, 1:-2], uy_y[:, 1:-2], ux_y[:, 1:-2], by[:, 1:-2],
        hy[:, 2:-1], uy_y[:, 2:-1], ux_y[:, 2:-1], by[:, 2:-1],
        deta_x_yface, dy, dx, n_man, g, isotropic=isotropic,
    )

    h_lo = h - lamx * (Fhx_lo[1:, :] - Fhx_lo[:-1, :]) - lamy * (Fhy_lo[:, 1:] - Fhy_lo[:, :-1])
    if order == 1:
        qx_n = qx - lamx * (FqxxL_lo[1:, :] - FqxxR_lo[:-1, :]) - lamy * (Fqyx_lo[:, 1:] - Fqyx_lo[:, :-1])
        qy_n = qy - lamx * (Fqxy_lo[1:, :] - Fqxy_lo[:-1, :]) - lamy * (FqyyL_lo[:, 1:] - FqyyR_lo[:, :-1])
        return h_lo, qx_n, qy_n

    # --- 2D 对称五点干邻域掩码与面对偶乘积高阶摩阻分配（精确逐单元单位分解 + 严格 D4 对称性）---
    d_ref = max(dx, dy)
    dry_5pt = (
        (h <= 0.0)
        | (h_px[:-2, :] <= 0.0) | (h_px[2:, :] <= 0.0)
        | (h_py[:, :-2] <= 0.0) | (h_py[:, 2:] <= 0.0)
    )
    if n_man > 0.0:
        h83_c = np.power(np.maximum(h, 0.0), 8.0 / 3.0)
        gam_ap_c = h83_c / (h83_c + (d_ref * g * n_man * n_man) ** 2)
    else:
        gam_ap_c = np.ones_like(h)
    gam_fric = np.where(dry_5pt, 0.0, gam_ap_c)
    gam_fric_px = pad_2d(gam_fric, bc, 1, axis=0)
    gam_fric_py = pad_2d(gam_fric, bc, 1, axis=1)
    gam_face_x = gam_fric_px[:-1, :] * gam_fric_px[1:, :]
    gam_face_y = gam_fric_py[:, :-1] * gam_fric_py[:, 1:]
    sigma_x = 1.0 - gam_face_x
    sigma_y = 1.0 - gam_face_y

    # --- X 方向二阶重构（含无参数单元局部 AP 斜率阻尼，严格保持 D4 对称性）---
    dhx = vanleer(hx[1:-1, :] - hx[:-2, :], hx[2:, :] - hx[1:-1, :])
    detax = vanleer(etax[1:-1, :] - etax[:-2, :], etax[2:, :] - etax[1:-1, :])
    duxx = vanleer(ux_x[1:-1, :] - ux_x[:-2, :], ux_x[2:, :] - ux_x[1:-1, :])
    duyx = vanleer(uy_x[1:-1, :] - uy_x[:-2, :], uy_x[2:, :] - uy_x[1:-1, :])
    dryx = (hx[:-2, :] <= 0.0) | (hx[1:-1, :] <= 0.0) | (hx[2:, :] <= 0.0)
    if n_man > 0.0:
        h83_x = np.power(np.maximum(hx[1:-1, :], 0.0), 8.0 / 3.0)
        gam_ap_x = h83_x / (h83_x + (d_ref * g * n_man * n_man) ** 2)
    else:
        gam_ap_x = 1.0
    sw_x = np.where(dryx, 0.0, gam_ap_x)
    dhx = sw_x * dhx
    detax = sw_x * detax
    duxx = sw_x * duxx
    duyx = sw_x * duyx

    hx_rm = np.maximum(hx[1:-1, :] + 0.5 * dhx, 0.0)
    hx_lp = np.maximum(hx[1:-1, :] - 0.5 * dhx, 0.0)
    bx_rm = (etax[1:-1, :] + 0.5 * detax) - hx_rm
    bx_lp = (etax[1:-1, :] - 0.5 * detax) - hx_lp
    Fhx_hi, FqxxL_hi, FqxxR_hi, Fqxy_hi, _ = ap_suliciu_flux_2d_dir(
        hx_rm[:-1, :], ux_x[1:-1, :][:-1, :] + 0.5 * duxx[:-1, :], uy_x[1:-1, :][:-1, :] + 0.5 * duyx[:-1, :], bx_rm[:-1, :],
        hx_lp[1:, :], ux_x[1:-1, :][1:, :] - 0.5 * duxx[1:, :], uy_x[1:-1, :][1:, :] - 0.5 * duyx[1:, :], bx_lp[1:, :],
        deta_y_xface, dx, dy, n_man, g, isotropic=isotropic, friction_scale=sigma_x,
    )
    Scen_x = -0.5 * g * (hx_lp[1:-1, :] + hx_rm[1:-1, :]) * (bx_rm[1:-1, :] - bx_lp[1:-1, :])

    # --- Y 方向二阶重构 ---
    dhy = vanleer(hy[:, 1:-1] - hy[:, :-2], hy[:, 2:] - hy[:, 1:-1])
    detay = vanleer(etay[:, 1:-1] - etay[:, :-2], etay[:, 2:] - etay[:, 1:-1])
    duyy = vanleer(uy_y[:, 1:-1] - uy_y[:, :-2], uy_y[:, 2:] - uy_y[:, 1:-1])
    duxy = vanleer(ux_y[:, 1:-1] - ux_y[:, :-2], ux_y[:, 2:] - ux_y[:, 1:-1])
    dryy = (hy[:, :-2] <= 0.0) | (hy[:, 1:-1] <= 0.0) | (hy[:, 2:] <= 0.0)
    if n_man > 0.0:
        h83_y = np.power(np.maximum(hy[:, 1:-1], 0.0), 8.0 / 3.0)
        gam_ap_y = h83_y / (h83_y + (d_ref * g * n_man * n_man) ** 2)
    else:
        gam_ap_y = 1.0
    sw_y = np.where(dryy, 0.0, gam_ap_y)
    dhy = sw_y * dhy
    detay = sw_y * detay
    duyy = sw_y * duyy
    duxy = sw_y * duxy

    hy_rm = np.maximum(hy[:, 1:-1] + 0.5 * dhy, 0.0)
    hy_lp = np.maximum(hy[:, 1:-1] - 0.5 * dhy, 0.0)
    by_rm = (etay[:, 1:-1] + 0.5 * detay) - hy_rm
    by_lp = (etay[:, 1:-1] - 0.5 * detay) - hy_lp
    Fhy_hi, FqyyL_hi, FqyyR_hi, Fqyx_hi, _ = ap_suliciu_flux_2d_dir(
        hy_rm[:, :-1], uy_y[:, 1:-1][:, :-1] + 0.5 * duyy[:, :-1], ux_y[:, 1:-1][:, :-1] + 0.5 * duxy[:, :-1], by_rm[:, :-1],
        hy_lp[:, 1:], uy_y[:, 1:-1][:, 1:] - 0.5 * duyy[:, 1:], ux_y[:, 1:-1][:, 1:] - 0.5 * duxy[:, 1:], by_lp[:, 1:],
        deta_x_yface, dy, dx, n_man, g, isotropic=isotropic, friction_scale=sigma_y,
    )
    Scen_y = -0.5 * g * (hy_lp[:, 1:-1] + hy_rm[:, 1:-1]) * (by_rm[:, 1:-1] - by_lp[:, 1:-1])

    # 2D 互补无除法各向同性单元中心非刚性曼宁源项（面对偶分解：gamma_cell_x + 0.5*(sigma_x_L+sigma_x_R) == 1）
    if n_man > 0.0:
        h_c = np.maximum(h, 0.0)
        denom_2d = np.power(h_c, 8.0 / 3.0) + (d_ref * g * n_man * n_man) ** 2
        base_2d = np.where(dry_5pt, 0.0, (np.power(h_c, 1.0 / 3.0) * g * n_man * n_man) / denom_2d)
        nbr_x_avg = 0.5 * (gam_fric_px[:-2, :] + gam_fric_px[2:, :])
        nbr_y_avg = 0.5 * (gam_fric_py[:, :-2] + gam_fric_py[:, 2:])
        coef_2d_x = nbr_x_avg * base_2d
        coef_2d_y = nbr_y_avg * base_2d
        if isotropic:
            qmag_2d = np.hypot(qx, qy)
            S_fric_x = -coef_2d_x * qmag_2d * qx
            S_fric_y = -coef_2d_y * qmag_2d * qy
        else:
            S_fric_x = -coef_2d_x * np.abs(qx) * qx
            S_fric_y = -coef_2d_y * np.abs(qy) * qy
    else:
        S_fric_x = np.zeros_like(qx)
        S_fric_y = np.zeros_like(qy)

    # --- 2D 严格凸裕度 Zalesak 非负限幅 ---
    Ahx = Fhx_hi - Fhx_lo
    Ahy = Fhy_hi - Fhy_lo
    P_out = (
        lamx * (np.maximum(Ahx[1:, :], 0.0) + np.maximum(-Ahx[:-1, :], 0.0))
        + lamy * (np.maximum(Ahy[:, 1:], 0.0) + np.maximum(-Ahy[:, :-1], 0.0))
    )
    R_cell = np.where(P_out > 0.0, np.minimum(1.0, (kappa * np.maximum(h_lo, 0.0)) / np.maximum(P_out, 1e-30)), 1.0)
    Rx = pad_2d(R_cell, bc, 1, axis=0)
    Ry = pad_2d(R_cell, bc, 1, axis=1)
    bx_lim = np.minimum(Rx[:-1, :], Rx[1:, :])
    by_lim = np.minimum(Ry[:, :-1], Ry[:, 1:])
    bc_x = np.minimum(bx_lim[:-1, :], bx_lim[1:, :])
    bc_y = np.minimum(by_lim[:, :-1], by_lim[:, 1:])
    bc_fric = np.minimum(bc_x, bc_y)

    Fhx = Fhx_lo + bx_lim * Ahx
    FqxxL = FqxxL_lo + bx_lim * (FqxxL_hi - FqxxL_lo)
    FqxxR = FqxxR_lo + bx_lim * (FqxxR_hi - FqxxR_lo)
    Fqxy = Fqxy_lo + bx_lim * (Fqxy_hi - Fqxy_lo)

    Fhy = Fhy_lo + by_lim * Ahy
    FqyyL = FqyyL_lo + by_lim * (FqyyL_hi - FqyyL_lo)
    FqyyR = FqyyR_lo + by_lim * (FqyyR_hi - FqyyR_lo)
    Fqyx = Fqyx_lo + by_lim * (Fqyx_hi - Fqyx_lo)

    hn = h - lamx * (Fhx[1:, :] - Fhx[:-1, :]) - lamy * (Fhy[:, 1:] - Fhy[:, :-1])
    qx_n = (
        qx - lamx * (FqxxL[1:, :] - FqxxR[:-1, :]) - lamy * (Fqyx[:, 1:] - Fqyx[:, :-1])
        + lamx * bc_x * Scen_x + dt * bc_fric * S_fric_x
    )
    qy_n = (
        qy - lamx * (Fqxy[1:, :] - Fqxy[:-1, :]) - lamy * (FqyyL[:, 1:] - FqyyR[:, :-1])
        + lamy * bc_y * Scen_y + dt * bc_fric * S_fric_y
    )
    return hn, qx_n, qy_n


def _max_wave_speeds_2d(
    h: np.ndarray, qx: np.ndarray, qy: np.ndarray, b: np.ndarray, bc: str, g: float
) -> tuple[float, float]:
    """按界面计算 2D 认证波速上界 max(a_x), max(a_y)，与 1D 及定理 4.10(4) 无相交波扇 CFL 严格一致。"""
    ux = np.where(h > 0.0, qx / np.where(h > 0.0, h, 1.0), 0.0)
    uy = np.where(h > 0.0, qy / np.where(h > 0.0, h, 1.0), 0.0)
    hx = pad_2d(h, bc, 1, axis=0)
    ux_x = pad_2d(ux, bc, 1, axis=0, negate=True)
    bx = pad_2d(b, bc, 1, axis=0)
    bstar_x = np.maximum(bx[:-1, :], bx[1:, :])
    hLs_x = np.maximum(hx[:-1, :] + bx[:-1, :] - bstar_x, 0.0)
    hRs_x = np.maximum(hx[1:, :] + bx[1:, :] - bstar_x, 0.0)
    ax = float(np.max(
        4.0 * np.maximum(np.abs(ux_x[:-1, :]), np.abs(ux_x[1:, :]))
        + 3.0 * np.sqrt(g * np.maximum(hLs_x, hRs_x))
    )) + 1e-12

    hy = pad_2d(h, bc, 1, axis=1)
    uy_y = pad_2d(uy, bc, 1, axis=1, negate=True)
    by = pad_2d(b, bc, 1, axis=1)
    bstar_y = np.maximum(by[:, :-1], by[:, 1:])
    hLs_y = np.maximum(hy[:, :-1] + by[:, :-1] - bstar_y, 0.0)
    hRs_y = np.maximum(hy[:, 1:] + by[:, 1:] - bstar_y, 0.0)
    ay = float(np.max(
        4.0 * np.maximum(np.abs(uy_y[:, :-1]), np.abs(uy_y[:, 1:]))
        + 3.0 * np.sqrt(g * np.maximum(hLs_y, hRs_y))
    )) + 1e-12
    return ax, ay


def ap_suliciu_energy_flux_2d_dir(
    hL: np.ndarray,
    unL: np.ndarray,
    utL: np.ndarray,
    bL: np.ndarray,
    hR: np.ndarray,
    unR: np.ndarray,
    utR: np.ndarray,
    bR: np.ndarray,
    deta_tan: np.ndarray,
    dn: float,
    dtan: float,
    n_man: float,
    g: float = 9.81,
    isotropic: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """计算 2D AP-Suliciu-HR1 的单元局部能量通量 G = G_1D + 0.5*Fh*ut_upw^2 与接触波摩阻耗散 D_fric。"""
    bstar = np.maximum(bL, bR)
    hLs = np.maximum(hL + bL - bstar, 0.0)
    hRs = np.maximum(hR + bR - bstar, 0.0)
    hbar = 0.5 * (hLs + hRs)
    active = hbar > 0.0

    Umax = np.maximum(np.abs(unL), np.abs(unR))
    Hmax = np.maximum(hLs, hRs)
    a = np.where(active, 4.0 * Umax + 3.0 * np.sqrt(g * Hmax), 0.0)
    a_safe = np.where(active, a, 1.0)
    hsum_safe = np.where(active, hLs + hRs, 1.0)
    cL, cR = hLs * a, hRs * a
    piL, piR = 0.5 * g * hLs * hLs, 0.5 * g * hRs * hRs
    uSul = np.where(active, (hLs * unL + hRs * unR) / hsum_safe - g * (hRs - hLs) / (2.0 * a_safe), 0.0)
    if n_man > 0.0:
        if isotropic:
            vSul = np.where(
                active,
                (hLs * utL + hRs * utR) / hsum_safe - (g * dn / (2.0 * a_safe * dtan)) * deta_tan,
                0.0,
            )
            u_mag = np.sqrt(uSul * uSul + vSul * vSul)
        else:
            u_mag = np.abs(uSul)
        s = np.power(np.maximum(hbar, 0.0), 2.0 / 3.0)
        rad = np.sqrt(s * s + (2.0 * dn * g * n_man * n_man / a_safe) * u_mag)
        theta = np.where(active, (2.0 * s) / np.maximum(s + rad, 1e-30), 0.0)
        uAP = theta * uSul
    else:
        uAP = uSul

    dL = np.maximum(a + uAP - unL, 0.25 * a_safe)
    dR = np.maximum(a + unR - uAP, 0.25 * a_safe)
    hLss = np.where(hLs > 0.0, a * hLs / dL, 0.0)
    hRss = np.where(hRs > 0.0, a * hRs / dR, 0.0)
    piLs = piL + cL * (unL - uAP)
    piRs = piR + cR * (uAP - unR)

    upw_L = uAP >= 0.0
    h_upw = np.where(upw_L, hLss, hRss)
    ut_upw = np.where(upw_L, utL, utR)
    Fh = np.where(active, h_upw * uAP, 0.0)
    h_side = np.where(upw_L, hLs, hRs)
    d_side = np.where(upw_L, dL, dR)
    pi_side = np.where(upw_L, piLs, piRs)
    du_side = np.where(upw_L, unL - uAP, uAP - unR)
    delta_p = 0.5 * g * h_side + a * du_side - 0.5 * g * (a * a * h_side) / (d_side * d_side)
    G_1d = np.where(
        active,
        Fh * (0.5 * uAP * uAP + g * (h_upw + bstar))
        + uAP * (pi_side - 0.5 * g * h_upw * h_upw)
        + (uAP * h_side / (2.0 * a_safe * d_side)) * delta_p * delta_p,
        0.0,
    )
    G_2d = G_1d + 0.5 * Fh * ut_upw * ut_upw
    D_fric = np.where(active, -uAP * (piRs - piLs), 0.0)
    return G_2d, D_fric, uAP


def solve_2d_ap_suliciu(
    h0: np.ndarray,
    qx0: np.ndarray,
    qy0: np.ndarray,
    b: np.ndarray,
    dx: float,
    dy: float,
    T: float,
    manning_n: float,
    bc: str = "reflective",
    g: float = 9.81,
    order: int = 2,
    cfl: float = 0.38,
    isotropic: bool = True,
    stiff_bypass: bool = False,
) -> dict:
    """运行 2D AP-Suliciu-HR1 (order=1) 或 AP-Suliciu-HR2 (order=2)，支持各向同性/方向解耦与可选自适应刚性旁路。"""
    h = h0.astype(float).copy()
    qx = qx0.astype(float).copy()
    qy = qy0.astype(float).copy()
    b_work = b.astype(float) - float(np.min(b))
    t = 0.0
    min_h_ever = float(np.min(h))
    max_dry_q_ever = 0.0
    max_energy_inc = 0.0
    n_steps = 0
    flux_evals = 0
    cfl_retries = 0
    stiff_bypass_steps = 0
    n_faces_2d = (h.shape[0] + 1) * h.shape[1] + h.shape[0] * (h.shape[1] + 1)
    d_ref = max(dx, dy)
    e_prev = float(np.sum(cell_energy_2d(h, qx, qy, b_work, g)))

    while t < T - 1e-14:
        ax, ay = _max_wave_speeds_2d(h, qx, qy, b_work, bc, g)
        dt = min(cfl / (ax / dx + ay / dy), T - t)
        do_bypass = False
        if order == 2 and stiff_bypass and manning_n > 0.0:
            wet = h > 0.0
            if np.any(wet):
                h83 = np.power(h[wet], 8.0 / 3.0)
                gam_ap_max = float(np.max(h83 / (h83 + (d_ref * g * manning_n * manning_n) ** 2)))
                do_bypass = gam_ap_max < 1e-3

        if order == 1 or do_bypass:
            hn, qxn, qyn = _euler_stage_2d(h, qx, qy, b_work, dx, dy, dt, manning_n, bc, g, order=1, isotropic=isotropic)
            flux_evals += n_faces_2d
            if do_bypass:
                stiff_bypass_steps += 1
            min_h_ever = min(min_h_ever, float(np.min(hn)))
            if np.any(hn <= 0.0):
                max_dry_q_ever = max(max_dry_q_ever, float(np.max(np.hypot(qxn[hn <= 0.0], qyn[hn <= 0.0]))))
            h, qx, qy = hn, qxn, qyn
        else:
            # 2D 两阶段 CFL 检验与自适应时间步回退
            stage2_cap_2d = 0.40 if cfl <= 0.40 else 0.50
            while True:
                h1, qx1, qy1 = _euler_stage_2d(h, qx, qy, b_work, dx, dy, dt, manning_n, bc, g, order=2, isotropic=isotropic)
                flux_evals += 2 * n_faces_2d
                ax1, ay1 = _max_wave_speeds_2d(h1, qx1, qy1, b_work, bc, g)
                if dt * (ax1 / dx + ay1 / dy) <= stage2_cap_2d + 1e-14:
                    break
                dt = min(0.5 * dt, cfl / (ax1 / dx + ay1 / dy))
                cfl_retries += 1

            min_h_ever = min(min_h_ever, float(np.min(h1)))
            if np.any(h1 <= 0.0):
                max_dry_q_ever = max(max_dry_q_ever, float(np.max(np.hypot(qx1[h1 <= 0.0], qy1[h1 <= 0.0]))))
            h2, qx2, qy2 = _euler_stage_2d(h1, qx1, qy1, b_work, dx, dy, dt, manning_n, bc, g, order=2, isotropic=isotropic)
            flux_evals += 2 * n_faces_2d
            min_h_ever = min(min_h_ever, float(np.min(h2)))
            if np.any(h2 <= 0.0):
                max_dry_q_ever = max(max_dry_q_ever, float(np.max(np.hypot(qx2[h2 <= 0.0], qy2[h2 <= 0.0]))))
            h = 0.5 * (h + h2)
            qx = 0.5 * (qx + qx2)
            qy = 0.5 * (qy + qy2)

        e_now = float(np.sum(cell_energy_2d(h, qx, qy, b_work, g)))
        max_energy_inc = max(max_energy_inc, e_now - e_prev)
        e_prev = e_now
        t += dt
        n_steps += 1

    return {
        "h": h, "qx": qx, "qy": qy,
        "min_h_ever": min_h_ever,
        "max_dry_q_ever": max_dry_q_ever,
        "max_energy_increase": max_energy_inc,
        "n_steps": n_steps,
        "flux_evals": flux_evals,
        "cfl_retries": cfl_retries,
        "stiff_bypass_steps": stiff_bypass_steps,
    }


def solve_2d_baseline_rusanov(
    h0: np.ndarray,
    qx0: np.ndarray,
    qy0: np.ndarray,
    b: np.ndarray,
    dx: float,
    dy: float,
    T: float,
    manning_n: float,
    bc: str = "reflective",
    g: float = 9.81,
    cfl: float = 0.45,
) -> dict:
    """经典 2D 一阶 Audusse-Rusanov + 分裂点隐式曼宁摩阻（二维对照基线）。"""
    h = h0.astype(float).copy()
    qx = qx0.astype(float).copy()
    qy = qy0.astype(float).copy()
    t = 0.0
    eps_dry = 1e-6
    min_h_ever = float(np.min(h))
    max_energy_inc = 0.0
    n_steps = 0
    e_prev = float(np.sum(cell_energy_2d(h, qx, qy, b, g)))

    while t < T - 1e-14:
        ux = np.where(h > eps_dry, qx / np.maximum(h, eps_dry), 0.0)
        uy = np.where(h > eps_dry, qy / np.maximum(h, eps_dry), 0.0)
        c = np.sqrt(g * np.maximum(h, 0.0))
        ax = float(np.max(np.abs(ux) + c)) + 1e-12
        ay = float(np.max(np.abs(uy) + c)) + 1e-12
        dt = min(cfl / (ax / dx + ay / dy), T - t)
        lamx, lamy = dt / dx, dt / dy

        # X
        hx = pad_2d(h, bc, 1, axis=0)
        uxx = pad_2d(ux, bc, 1, axis=0, negate=True)
        uyx = pad_2d(uy, bc, 1, axis=0)
        bx = pad_2d(b, bc, 1, axis=0)
        bsx = np.maximum(bx[:-1, :], bx[1:, :])
        hLx = np.maximum(hx[:-1, :] + bx[:-1, :] - bsx, 0.0)
        hRx = np.maximum(hx[1:, :] + bx[1:, :] - bsx, 0.0)
        qLx, qRx = hLx * uxx[:-1, :], hRx * uxx[1:, :]
        ax_f = np.maximum(np.abs(uxx[:-1, :]) + np.sqrt(g * hLx), np.abs(uxx[1:, :]) + np.sqrt(g * hRx))
        Fhx = 0.5 * (qLx + qRx) - 0.5 * ax_f * (hRx - hLx)
        Fqxx = 0.5 * (qLx * uxx[:-1, :] + 0.5 * g * hLx * hLx + qRx * uxx[1:, :] + 0.5 * g * hRx * hRx) - 0.5 * ax_f * (qRx - qLx)
        Fqxy = 0.5 * (qLx * uyx[:-1, :] + qRx * uyx[1:, :]) - 0.5 * ax_f * (hRx * uyx[1:, :] - hLx * uyx[:-1, :])
        Sx = 0.5 * g * (hLx[1:, :] ** 2 - h * h) + 0.5 * g * (h * h - hRx[:-1, :] ** 2)

        # Y
        hy = pad_2d(h, bc, 1, axis=1)
        uyy = pad_2d(uy, bc, 1, axis=1, negate=True)
        uxy = pad_2d(ux, bc, 1, axis=1)
        by = pad_2d(b, bc, 1, axis=1)
        bsy = np.maximum(by[:, :-1], by[:, 1:])
        hLy = np.maximum(hy[:, :-1] + by[:, :-1] - bsy, 0.0)
        hRy = np.maximum(hy[:, 1:] + by[:, 1:] - bsy, 0.0)
        qLy, qRy = hLy * uyy[:, :-1], hRy * uyy[:, 1:]
        ay_f = np.maximum(np.abs(uyy[:, :-1]) + np.sqrt(g * hLy), np.abs(uyy[:, 1:]) + np.sqrt(g * hRy))
        Fhy = 0.5 * (qLy + qRy) - 0.5 * ay_f * (hRy - hLy)
        Fqyy = 0.5 * (qLy * uyy[:, :-1] + 0.5 * g * hLy * hLy + qRy * uyy[:, 1:] + 0.5 * g * hRy * hRy) - 0.5 * ay_f * (qRy - qLy)
        Fqyx = 0.5 * (qLy * uxy[:, :-1] + qRy * uxy[:, 1:]) - 0.5 * ay_f * (hRy * uxy[:, 1:] - hLy * uxy[:, :-1])
        Sy = 0.5 * g * (hLy[:, 1:] ** 2 - h * h) + 0.5 * g * (h * h - hRy[:, :-1] ** 2)

        hn = h - lamx * (Fhx[1:, :] - Fhx[:-1, :]) - lamy * (Fhy[:, 1:] - Fhy[:, :-1])
        qxn = qx - lamx * (Fqxx[1:, :] - Fqxx[:-1, :]) - lamy * (Fqyx[:, 1:] - Fqyx[:, :-1]) + lamx * Sx
        qyn = qy - lamx * (Fqxy[1:, :] - Fqxy[:-1, :]) - lamy * (Fqyy[:, 1:] - Fqyy[:, :-1]) + lamy * Sy

        if manning_n > 0.0:
            wet = hn > eps_dry
            if np.any(wet):
                umag = np.sqrt(qxn[wet] ** 2 + qyn[wet] ** 2) / hn[wet]
                denom = 1.0 + dt * g * (manning_n ** 2) * umag / np.power(hn[wet], 4.0 / 3.0)
                qxn[wet] /= denom
                qyn[wet] /= denom
            qxn[~wet] = 0.0
            qyn[~wet] = 0.0

        min_h_ever = min(min_h_ever, float(np.min(hn)))
        h = np.maximum(hn, 0.0)
        qx = np.where(h > 0.0, qxn, 0.0)
        qy = np.where(h > 0.0, qyn, 0.0)
        e_now = float(np.sum(cell_energy_2d(h, qx, qy, b, g)))
        max_energy_inc = max(max_energy_inc, e_now - e_prev)
        e_prev = e_now
        t += dt
        n_steps += 1

    return {
        "h": h, "qx": qx, "qy": qy,
        "min_h_ever": min_h_ever,
        "max_energy_increase": max_energy_inc,
        "n_steps": n_steps,
    }


# --------------------------------------------------------------------------- #
# 公平对照基线：二阶 MUSCL-HLL + Strang 精确曼宁 ODE (1D/2D) 与 1D 黏性修正 AP-HLL
# --------------------------------------------------------------------------- #
def _manning_exact_ode_1d(h: np.ndarray, q: np.ndarray, tau: float, n_man: float, g: float) -> np.ndarray:
    """非线性曼宁 ODE dq/dt = -g*n^2*|q|*q/h^(7/3) 在固定 h 下的无除法精确解析解。"""
    if n_man <= 0.0 or tau <= 0.0:
        return q
    h73 = np.power(np.maximum(h, 0.0), 7.0 / 3.0)
    denom = h73 + tau * g * (n_man ** 2) * np.abs(q)
    return np.where(h > 0.0, (h73 / np.maximum(denom, 1e-30)) * q, 0.0)


def _manning_exact_ode_2d(
    h: np.ndarray, qx: np.ndarray, qy: np.ndarray, tau: float, n_man: float, g: float
) -> tuple[np.ndarray, np.ndarray]:
    """2D 各向同性非线性曼宁 ODE dq/dt = -g*n^2*|q|*q/h^(7/3) 的无除法精确解析解。"""
    if n_man <= 0.0 or tau <= 0.0:
        return qx, qy
    h73 = np.power(np.maximum(h, 0.0), 7.0 / 3.0)
    qmag = np.hypot(qx, qy)
    denom = h73 + tau * g * (n_man ** 2) * qmag
    fac = np.where(h > 0.0, h73 / np.maximum(denom, 1e-30), 0.0)
    return fac * qx, fac * qy


def _muscl_hll_euler_1d(
    h: np.ndarray, q: np.ndarray, b: np.ndarray, dx: float, dt: float, bc: str, g: float = 9.81
) -> tuple[np.ndarray, np.ndarray]:
    """无摩阻 1D 二阶静水 Van Leer MUSCL-HLL 前向欧拉步。"""
    hp = pad_1d(h, bc, 2)
    qp = pad_1d(q, bc, 2, negate=True)
    bp = pad_1d(b, bc, 2)
    up = np.where(hp > 0.0, qp / np.where(hp > 0.0, hp, 1.0), 0.0)
    etap = hp + bp

    dh = vanleer(hp[1:-1] - hp[:-2], hp[2:] - hp[1:-1])
    deta = vanleer(etap[1:-1] - etap[:-2], etap[2:] - etap[1:-1])
    du = vanleer(up[1:-1] - up[:-2], up[2:] - up[1:-1])
    dry_nbr = (hp[:-2] <= 0.0) | (hp[1:-1] <= 0.0) | (hp[2:] <= 0.0)
    dh = np.where(dry_nbr, 0.0, dh)
    deta = np.where(dry_nbr, 0.0, deta)
    du = np.where(dry_nbr, 0.0, du)

    h_rm = np.maximum(hp[1:-1] + 0.5 * dh, 0.0)
    h_lp = np.maximum(hp[1:-1] - 0.5 * dh, 0.0)
    b_rm = (etap[1:-1] + 0.5 * deta) - h_rm
    b_lp = (etap[1:-1] - 0.5 * deta) - h_lp
    u_rm = up[1:-1] + 0.5 * du
    u_lp = up[1:-1] - 0.5 * du

    hL, hR = h_rm[:-1], h_lp[1:]
    bL, bR = b_rm[:-1], b_lp[1:]
    uL, uR = u_rm[:-1], u_lp[1:]

    bstar = np.maximum(bL, bR)
    hLs = np.maximum(hL + bL - bstar, 0.0)
    hRs = np.maximum(hR + bR - bstar, 0.0)
    qLs, qRs = hLs * uL, hRs * uR
    sL = np.minimum(uL - np.sqrt(g * hLs), uR - np.sqrt(g * hRs))
    sR = np.maximum(uL + np.sqrt(g * hLs), uR + np.sqrt(g * hRs))
    denom = np.maximum(sR - sL, 1e-14)
    Fh = np.where(sL >= 0.0, qLs, np.where(sR <= 0.0, qRs, (sR * qLs - sL * qRs + sL * sR * (hRs - hLs)) / denom))
    fqL = qLs * uL + 0.5 * g * hLs * hLs
    fqR = qRs * uR + 0.5 * g * hRs * hRs
    Fq = np.where(sL >= 0.0, fqL, np.where(sR <= 0.0, fqR, (sR * fqL - sL * fqR + sL * sR * (qRs - qLs)) / denom))

    S_r = 0.5 * g * (hLs[1:] ** 2 - h_rm[1:-1] ** 2)
    S_l = 0.5 * g * (h_lp[1:-1] ** 2 - hRs[:-1] ** 2)
    S_cen = -0.5 * g * (h_lp[1:-1] + h_rm[1:-1]) * (b_rm[1:-1] - b_lp[1:-1])

    lam = dt / dx
    hn = np.maximum(h - lam * (Fh[1:] - Fh[:-1]), 0.0)
    qn = q - lam * (Fq[1:] - Fq[:-1]) + lam * (S_r + S_l + S_cen)
    qn = np.where(hn > 0.0, qn, 0.0)
    return hn, qn


def solve_1d_muscl_hll(
    h0: np.ndarray,
    q0: np.ndarray,
    b: np.ndarray,
    dx: float,
    T: float,
    manning_n: float,
    bc: str,
    g: float = 9.81,
    cfl: float = 0.45,
) -> dict:
    """公平二阶基线：1D 二阶静水 Van Leer MUSCL-HLL + SSP-RK2 + Strang 精确隐式曼宁分裂（非 AP）。"""
    h = h0.astype(float).copy()
    q = q0.astype(float).copy()
    t = 0.0
    min_h_ever = float(np.min(h))
    max_energy_inc = 0.0
    n_steps = 0
    e_prev = float(np.sum(cell_energy_1d(h, q, b, g)))

    while t < T - 1e-14:
        u = np.where(h > 1e-12, q / np.maximum(h, 1e-12), 0.0)
        smax = float(np.max(np.abs(u) + np.sqrt(g * np.maximum(h, 0.0)))) + 1e-12
        dt = min(cfl * dx / smax, T - t)
        q_half = _manning_exact_ode_1d(h, q, 0.5 * dt, manning_n, g)
        h1, q1 = _muscl_hll_euler_1d(h, q_half, b, dx, dt, bc, g)
        h2, q2 = _muscl_hll_euler_1d(h1, q1, b, dx, dt, bc, g)
        h = 0.5 * (h + h2)
        q = _manning_exact_ode_1d(h, 0.5 * (q_half + q2), 0.5 * dt, manning_n, g)
        min_h_ever = min(min_h_ever, float(np.min(h)))
        e_now = float(np.sum(cell_energy_1d(h, q, b, g)))
        max_energy_inc = max(max_energy_inc, e_now - e_prev)
        e_prev = e_now
        t += dt
        n_steps += 1

    return {
        "h": h, "q": q, "min_h_ever": min_h_ever,
        "max_energy_increase": max_energy_inc, "n_steps": n_steps,
        "flux_evals": 2 * n_steps * (len(h) + 1),
    }


def solve_1d_ap_hll(
    h0: np.ndarray,
    q0: np.ndarray,
    b: np.ndarray,
    dx: float,
    T: float,
    manning_n: float,
    bc: str,
    g: float = 9.81,
    cfl: float = 0.45,
) -> dict:
    """已发表 AP-Manning 有限体积对照基线：1D 一阶静水非对称黏性修正 AP-HLL（Berthon-Turpault 2010 / Bulteau et al. 2023）。
    采用真实非对称 HLL 波速 s_L, s_R（n=0 时还原精确非对称 HLL，而非对称 Rusanov），并在刚性曼宁极限下通过黏性修正因子 alpha 收敛至扩散波通量。
    """
    h = h0.astype(float).copy()
    q = q0.astype(float).copy()
    t = 0.0
    min_h_ever = float(np.min(h))
    max_energy_inc = 0.0
    n_steps = 0
    e_prev = float(np.sum(cell_energy_1d(h, q, b, g)))

    while t < T - 1e-14:
        u = np.where(h > 1e-12, q / np.maximum(h, 1e-12), 0.0)
        smax = float(np.max(np.abs(u) + np.sqrt(g * np.maximum(h, 0.0)))) + 1e-12
        dt = min(cfl * dx / smax, T - t)
        lam = dt / dx

        hp = pad_1d(h, bc, 1)
        qp = pad_1d(q, bc, 1, negate=True)
        bp = pad_1d(b, bc, 1)
        up = np.where(hp > 1e-12, qp / np.maximum(hp, 1e-12), 0.0)

        bstar = np.maximum(bp[:-1], bp[1:])
        hLs = np.maximum(hp[:-1] + bp[:-1] - bstar, 0.0)
        hRs = np.maximum(hp[1:] + bp[1:] - bstar, 0.0)
        uL, uR = up[:-1], up[1:]
        qLs, qRs = hLs * uL, hRs * uR
        hbar = 0.5 * (hLs + hRs)
        active = hbar > 0.0

        # 非对称 HLL 波速 sL, sR
        sL = np.minimum(uL - np.sqrt(g * hLs), uR - np.sqrt(g * hRs))
        sR = np.maximum(uL + np.sqrt(g * hLs), uR + np.sqrt(g * hRs))
        denom_s = np.maximum(sR - sL, 1e-14)
        subsonic = active & (sL < 0.0) & (sR > 0.0)
        # 亚声速界面有效扩散波速 a_diff = 2*(-sL)*sR/(sR-sL) > 0
        a_diff = np.where(subsonic, (2.0 * (-sL) * sR) / denom_s, 0.0)

        if manning_n > 0.0:
            h53 = np.power(np.maximum(hbar, 0.0), 5.0 / 3.0)
            deta_abs = np.abs(hRs - hLs)
            denom_ap = 2.0 * h53 + a_diff * manning_n * np.sqrt(dx * deta_abs)
            alpha = np.where(subsonic, (2.0 * h53) / np.maximum(denom_ap, 1e-30), 1.0)
        else:
            alpha = np.ones_like(hbar)

        Fh_sub = (sR * qLs - sL * qRs + alpha * sL * sR * (hRs - hLs)) / denom_s
        Fh = np.where(~active, 0.0, np.where(sL >= 0.0, qLs, np.where(sR <= 0.0, qRs, Fh_sub)))

        pL = 0.5 * g * hLs * hLs
        pR = 0.5 * g * hRs * hRs
        fqL = qLs * uL + pL
        fqR = qRs * uR + pR
        Fq_hll = (sR * fqL - sL * fqR + sL * sR * (qRs - qLs)) / denom_s
        Fq_pres = (sR * pL - sL * pR) / denom_s
        Fq_sub = alpha * Fq_hll + (1.0 - alpha) * Fq_pres
        Fq = np.where(~active, 0.0, np.where(sL >= 0.0, fqL, np.where(sR <= 0.0, fqR, Fq_sub)))

        S_r = 0.5 * g * (hLs[1:] ** 2 - h * h)
        S_l = 0.5 * g * (h * h - hRs[:-1] ** 2)

        hn = np.maximum(h - lam * (Fh[1:] - Fh[:-1]), 0.0)
        qn = q - lam * (Fq[1:] - Fq[:-1]) + lam * (S_r + S_l)
        qn = _manning_exact_ode_1d(hn, qn, dt, manning_n, g)

        min_h_ever = min(min_h_ever, float(np.min(hn)))
        h = hn
        q = np.where(h > 0.0, qn, 0.0)
        e_now = float(np.sum(cell_energy_1d(h, q, b, g)))
        max_energy_inc = max(max_energy_inc, e_now - e_prev)
        e_prev = e_now
        t += dt
        n_steps += 1

    return {
        "h": h, "q": q, "min_h_ever": min_h_ever,
        "max_energy_increase": max_energy_inc, "n_steps": n_steps,
        "flux_evals": n_steps * (len(h) + 1),
    }


def _muscl_hll_euler_2d(
    h: np.ndarray, qx: np.ndarray, qy: np.ndarray, b: np.ndarray,
    dx: float, dy: float, dt: float, bc: str, g: float = 9.81,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """无摩阻 2D 二阶静水 Van Leer MUSCL-HLL 前向欧拉步。"""
    lamx, lamy = dt / dx, dt / dy
    ux = np.where(h > 0.0, qx / np.where(h > 0.0, h, 1.0), 0.0)
    uy = np.where(h > 0.0, qy / np.where(h > 0.0, h, 1.0), 0.0)

    def _dir_flux(h_a, un_a, ut_a, b_a, axis):
        hp = pad_2d(h_a, bc, 2, axis=axis)
        unp = pad_2d(un_a, bc, 2, axis=axis, negate=True)
        utp = pad_2d(ut_a, bc, 2, axis=axis)
        bp = pad_2d(b_a, bc, 2, axis=axis)
        etap = hp + bp
        if axis == 0:
            dh = vanleer(hp[1:-1, :] - hp[:-2, :], hp[2:, :] - hp[1:-1, :])
            de = vanleer(etap[1:-1, :] - etap[:-2, :], etap[2:, :] - etap[1:-1, :])
            dun = vanleer(unp[1:-1, :] - unp[:-2, :], unp[2:, :] - unp[1:-1, :])
            dut = vanleer(utp[1:-1, :] - utp[:-2, :], utp[2:, :] - utp[1:-1, :])
            dry = (hp[:-2, :] <= 0.0) | (hp[1:-1, :] <= 0.0) | (hp[2:, :] <= 0.0)
            dh, de, dun, dut = [np.where(dry, 0.0, a) for a in (dh, de, dun, dut)]
            h_rm = np.maximum(hp[1:-1, :] + 0.5 * dh, 0.0)
            h_lp = np.maximum(hp[1:-1, :] - 0.5 * dh, 0.0)
            b_rm = (etap[1:-1, :] + 0.5 * de) - h_rm
            b_lp = (etap[1:-1, :] - 0.5 * de) - h_lp
            un_rm, un_lp = unp[1:-1, :] + 0.5 * dun, unp[1:-1, :] - 0.5 * dun
            ut_rm, ut_lp = utp[1:-1, :] + 0.5 * dut, utp[1:-1, :] - 0.5 * dut
            hL, hR, bL, bR = h_rm[:-1, :], h_lp[1:, :], b_rm[:-1, :], b_lp[1:, :]
            unL, unR, utL, utR = un_rm[:-1, :], un_lp[1:, :], ut_rm[:-1, :], ut_lp[1:, :]
            Scen = -0.5 * g * (h_lp[1:-1, :] + h_rm[1:-1, :]) * (b_rm[1:-1, :] - b_lp[1:-1, :])
            h_rm_in, h_lp_in = h_rm[1:-1, :], h_lp[1:-1, :]
        else:
            dh = vanleer(hp[:, 1:-1] - hp[:, :-2], hp[:, 2:] - hp[:, 1:-1])
            de = vanleer(etap[:, 1:-1] - etap[:, :-2], etap[:, 2:] - etap[:, 1:-1])
            dun = vanleer(unp[:, 1:-1] - unp[:, :-2], unp[:, 2:] - unp[:, 1:-1])
            dut = vanleer(utp[:, 1:-1] - utp[:, :-2], utp[:, 2:] - utp[:, 1:-1])
            dry = (hp[:, :-2] <= 0.0) | (hp[:, 1:-1] <= 0.0) | (hp[:, 2:] <= 0.0)
            dh, de, dun, dut = [np.where(dry, 0.0, a) for a in (dh, de, dun, dut)]
            h_rm = np.maximum(hp[:, 1:-1] + 0.5 * dh, 0.0)
            h_lp = np.maximum(hp[:, 1:-1] - 0.5 * dh, 0.0)
            b_rm = (etap[:, 1:-1] + 0.5 * de) - h_rm
            b_lp = (etap[:, 1:-1] - 0.5 * de) - h_lp
            un_rm, un_lp = unp[:, 1:-1] + 0.5 * dun, unp[:, 1:-1] - 0.5 * dun
            ut_rm, ut_lp = utp[:, 1:-1] + 0.5 * dut, utp[:, 1:-1] - 0.5 * dut
            hL, hR, bL, bR = h_rm[:, :-1], h_lp[:, 1:], b_rm[:, :-1], b_lp[:, 1:]
            unL, unR, utL, utR = un_rm[:, :-1], un_lp[:, 1:], ut_rm[:, :-1], ut_lp[:, 1:]
            Scen = -0.5 * g * (h_lp[:, 1:-1] + h_rm[:, 1:-1]) * (b_rm[:, 1:-1] - b_lp[:, 1:-1])
            h_rm_in, h_lp_in = h_rm[:, 1:-1], h_lp[:, 1:-1]

        bs = np.maximum(bL, bR)
        hLs = np.maximum(hL + bL - bs, 0.0)
        hRs = np.maximum(hR + bR - bs, 0.0)
        qLs, qRs = hLs * unL, hRs * unR
        sL = np.minimum(unL - np.sqrt(g * hLs), unR - np.sqrt(g * hRs))
        sR = np.maximum(unL + np.sqrt(g * hLs), unR + np.sqrt(g * hRs))
        den = np.maximum(sR - sL, 1e-14)
        Fh = np.where(sL >= 0.0, qLs, np.where(sR <= 0.0, qRs, (sR * qLs - sL * qRs + sL * sR * (hRs - hLs)) / den))
        fqnL = qLs * unL + 0.5 * g * hLs * hLs
        fqnR = qRs * unR + 0.5 * g * hRs * hRs
        Fqn = np.where(sL >= 0.0, fqnL, np.where(sR <= 0.0, fqnR, (sR * fqnL - sL * fqnR + sL * sR * (qRs - qLs)) / den))
        Fqt = np.where(Fh >= 0.0, Fh * utL, Fh * utR)
        if axis == 0:
            S_hr = 0.5 * g * (hLs[1:, :] ** 2 - h_rm_in ** 2) + 0.5 * g * (h_lp_in ** 2 - hRs[:-1, :] ** 2)
        else:
            S_hr = 0.5 * g * (hLs[:, 1:] ** 2 - h_rm_in ** 2) + 0.5 * g * (h_lp_in ** 2 - hRs[:, :-1] ** 2)
        return Fh, Fqn, Fqt, S_hr + Scen

    Fhx, Fqxx, Fqxy, Sx = _dir_flux(h, ux, uy, b, axis=0)
    Fhy, Fqyy, Fqyx, Sy = _dir_flux(h, uy, ux, b, axis=1)
    hn = np.maximum(h - lamx * (Fhx[1:, :] - Fhx[:-1, :]) - lamy * (Fhy[:, 1:] - Fhy[:, :-1]), 0.0)
    qxn = qx - lamx * (Fqxx[1:, :] - Fqxx[:-1, :]) - lamy * (Fqyx[:, 1:] - Fqyx[:, :-1]) + lamx * Sx
    qyn = qy - lamx * (Fqxy[1:, :] - Fqxy[:-1, :]) - lamy * (Fqyy[:, 1:] - Fqyy[:, :-1]) + lamy * Sy
    qxn = np.where(hn > 0.0, qxn, 0.0)
    qyn = np.where(hn > 0.0, qyn, 0.0)
    return hn, qxn, qyn


def solve_2d_muscl_hll(
    h0: np.ndarray,
    qx0: np.ndarray,
    qy0: np.ndarray,
    b: np.ndarray,
    dx: float,
    dy: float,
    T: float,
    manning_n: float,
    bc: str = "reflective",
    g: float = 9.81,
    cfl: float = 0.42,
) -> dict:
    """公平二阶基线与无偏 2D 参考求解器：2D 二阶静水 Van Leer MUSCL-HLL + SSP-RK2 + Strang 精确各向同性曼宁分裂。"""
    h = h0.astype(float).copy()
    qx = qx0.astype(float).copy()
    qy = qy0.astype(float).copy()
    t = 0.0
    min_h_ever = float(np.min(h))
    max_energy_inc = 0.0
    n_steps = 0
    e_prev = float(np.sum(cell_energy_2d(h, qx, qy, b, g)))

    while t < T - 1e-14:
        ux = np.where(h > 1e-12, qx / np.maximum(h, 1e-12), 0.0)
        uy = np.where(h > 1e-12, qy / np.maximum(h, 1e-12), 0.0)
        c = np.sqrt(g * np.maximum(h, 0.0))
        ax = float(np.max(np.abs(ux) + c)) + 1e-12
        ay = float(np.max(np.abs(uy) + c)) + 1e-12
        dt = min(cfl / (ax / dx + ay / dy), T - t)

        qxh, qyh = _manning_exact_ode_2d(h, qx, qy, 0.5 * dt, manning_n, g)
        h1, qx1, qy1 = _muscl_hll_euler_2d(h, qxh, qyh, b, dx, dy, dt, bc, g)
        h2, qx2, qy2 = _muscl_hll_euler_2d(h1, qx1, qy1, b, dx, dy, dt, bc, g)
        h = 0.5 * (h + h2)
        qx, qy = _manning_exact_ode_2d(h, 0.5 * (qxh + qx2), 0.5 * (qyh + qy2), 0.5 * dt, manning_n, g)

        min_h_ever = min(min_h_ever, float(np.min(h)))
        e_now = float(np.sum(cell_energy_2d(h, qx, qy, b, g)))
        max_energy_inc = max(max_energy_inc, e_now - e_prev)
        e_prev = e_now
        t += dt
        n_steps += 1

    return {
        "h": h, "qx": qx, "qy": qy,
        "min_h_ever": min_h_ever,
        "max_energy_increase": max_energy_inc,
        "n_steps": n_steps,
    }
