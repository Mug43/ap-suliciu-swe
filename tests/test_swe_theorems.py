"""tests/test_swe_theorems.py —— Lemma 4.1–Theorem 4.10 与 Remark 3.1 的 1D/2D 确定性单元测试。"""
from __future__ import annotations

import unittest
import numpy as np

from src.lib.swe_solver import (
    _euler_stage_2d,
    _max_wave_speeds_2d,
    ap_suliciu_energy_flux_2d_dir,
    ap_suliciu_flux_1d,
    ap_suliciu_flux_2d_dir,
    cell_energy_1d,
    cell_energy_2d,
    pad_2d,
    solve_1d_ap_hll,
    solve_1d_ap_suliciu,
    solve_1d_muscl_hll,
    solve_2d_ap_suliciu,
    solve_2d_muscl_hll,
)


class TestSWETheorems(unittest.TestCase):
    def test_1d_lake_at_rest_emergent_island(self) -> None:
        N = 60
        dx = 10.0 / N
        x = (np.arange(N) + 0.5) * dx
        b = 1.3 * np.exp(-2.5 * (x - 5.0) ** 2)
        h0 = np.maximum(1.0 - b, 0.0)
        q0 = np.zeros(N)
        for order in (1, 2):
            out = solve_1d_ap_suliciu(h0, q0, b, dx, 0.5, manning_n=0.2, bc="reflective", order=order)
            self.assertLess(float(np.max(np.abs(out["h"] - h0))), 1e-13)
            self.assertLess(float(np.max(np.abs(out["q"]))), 1e-13)
            self.assertGreaterEqual(out["min_h_ever"], 0.0)

    def test_1d_flat_bed_mass_positivity_and_entropy(self) -> None:
        N = 80
        dx = 10.0 / N
        x = (np.arange(N) + 0.5) * dx
        b = np.zeros(N)
        h0 = np.where(x < 5.0, 1.0, 0.0)
        q0 = np.zeros(N)
        for order in (1, 2):
            out = solve_1d_ap_suliciu(h0, q0, b, dx, 0.4, manning_n=0.1, bc="reflective", order=order)
            mass_err = abs(float(np.sum(out["h"]) - np.sum(h0))) / float(np.sum(h0))
            self.assertLess(mass_err, 1e-13)
            self.assertGreaterEqual(out["min_h_ever"], 0.0)
            self.assertLessEqual(out["max_energy_increase"], 1e-11)

    def test_1d_asymptotic_diffusive_wave_limit(self) -> None:
        hL = np.array([1.2])
        hR = np.array([1.1])
        bL = np.array([0.2])
        bR = np.array([0.15])
        dx, ntilde = 0.1, 0.05
        bstar = np.maximum(bL, bR)
        hLs = np.maximum(hL + bL - bstar, 0.0)
        hRs = np.maximum(hR + bR - bstar, 0.0)
        hbar = 0.5 * (hLs + hRs)
        deta = hRs - hLs
        q_dw = -(hLs * np.power(hbar, 2.0 / 3.0) / ntilde) * (deta / dx) / np.sqrt(np.abs(deta) / dx)
        errs = []
        for eps in (1e-3, 1e-5, 1e-7):
            Fh = ap_suliciu_flux_1d(hL, np.array([eps * 0.2]), bL, hR, np.array([eps * 0.2]), bR, dx, ntilde / eps)[0]
            errs.append(float((np.abs(Fh / eps - q_dw) / np.abs(q_dw))[0]))
        self.assertLess(errs[-1], 1e-4)
        self.assertLess(errs[1] / errs[0], 0.02)
        self.assertLess(errs[2] / errs[1], 0.02)

    def test_2d_lake_at_rest_and_radial_isotropy(self) -> None:
        nx = ny = 24
        dx = dy = 10.0 / nx
        x = (np.arange(nx) + 0.5) * dx
        y = (np.arange(ny) + 0.5) * dy
        X, Y = np.meshgrid(x, y, indexing="ij")
        r2 = (X - 5.0) ** 2 + (Y - 5.0) ** 2
        b = 1.3 * np.exp(-0.8 * r2)
        h0 = np.maximum(1.0 - b, 0.0)
        z0 = np.zeros_like(h0)
        out = solve_2d_ap_suliciu(h0, z0, z0, b, dx, dy, 0.25, manning_n=0.5, bc="reflective", order=2)
        self.assertLess(float(np.max(np.abs(out["h"] - h0))), 1e-13)
        self.assertLess(float(np.max(np.abs(out["qx"]))), 1e-13)
        self.assertLess(float(np.max(np.abs(out["qy"]))), 1e-13)

        # 2D 径向对称干床强摩阻漫流各向同性验证（h 与 h.T 逐点一致，且无事后清零即满足干床动量为 0）
        b_rad = np.zeros_like(h0)
        h_rad = np.where(r2 < 2.25, 0.8, 0.0)
        out2 = solve_2d_ap_suliciu(h_rad, z0, z0, b_rad, dx, dy, 0.25, manning_n=1.5, bc="reflective", order=2)
        out2_shift = solve_2d_ap_suliciu(h_rad, z0, z0, b_rad + 500.0, dx, dy, 0.25, manning_n=1.5, bc="reflective", order=2)
        self.assertGreaterEqual(out2["min_h_ever"], 0.0)
        self.assertEqual(out2["max_dry_q_ever"], 0.0)
        self.assertLessEqual(out2["max_energy_increase"], 1e-10)
        self.assertLess(float(np.max(np.abs(out2["h"] - out2["h"].T))), 1e-13)
        self.assertLess(float(np.max(np.abs(out2["h"] - out2_shift["h"]))), 1e-13)

    def test_1d_high_order_dry_momentum_admissibility_and_hr2_ec(self) -> None:
        N = 80
        dx = 10.0 / N
        x = (np.arange(N) + 0.5) * dx
        b = np.zeros(N)
        h0 = np.where(x < 5.0, 1.0, 0.0)
        q0 = np.zeros(N)
        # 无事后干床动量清零，检验每级 SSP-RK2 严格满足 h>=0 且 (h==0 => q==0)
        out_hr2 = solve_1d_ap_suliciu(h0, q0, b, dx, 0.5, manning_n=0.05, bc="reflective", order=2)
        self.assertGreaterEqual(out_hr2["min_h_ever"], 0.0)
        self.assertEqual(out_hr2["max_dry_q_ever"], 0.0)
        # 定理 4.9 全局熵认证变体 HR2-EC
        out_ec = solve_1d_ap_suliciu(h0, q0, b, dx, 0.5, manning_n=0.05, bc="reflective", order=2, entropy_cert=True)
        self.assertGreaterEqual(out_ec["min_h_ever"], 0.0)
        self.assertEqual(out_ec["max_dry_q_ever"], 0.0)
        self.assertLessEqual(out_ec["max_energy_increase"], 1e-12)

    def test_1d_ap_one_sided_wet_dry_front(self) -> None:
        # 检验定理 4.5 在单侧干湿前沿 (hL > 0, hR = 0) 的 O(eps) 一致渐近极限
        hL, hR = np.array([0.8]), np.array([0.0])
        bL, bR = np.array([0.0]), np.array([0.0])
        dx, ntilde = 0.1, 0.05
        hbar = 0.5 * hL
        q_dw_front = (hL * np.power(hbar, 2.0 / 3.0) / ntilde) * np.sqrt(hL / dx)
        errs = []
        for eps in (1e-3, 1e-5, 1e-7):
            Fh = ap_suliciu_flux_1d(hL, np.array([eps * 0.1]), bL, hR, np.array([0.0]), bR, dx, ntilde / eps)[0]
            errs.append(float((np.abs(Fh / eps - q_dw_front) / q_dw_front)[0]))
        self.assertLess(errs[-1], 1e-4)
        self.assertLess(errs[1] / errs[0], 0.02)
        self.assertLess(errs[2] / errs[1], 0.02)

    def test_1d_hr2_ssprk2_multistep_ap_convergence(self) -> None:
        # 检验定理 4.8：引入单元局部 AP 斜率阻尼后，完整两步 SSP-RK2 AP-Suliciu-HR2
        # 在 eps -> 0+ 时动量保持 O(eps) 且水深收敛至精确非线性扩散波（含不平地形与干湿前缘）
        N = 40
        dx = 10.0 / N
        x = (np.arange(N) + 0.5) * dx
        b = 0.12 * np.sin(2.0 * np.pi * x / 10.0)
        h0 = 1.0 + 0.2 * np.cos(2.0 * np.pi * x / 10.0) - b
        q0 = np.zeros(N)
        for eps in (1e-3, 1e-4, 1e-5):
            o1 = solve_1d_ap_suliciu(h0, q0, b, dx, 0.15, 1.0 / eps, "periodic", order=1)
            o2 = solve_1d_ap_suliciu(h0, q0, b, dx, 0.15, 1.0 / eps, "periodic", order=2)
            # 确认动量 q/eps 严格与一阶 AP 解一致（无 O(dt) 未阻尼内坡压力污染）
            q1_s = float(np.max(np.abs(o1["q"]))) / eps
            q2_s = float(np.max(np.abs(o2["q"]))) / eps
            self.assertLess(abs(q2_s - q1_s) / max(q1_s, 1e-12), 1e-3)
            dh1 = o1["h"] - h0
            dh2 = o2["h"] - h0
            rel_dh = float(np.sum(np.abs(dh2 - dh1)) / np.sum(np.abs(dh1)))
            self.assertLess(rel_dh, 5e-3)

        # 含干湿前缘的刚性摩阻 HR2 验证
        h_wd = np.where(x < 5.0, 0.8, 0.0)
        b_wd = 0.05 * np.sin(2.0 * np.pi * x / 10.0)
        o_wd = solve_1d_ap_suliciu(h_wd, q0, b_wd, dx, 0.1, 1e4, "reflective", order=2)
        self.assertGreaterEqual(o_wd["min_h_ever"], 0.0)
        self.assertEqual(o_wd["max_dry_q_ever"], 0.0)
        self.assertLess(float(np.max(np.abs(o_wd["q"]))) * 1e4, 5.0)

    def test_randomized_admissible_state_ensemble(self) -> None:
        # 固定随机种子检验 50 组随机允许初值 ×（平底 + 随机变床）共 100 组求解测试（含混合干湿单元与多量级曼宁糙率）
        # 作为对解析定理的有限样本数值回归校验（不替代正文解析证明）
        rng = np.random.default_rng(2026)
        N = 20
        dx = 0.5
        for trial in range(50):
            wet = rng.random(N) > 0.35
            h0 = np.where(wet, rng.uniform(0.05, 1.5, size=N), 0.0)
            u0 = np.where(wet, rng.uniform(-1.5, 1.5, size=N), 0.0)
            q0 = h0 * u0
            n_man = float(rng.choice([0.0, 0.05, 2.5, 500.0]))
            # 平底全离散熵与可容许性检验 (HR1 & HR2-EC)
            b_flat = np.zeros(N)
            o1 = solve_1d_ap_suliciu(h0, q0, b_flat, dx, 0.04, n_man, "periodic", order=1)
            o2 = solve_1d_ap_suliciu(h0, q0, b_flat, dx, 0.04, n_man, "periodic", order=2, entropy_cert=True)
            self.assertGreaterEqual(o1["min_h_ever"], 0.0)
            self.assertEqual(o1["max_dry_q_ever"], 0.0)
            self.assertLessEqual(o1["max_energy_increase"], 1e-11)
            self.assertGreaterEqual(o2["min_h_ever"], 0.0)
            self.assertEqual(o2["max_dry_q_ever"], 0.0)
            self.assertLessEqual(o2["max_energy_increase"], 1e-11)
            # 随机起伏地形可容许性检验 (HR2)
            b_var = rng.uniform(0.0, 0.8, size=N)
            o2v = solve_1d_ap_suliciu(h0, q0, b_var, dx, 0.04, n_man, "reflective", order=2)
            self.assertGreaterEqual(o2v["min_h_ever"], 0.0)
            self.assertEqual(o2v["max_dry_q_ever"], 0.0)

    def test_1d_high_friction_second_order_h_and_q(self) -> None:
        """验证高阶摩阻分配彻底消除固定 n>0 (n=0.2, 0.5) 时 h 与 q 的 O(dx) 降阶。"""
        import math

        def _rel_l1(a: np.ndarray, b: np.ndarray) -> float:
            return float(np.sum(np.abs(a - b)) / max(float(np.sum(np.abs(b))), 1e-12))

        for n_val in (0.2, 0.5):
            hs, qs = {}, {}
            for N in (40, 80, 160, 320):
                dx = 10.0 / N
                x = (np.arange(N) + 0.5) * dx
                b = 0.20 * np.sin(math.pi * x / 10.0) ** 2
                h0 = 1.0 + 0.15 * np.cos(2.0 * math.pi * x / 10.0) - b
                q0 = h0 * (0.60 + 0.30 * np.sin(2.0 * math.pi * x / 10.0))
                o = solve_1d_ap_suliciu(h0, q0, b, dx, 0.25, n_val, "periodic", order=2)
                hs[N], qs[N] = o["h"], o["q"]
            eh80 = _rel_l1(hs[80], hs[160].reshape(80, 2).mean(axis=1))
            eh160 = _rel_l1(hs[160], hs[320].reshape(160, 2).mean(axis=1))
            eq80 = _rel_l1(qs[80], qs[160].reshape(80, 2).mean(axis=1))
            eq160 = _rel_l1(qs[160], qs[320].reshape(160, 2).mean(axis=1))
            self.assertGreater(math.log2(eh80 / eh160), 1.90)
            self.assertGreater(math.log2(eq80 / eq160), 1.90)

    def test_2d_single_cell_dry_levee_wet_gating(self) -> None:
        """验证修正后的式 (25) 湿门控（要求中心单元 h_{i,j}>0）：单网格干堤分隔两侧不同水位静水湖不产生跨障扰动。"""
        nx = ny = 21
        dx = dy = 10.0 / nx
        b = np.zeros((nx, ny))
        b[:, 10] = 2.0  # y 方向单网格干堤
        h0 = np.zeros((nx, ny))
        h0[:, :10] = 0.8
        h0[:, 11:] = 1.4
        z0 = np.zeros_like(h0)
        out = solve_2d_ap_suliciu(h0, z0, z0, b, dx, dy, 0.2, manning_n=1.0, bc="reflective", order=2)
        self.assertLess(float(np.max(np.abs(out["h"] - h0))), 1e-13)
        self.assertLess(float(np.max(np.abs(out["qx"]))), 1e-13)
        self.assertLess(float(np.max(np.abs(out["qy"]))), 1e-13)
        self.assertEqual(float(np.max(out["h"][:, 10])), 0.0)

    def test_1d_stage2_cfl_retry_and_flat_bed_hr2_ec(self) -> None:
        """验证 SSP-RK2 第二阶段 CFL 回退机制，以及在平底无摩阻强激波碰撞算例上真正触发 HR2-EC（无量纲相对容差）。"""
        N = 120
        dx = 10.0 / N
        x = (np.arange(N) + 0.5) * dx
        b = np.zeros(N)
        # 1) 干床溃坝验证 Stage-2 CFL 回退不破坏可容许性
        h_db = np.where(x < 5.0, 1.0, 0.0)
        o_db = solve_1d_ap_suliciu(h_db, np.zeros(N), b, dx, 0.4, 0.05, "reflective", order=2)
        self.assertGreaterEqual(o_db["min_h_ever"], 0.0)
        self.assertEqual(o_db["max_dry_q_ever"], 0.0)
        self.assertGreaterEqual(o_db["cfl_retries"], 0)

        # 2) 平底无摩阻双干床溃坝对撞算例：在定理 4.9 严格适用域（平底 b=0, n=0）内真正触发 HR2-EC（H05）
        #    并验证：无认证 H03 存在正能量过冲，启用 HR2-EC 后完全消除过冲、gamma_lo 分布受控且对高程平移不变
        N_ec = 100
        dx_ec = 10.0 / N_ec
        x_ec = (np.arange(N_ec) + 0.5) * dx_ec
        b_ec = np.zeros(N_ec)
        h_ddb = np.where((x_ec < 2.5) | (x_ec > 7.5), 1.0, 0.0)
        q_ddb = np.zeros(N_ec)
        o_raw = solve_1d_ap_suliciu(h_ddb, q_ddb, b_ec, dx_ec, 0.6, 0.0, "reflective", order=2, sharp_hi=True, entropy_cert=False)
        o_ec = solve_1d_ap_suliciu(h_ddb, q_ddb, b_ec, dx_ec, 0.6, 0.0, "reflective", order=2, sharp_hi=True, entropy_cert=True)
        o_ec_shift = solve_1d_ap_suliciu(h_ddb, q_ddb, b_ec + 500.0, dx_ec, 0.6, 0.0, "reflective", order=2, sharp_hi=True, entropy_cert=True)
        self.assertGreater(o_raw["max_energy_increase"], 1e-6)
        self.assertGreater(o_ec["ec_activations"], 0)
        self.assertEqual(
            o_ec["ec_strict_steps"] + o_ec["ec_tol_steps"] + o_ec["ec_uncertified_steps"],
            o_ec["n_steps"],
        )
        self.assertEqual(o_ec["ec_uncertified_steps"], 0)
        self.assertLessEqual(o_ec["max_energy_increase"], 1e-12)
        self.assertGreater(min(o_ec["ec_gammas"]), 0.99)
        self.assertGreaterEqual(o_ec["min_h_ever"], 0.0)
        self.assertEqual(o_ec["max_dry_q_ever"], 0.0)
        # 基准高程平移不变性（b -> b + 500）
        self.assertEqual(o_ec["ec_activations"], o_ec_shift["ec_activations"])
        self.assertLess(float(np.max(np.abs(o_ec["h"] - o_ec_shift["h"]))), 1e-12)

    def test_fair_baselines_muscl_hll_and_ap_hll(self) -> None:
        """验证新增公平对照基线（1D/2D 二阶 MUSCL-HLL + Strang 精确曼宁；1D 黏性修正 AP-HLL）。"""
        N = 60
        dx = 10.0 / N
        x = (np.arange(N) + 0.5) * dx
        b = 1.3 * np.exp(-2.5 * (x - 5.0) ** 2)
        h0 = np.maximum(1.0 - b, 0.0)
        q0 = np.zeros(N)
        for fn in (solve_1d_muscl_hll, solve_1d_ap_hll):
            out = fn(h0, q0, b, dx, 0.3, manning_n=0.2, bc="reflective")
            self.assertLess(float(np.max(np.abs(out["h"] - h0))), 1e-13)
            self.assertLess(float(np.max(np.abs(out["q"]))), 1e-13)
        # 2D MUSCL-HLL 静水检验
        nx = ny = 16
        d2 = 10.0 / nx
        c2 = (np.arange(nx) + 0.5) * d2
        X2, Y2 = np.meshgrid(c2, c2, indexing="ij")
        b2 = 1.2 * np.exp(-0.8 * ((X2 - 5.0) ** 2 + (Y2 - 5.0) ** 2))
        h2 = np.maximum(1.0 - b2, 0.0)
        z2 = np.zeros_like(h2)
        o2 = solve_2d_muscl_hll(h2, z2, z2, b2, d2, d2, 0.2, manning_n=0.2, bc="reflective")
        self.assertLess(float(np.max(np.abs(o2["h"] - h2))), 1e-13)

    def test_dual_friction_partition_unity_at_wet_dry_front(self) -> None:
        """验证面对偶乘积分配在干湿前沿跳跃处恒满足逐单元精确单位分解（消除 +-25% 错配）。"""
        N = 20
        dx = 0.5
        g = 9.81
        n_man = 0.05
        h = np.where(np.arange(N) < 10, 1.0, 0.0)
        hp = np.concatenate([[h[0], h[0]], h, [h[-1], h[-1]]])
        dry_nbr = (hp[:-2] <= 0.0) | (hp[1:-1] <= 0.0) | (hp[2:] <= 0.0)
        h83 = np.power(np.maximum(hp[1:-1], 0.0), 8.0 / 3.0)
        gam_ap = h83 / (h83 + (dx * g * n_man * n_man) ** 2)
        slope_w = np.where(dry_nbr, 0.0, gam_ap)
        gam_face = slope_w[:-1] * slope_w[1:]
        sigma_face = 1.0 - gam_face
        gam_cell = slope_w[1:-1] * 0.5 * (slope_w[:-2] + slope_w[2:])
        total_weight = gam_cell + 0.5 * sigma_face[:-1] + 0.5 * sigma_face[1:]
        self.assertLess(float(np.max(np.abs(total_weight - 1.0))), 1e-15)

    def test_exact_barenblatt_diffusive_wave_analytical_solution(self) -> None:
        """验证 AP-Suliciu-HR1/HR2 与非对称 AP-HLL 对一维非线性曼宁扩散波精确解析 Barenblatt 自相似移动前沿解的逼近。"""
        N = 120
        L = 10.0
        dx = L / N
        x = (np.arange(N) + 0.5) * dx
        x0 = 5.0
        n_tilde = 0.5
        eps = 0.1  # n = n_tilde / eps = 5.0
        n_man = n_tilde / eps
        C0 = 0.5
        tau0 = 0.25
        tau1 = 0.65

        def _barenblatt(xv: np.ndarray, tau: float) -> np.ndarray:
            xi = np.abs(xv - x0) / (tau ** (3.0 / 8.0))
            inner = np.maximum(C0 - (7.0 / 64.0) * (n_tilde ** 2) * (xi ** 3), 0.0)
            return (tau ** (-3.0 / 8.0)) * np.power(inner, 3.0 / 7.0)

        h0 = _barenblatt(x, tau0)
        h_exact = _barenblatt(x, tau1)
        b = np.zeros(N)
        q0 = np.zeros(N)
        T_phys = (tau1 - tau0) / eps

        o_hr2 = solve_1d_ap_suliciu(h0, q0, b, dx, T_phys, n_man, "reflective", order=2)
        o_aph = solve_1d_ap_hll(h0, q0, b, dx, T_phys, n_man, "reflective")
        err_hr2 = float(np.sum(np.abs(o_hr2["h"] - h_exact)) / np.sum(h_exact))
        err_aph = float(np.sum(np.abs(o_aph["h"] - h_exact)) / np.sum(h_exact))
        self.assertLess(err_hr2, 0.04)
        self.assertLess(err_aph, 0.06)
        self.assertGreaterEqual(o_hr2["min_h_ever"], 0.0)
        self.assertEqual(o_hr2["max_dry_q_ever"], 0.0)
        # 检验非对称 AP-HLL 在 n=0 溃坝上与对称 Rusanov 确有差异
        from src.lib.swe_solver import solve_1d_baseline_rusanov
        h_db = np.where(x < 5.0, 1.0, 0.0)
        o_r0 = solve_1d_baseline_rusanov(h_db, q0, b, dx, 0.3, 0.0, "reflective")
        o_a0 = solve_1d_ap_hll(h_db, q0, b, dx, 0.3, 0.0, "reflective")
        self.assertGreater(float(np.max(np.abs(o_r0["h"] - o_a0["h"]))), 1e-3)

    def test_2d_hr1_flat_bed_cell_local_entropy_and_var_bed_semidiscrete(self) -> None:
        """验证新证明的 2D AP-Suliciu-HR1 机械能定理：
        (1) 平底在 2D 波扇 CFL<=0.40 下满足逐单元全离散机械能不等式；
        (2) 任意 2D 变底床满足逐单元半离散机械能不等式（含干湿台阶与切向迎风耗散）。
        """
        rng = np.random.default_rng(2027)
        nx, ny = 10, 10
        dx, dy = 0.5, 0.4
        g = 9.81
        bc = "periodic"

        def _compute_2d_deta(h: np.ndarray, b: np.ndarray):
            eta = h + b
            eta_py = pad_2d(eta, bc, 1, axis=1)
            h_py = pad_2d(h, bc, 1, axis=1)
            wet_y = (h > 0.0) & (h_py[:, :-2] > 0.0) & (h_py[:, 2:] > 0.0)
            dy_c = np.where(wet_y, 0.5 * (eta_py[:, 2:] - eta_py[:, :-2]), 0.0)
            dy_xf = 0.5 * (pad_2d(dy_c, bc, 1, axis=0)[:-1, :] + pad_2d(dy_c, bc, 1, axis=0)[1:, :])
            eta_px = pad_2d(eta, bc, 1, axis=0)
            h_px = pad_2d(h, bc, 1, axis=0)
            wet_x = (h > 0.0) & (h_px[:-2, :] > 0.0) & (h_px[2:, :] > 0.0)
            dx_c = np.where(wet_x, 0.5 * (eta_px[2:, :] - eta_px[:-2, :]), 0.0)
            dx_yf = 0.5 * (pad_2d(dx_c, bc, 1, axis=1)[:, :-1] + pad_2d(dx_c, bc, 1, axis=1)[:, 1:])
            return dy_xf, dx_yf

        for trial in range(20):
            wet = rng.random((nx, ny)) > 0.30
            h = np.where(wet, rng.uniform(0.05, 1.5, size=(nx, ny)), 0.0)
            ux = np.where(wet, rng.uniform(-1.5, 1.5, size=(nx, ny)), 0.0)
            uy = np.where(wet, rng.uniform(-1.5, 1.5, size=(nx, ny)), 0.0)
            qx, qy = h * ux, h * uy
            n_man = float(rng.choice([0.0, 0.05, 2.5]))

            # (1) 2D 平底逐单元全离散能量不等式 (exact boundary CFL = 0.40)
            b_flat = np.zeros((nx, ny))
            ax, ay = _max_wave_speeds_2d(h, qx, qy, b_flat, bc, g)
            dt = 0.40 / (ax / dx + ay / dy)
            lamx, lamy = dt / dx, dt / dy
            hn, qxn, qyn = _euler_stage_2d(h, qx, qy, b_flat, dx, dy, dt, n_man, bc, g, order=1, isotropic=True)
            dy_xf, dx_yf = _compute_2d_deta(h, b_flat)
            hx = pad_2d(h, bc, 1, axis=0)
            uxx = pad_2d(ux, bc, 1, axis=0)
            uyx = pad_2d(uy, bc, 1, axis=0)
            bx = pad_2d(b_flat, bc, 1, axis=0)
            Gx, Dx, uAPx = ap_suliciu_energy_flux_2d_dir(
                hx[:-1, :], uxx[:-1, :], uyx[:-1, :], bx[:-1, :],
                hx[1:, :], uxx[1:, :], uyx[1:, :], bx[1:, :],
                dy_xf, dx, dy, n_man, g, isotropic=True,
            )
            hy = pad_2d(h, bc, 1, axis=1)
            uyy = pad_2d(uy, bc, 1, axis=1)
            uxy = pad_2d(ux, bc, 1, axis=1)
            by = pad_2d(b_flat, bc, 1, axis=1)
            Gy, Dy, uAPy = ap_suliciu_energy_flux_2d_dir(
                hy[:, :-1], uyy[:, :-1], uxy[:, :-1], by[:, :-1],
                hy[:, 1:], uyy[:, 1:], uxy[:, 1:], by[:, 1:],
                dx_yf, dy, dx, n_man, g, isotropic=True,
            )
            Dx_cell = np.where(uAPx[:-1, :] >= 0.0, Dx[:-1, :], 0.0) + np.where(uAPx[1:, :] < 0.0, Dx[1:, :], 0.0)
            Dy_cell = np.where(uAPy[:, :-1] >= 0.0, Dy[:, :-1], 0.0) + np.where(uAPy[:, 1:] < 0.0, Dy[:, 1:], 0.0)
            res_flat = (
                cell_energy_2d(hn, qxn, qyn, b_flat, g) - cell_energy_2d(h, qx, qy, b_flat, g)
                + lamx * (Gx[1:, :] - Gx[:-1, :]) + lamy * (Gy[:, 1:] - Gy[:, :-1])
                + lamx * Dx_cell + lamy * Dy_cell
            )
            self.assertLessEqual(float(np.max(res_flat)), 1e-11)

            # (2) 2D 任意变底床逐单元半离散能量不等式
            b_var = rng.uniform(0.0, 0.9, size=(nx, ny))
            dy_xf_v, dx_yf_v = _compute_2d_deta(h, b_var)
            bx_v = pad_2d(b_var, bc, 1, axis=0)
            by_v = pad_2d(b_var, bc, 1, axis=1)
            Fhx, FqxxL, FqxxR, Fqxy, _ = ap_suliciu_flux_2d_dir(
                hx[:-1, :], uxx[:-1, :], uyx[:-1, :], bx_v[:-1, :],
                hx[1:, :], uxx[1:, :], uyx[1:, :], bx_v[1:, :],
                dy_xf_v, dx, dy, n_man, g, isotropic=True,
            )
            Fhy, FqyyL, FqyyR, Fqyx, _ = ap_suliciu_flux_2d_dir(
                hy[:, :-1], uyy[:, :-1], uxy[:, :-1], by_v[:, :-1],
                hy[:, 1:], uyy[:, 1:], uxy[:, 1:], by_v[:, 1:],
                dx_yf_v, dy, dx, n_man, g, isotropic=True,
            )
            Gx_v, Dx_v, uAPx_v = ap_suliciu_energy_flux_2d_dir(
                hx[:-1, :], uxx[:-1, :], uyx[:-1, :], bx_v[:-1, :],
                hx[1:, :], uxx[1:, :], uyx[1:, :], bx_v[1:, :],
                dy_xf_v, dx, dy, n_man, g, isotropic=True,
            )
            Gy_v, Dy_v, uAPy_v = ap_suliciu_energy_flux_2d_dir(
                hy[:, :-1], uyy[:, :-1], uxy[:, :-1], by_v[:, :-1],
                hy[:, 1:], uyy[:, 1:], uxy[:, 1:], by_v[:, 1:],
                dx_yf_v, dy, dx, n_man, g, isotropic=True,
            )
            dh_dt = -(Fhx[1:, :] - Fhx[:-1, :]) / dx - (Fhy[:, 1:] - Fhy[:, :-1]) / dy
            dqx_dt = -(FqxxL[1:, :] - FqxxR[:-1, :]) / dx - (Fqyx[:, 1:] - Fqyx[:, :-1]) / dy
            dqy_dt = -(Fqxy[1:, :] - Fqxy[:-1, :]) / dx - (FqyyL[:, 1:] - FqyyR[:, :-1]) / dy
            w_h = g * (h + b_var) - 0.5 * (ux * ux + uy * uy)
            dE_dt = w_h * dh_dt + ux * dqx_dt + uy * dqy_dt
            Dx_cell_v = np.where(uAPx_v[:-1, :] >= 0.0, Dx_v[:-1, :], 0.0) + np.where(uAPx_v[1:, :] < 0.0, Dx_v[1:, :], 0.0)
            Dy_cell_v = np.where(uAPy_v[:, :-1] >= 0.0, Dy_v[:, :-1], 0.0) + np.where(uAPy_v[:, 1:] < 0.0, Dy_v[:, 1:], 0.0)
            res_sd = (
                dE_dt
                + (Gx_v[1:, :] - Gx_v[:-1, :]) / dx + (Gy_v[:, 1:] - Gy_v[:, :-1]) / dy
                + Dx_cell_v / dx + Dy_cell_v / dy
            )
            if np.any(wet):
                self.assertLessEqual(float(np.max(res_sd[wet])), 1e-11)

    def test_1d_ap_degenerate_flat_surface_sqrt_eps(self) -> None:
        """验证退化平坦自由液面 (Delta eta* = 0, u = O(eps)) 在渐近区的 O(sqrt(eps)) 收敛阶。"""
        hL = np.array([1.0])
        hR = np.array([1.0])
        bL = np.array([0.0])
        bR = np.array([0.0])
        dx, ntilde = 0.1, 0.5
        vals = []
        for eps in (1e-5, 1e-7, 1e-9):
            u0 = np.array([eps * 0.5])
            Fh = ap_suliciu_flux_1d(hL, u0, bL, hR, u0, bR, dx, ntilde / eps)[0]
            vals.append(float(abs(Fh[0]) / eps))
        # 每降低 100x eps，退化面通量误差应降低 ~10x (O(sqrt(eps)))
        self.assertAlmostEqual(vals[0] / vals[1], 10.0, delta=0.3)
        self.assertAlmostEqual(vals[1] / vals[2], 10.0, delta=0.1)

    def test_dry_cell_high_order_momentum_fallback_1d_and_2d(self) -> None:
        """验证 Proposition 4.6：当低阶水深为 0 时，1D 与 2D 高阶质量/法向/切向通量均退化至低阶且源项恒零，无事后清零即得 q=0。"""
        # 1D: 干单元与湿单元交替的起伏地形
        N = 16
        dx = 0.5
        b = np.linspace(0.0, 0.5, N)
        h = np.where((np.arange(N) % 3) == 0, 0.0, 0.6)
        q = h * np.linspace(-0.8, 0.8, N)
        o1 = solve_1d_ap_suliciu(h, q, b, dx, 0.05, 0.2, "reflective", order=2)
        self.assertGreaterEqual(o1["min_h_ever"], 0.0)
        self.assertEqual(o1["max_dry_q_ever"], 0.0)
        # 2D: 含干岛、干堤与双向速度场
        nx = ny = 12
        b2 = np.zeros((nx, ny))
        b2[4:8, 4:8] = 2.0
        h2 = np.maximum(0.8 - b2, 0.0)
        qx2 = h2 * 0.6
        qy2 = h2 * (-0.5)
        o2 = solve_2d_ap_suliciu(h2, qx2, qy2, b2, 0.5, 0.5, 0.05, 0.2, "reflective", order=2)
        self.assertGreaterEqual(o2["min_h_ever"], 0.0)
        self.assertEqual(o2["max_dry_q_ever"], 0.0)

    def test_adaptive_stiff_bypass_1d_and_2d(self) -> None:
        """验证 Remark 3.1 / Algorithm 1 Step 3 的可选自适应刚性旁路：
        1D/2D 均匀刚性流态 (max gamma^AP < 1e-3) 减少 75% 通量评估并与 HR1/未旁路 HR2 一致，
        而在 n=0 或 sharp_hi=True (H05) 下保持完全不激活。
        """
        # 1D 均匀刚性流态 (N=40, dx=0.25, n=2.5 => min X > 45 > 31.6 => max gamma^AP < 1e-3)
        N = 40
        dx = 10.0 / N
        x = (np.arange(N) + 0.5) * dx
        b = -0.05 * x + 0.15 * np.exp(-2.0 * (x - 5.0) ** 2)
        h0 = 0.10 + 0.35 * np.exp(-1.5 * (x - 3.5) ** 2)
        q0 = np.zeros(N)
        o_hr1 = solve_1d_ap_suliciu(h0, q0, b, dx, 1.0, 2.5, "transmissive", order=1)
        o_hr2 = solve_1d_ap_suliciu(h0, q0, b, dx, 1.0, 2.5, "transmissive", order=2, stiff_bypass=False)
        o_byp = solve_1d_ap_suliciu(h0, q0, b, dx, 1.0, 2.5, "transmissive", order=2, stiff_bypass=True, entropy_cert=True)
        self.assertEqual(o_hr2["stiff_bypass_steps"], 0)
        self.assertEqual(o_byp["stiff_bypass_steps"], o_byp["n_steps"])
        self.assertEqual(o_byp["flux_evals"], o_hr1["flux_evals"])
        self.assertEqual(4 * o_byp["flux_evals"], o_hr2["flux_evals"])
        self.assertLess(float(np.max(np.abs(o_byp["h"] - o_hr1["h"]))), 1e-14)
        self.assertLess(float(np.sum(np.abs(o_byp["h"] - o_hr2["h"])) / np.sum(o_hr2["h"])), 1e-3)
        self.assertEqual(o_byp["ec_strict_steps"] + o_byp["ec_tol_steps"] + o_byp["ec_uncertified_steps"], o_byp["n_steps"])

        # n=0 (含干床) 与 sharp_hi=True (H05) 下旁路必须保持关闭
        h_wd = np.where(x < 5.0, 0.5, 0.0)
        o_n0 = solve_1d_ap_suliciu(h_wd, q0, np.zeros(N), dx, 0.2, 0.0, "reflective", order=2, stiff_bypass=True)
        self.assertEqual(o_n0["stiff_bypass_steps"], 0)
        o_h05 = solve_1d_ap_suliciu(h0, q0, b, dx, 0.5, 2.5, "transmissive", order=2, sharp_hi=True, stiff_bypass=True)
        self.assertEqual(o_h05["stiff_bypass_steps"], 0)

        # 2D 均匀刚性流态 (16^2, dx=dy=0.625, n=2.5 => min X > 100 > 31.6)
        nx = ny = 16
        d2 = 10.0 / nx
        c2 = (np.arange(nx) + 0.5) * d2
        X2, Y2 = np.meshgrid(c2, c2, indexing="ij")
        h2 = 0.08 + 0.32 * np.exp(-0.8 * ((X2 - 5.0) ** 2 + (Y2 - 5.0) ** 2))
        z2 = np.zeros_like(h2)
        o2_hr1 = solve_2d_ap_suliciu(h2, z2, z2, z2, d2, d2, 0.5, 2.5, "reflective", order=1)
        o2_hr2 = solve_2d_ap_suliciu(h2, z2, z2, z2, d2, d2, 0.5, 2.5, "reflective", order=2, stiff_bypass=False)
        o2_byp = solve_2d_ap_suliciu(h2, z2, z2, z2, d2, d2, 0.5, 2.5, "reflective", order=2, stiff_bypass=True)
        self.assertEqual(o2_hr2["stiff_bypass_steps"], 0)
        self.assertEqual(o2_byp["stiff_bypass_steps"], o2_byp["n_steps"])
        self.assertEqual(o2_byp["flux_evals"], o2_hr1["flux_evals"])
        self.assertEqual(4 * o2_byp["flux_evals"], o2_hr2["flux_evals"])
        self.assertLess(float(np.max(np.abs(o2_byp["h"] - o2_hr1["h"]))), 1e-14)
        self.assertLess(float(np.sum(np.abs(o2_byp["h"] - o2_hr2["h"])) / np.sum(o2_hr2["h"])), 1e-3)


if __name__ == "__main__":
    unittest.main()
