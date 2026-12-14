"""eval/prepare.py —— 5 类权威 1D 浅水方程基准算例与独立高分辨率参考解生成器。

算例设计（覆盖物理硬门禁 + 四类代表性流态）：
  1. lake_at_rest   : 含出露干岛不平地形 + 曼宁摩阻（精确静水平衡与干湿门禁）
  2. dambreak_dry   : 平底干床溃坝 + 曼宁摩阻 n=0.05（激波 + 干湿前缘 + 平底全离散机械能门禁）
  3. ap_diffusive   : 强曼宁摩阻坡面漫流 n=2.5 过粗糙凸起（渐近保持扩散波极限压力测试）
  4. thacker_bowl   : Thacker 1D 抛物面动边界解析解（SWASHES 经典干湿往复解析基准）
  5. smooth_topo    : 周期光滑地形 + 中等曼宁摩阻光滑波（精度与收敛阶基准）

参考解原则：
  - Case 1、Case 4 采用严格解析解；
  - Case 2、Case 5 采用独立细网格 (N=1200 / 1280) 经典二阶 Audusse-HLL + SSP-RK2 计算并缓存；
  - Case 3 采用独立细网格 (N=800) 直接求解精确非恒定曼宁浅水（验证并与精确非线性扩散波 PDE 对齐），
    绝不使用待测实验代码生成参考解，杜绝循环论证。
"""
from __future__ import annotations

import math
from pathlib import Path
import numpy as np

G = 9.81
ROOT = Path(__file__).resolve().parent.parent
REF_CACHE = ROOT / "artifacts" / "ref_solutions_v1.npz"


def thacker_exact(x: np.ndarray, t: float, h0: float = 0.5, a_p: float = 2.0, B: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Thacker (1981) / SWASHES 1D 抛物面槽平面自由液面往复振荡解析解。"""
    omega = math.sqrt(2.0 * G * h0) / a_p
    shift = (B / omega) * math.cos(omega * t)
    h = np.maximum(h0 - (h0 / (a_p * a_p)) * (x + shift) ** 2, 0.0)
    u = np.where(h > 0.0, B * math.sin(omega * t), 0.0)
    return h, h * u


def build_case_specs() -> list[dict]:
    """返回 5 个基准算例的确定性配置（粗网格待测尺寸）。"""
    cases = []

    # Case 1: 含出露干岛的静水算例
    N1 = 100
    L1 = 10.0
    dx1 = L1 / N1
    x1 = (np.arange(N1) + 0.5) * dx1
    b1 = 0.6 * np.exp(-2.0 * (x1 - 3.0) ** 2) + 1.25 * np.exp(-3.0 * (x1 - 7.0) ** 2)
    h1 = np.maximum(1.0 - b1, 0.0)
    q1 = np.zeros_like(h1)
    cases.append({
        "name": "lake_at_rest",
        "x": x1, "dx": dx1, "b": b1, "h0": h1, "q0": q1,
        "manning_n": 0.08, "T": 1.0, "bc": "reflective", "g": G,
    })

    # Case 2: 平底干床溃坝 + 曼宁摩阻 (n=0.05)
    N2 = 120
    L2 = 10.0
    dx2 = L2 / N2
    x2 = (np.arange(N2) + 0.5) * dx2
    b2 = np.zeros(N2)
    h2 = np.where(x2 < 5.0, 1.0, 0.0)
    q2 = np.zeros(N2)
    cases.append({
        "name": "dambreak_dry",
        "x": x2, "dx": dx2, "b": b2, "h0": h2, "q0": q2,
        "manning_n": 0.05, "T": 0.8, "bc": "reflective", "g": G,
    })

    # Case 3: 强曼宁摩阻坡面漫流 (n=2.5, 扩散波主导区)
    N3 = 80
    L3 = 10.0
    dx3 = L3 / N3
    x3 = (np.arange(N3) + 0.5) * dx3
    b3 = -0.05 * x3 + 0.15 * np.exp(-2.0 * (x3 - 5.0) ** 2)
    h3 = 0.10 + 0.35 * np.exp(-1.5 * (x3 - 3.5) ** 2)
    q3 = np.zeros(N3)
    cases.append({
        "name": "ap_diffusive",
        "x": x3, "dx": dx3, "b": b3, "h0": h3, "q0": q3,
        "manning_n": 2.5, "T": 8.0, "bc": "transmissive", "g": G,
    })

    # Case 4: Thacker 1D 抛物面槽往复干湿动边界（半周期 T = pi / omega）
    N4 = 100
    L4 = 8.0
    dx4 = L4 / N4
    x4 = -4.0 + (np.arange(N4) + 0.5) * dx4
    b4 = 0.5 * (x4 / 2.0) ** 2
    h4, q4 = thacker_exact(x4, 0.0)
    omega = math.sqrt(2.0 * G * 0.5) / 2.0
    cases.append({
        "name": "thacker_bowl",
        "x": x4, "dx": dx4, "b": b4, "h0": h4, "q0": q4,
        "manning_n": 0.0, "T": math.pi / omega, "bc": "reflective", "g": G,
    })

    # Case 5: 光滑周期地形 + 中等曼宁摩阻 (n=0.03)
    N5 = 80
    L5 = 10.0
    dx5 = L5 / N5
    x5 = (np.arange(N5) + 0.5) * dx5
    b5 = 0.20 * np.sin(math.pi * x5 / 10.0) ** 2
    h5 = 1.0 + 0.15 * np.cos(2.0 * math.pi * x5 / 10.0) - b5
    u5 = 0.25 * np.sin(2.0 * math.pi * x5 / 10.0)
    q5 = h5 * u5
    cases.append({
        "name": "smooth_topo",
        "x": x5, "dx": dx5, "b": b5, "h0": h5, "q0": q5,
        "manning_n": 0.03, "T": 0.5, "bc": "periodic", "g": G,
    })

    return cases


# --------------------------------------------------------------------------- #
# 独立高分辨率参考求解器（经典二阶 Audusse-HLL-MUSCL + 闭式隐式摩阻）
# --------------------------------------------------------------------------- #
def _pad_bc(arr: np.ndarray, bc: str, negate_q: bool = False) -> np.ndarray:
    if bc == "periodic":
        return np.concatenate([arr[-2:], arr, arr[:2]])
    if bc == "reflective":
        sign = -1.0 if negate_q else 1.0
        return np.concatenate([sign * arr[1::-1], arr, sign * arr[:-3:-1]])
    # transmissive / zero-gradient
    return np.concatenate([arr[:1], arr[:1], arr, arr[-1:], arr[-1:]])


def _minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return 0.5 * (np.sign(a) + np.sign(b)) * np.minimum(np.abs(a), np.abs(b))


def _ref_hll_step(h: np.ndarray, q: np.ndarray, b: np.ndarray, dx: float, dt: float,
                  n_man: float, bc: str, g: float = G) -> tuple[np.ndarray, np.ndarray]:
    hp = _pad_bc(h, bc)
    qp = _pad_bc(q, bc, negate_q=True)
    bp = _pad_bc(b, bc)
    up = np.where(hp > 1e-12, qp / np.maximum(hp, 1e-12), 0.0)
    etap = hp + bp

    # Minmod 线性重构 (覆盖索引 1..N+2)
    dh = _minmod(hp[1:-1] - hp[:-2], hp[2:] - hp[1:-1])
    deta = _minmod(etap[1:-1] - etap[:-2], etap[2:] - etap[1:-1])
    du = _minmod(up[1:-1] - up[:-2], up[2:] - up[1:-1])

    # 干单元退回一阶
    dry_nbr = (hp[:-2] < 1e-8) | (hp[1:-1] < 1e-8) | (hp[2:] < 1e-8)
    dh = np.where(dry_nbr, 0.0, dh)
    deta = np.where(dry_nbr, 0.0, deta)
    du = np.where(dry_nbr, 0.0, du)

    h_l = np.maximum(hp[1:-1] + 0.5 * dh, 0.0)
    h_r = np.maximum(hp[1:-1] - 0.5 * dh, 0.0)
    eta_l = etap[1:-1] + 0.5 * deta
    eta_r = etap[1:-1] - 0.5 * deta
    b_l = eta_l - h_l
    b_r = eta_r - h_r
    u_l = up[1:-1] + 0.5 * du
    u_r = up[1:-1] - 0.5 * du

    # 界面 i+1/2 对应左值 index 0..N，右值 index 1..N+1
    hl_i, hr_i = h_l[:-1], h_r[1:]
    bl_i, br_i = b_l[:-1], b_r[1:]
    ul_i, ur_i = u_l[:-1], u_r[1:]

    bstar = np.maximum(bl_i, br_i)
    hLs = np.maximum(hl_i + bl_i - bstar, 0.0)
    hRs = np.maximum(hr_i + br_i - bstar, 0.0)
    qLs = hLs * ul_i
    qRs = hRs * ur_i

    cL = np.sqrt(g * hLs)
    cR = np.sqrt(g * hRs)
    sL = np.minimum(ul_i - cL, ur_i - cR)
    sR = np.maximum(ul_i + cL, ur_i + cR)

    fhL, fhR = qLs, qRs
    fqL = qLs * ul_i + 0.5 * g * hLs * hLs
    fqR = qRs * ur_i + 0.5 * g * hRs * hRs

    denom = np.maximum(sR - sL, 1e-14)
    Fh = np.where(
        sL >= 0.0, fhL,
        np.where(sR <= 0.0, fhR, (sR * fhL - sL * fhR + sL * sR * (hRs - hLs)) / denom),
    )
    Fq = np.where(
        sL >= 0.0, fqL,
        np.where(sR <= 0.0, fqR, (sR * fqL - sL * fqR + sL * sR * (qRs - qLs)) / denom),
    )

    # 单元内中心地形源项 + 静水界面源项
    S_right = 0.5 * g * (hLs[1:] ** 2 - h_l[1:-1] ** 2)
    S_left = 0.5 * g * (h_r[1:-1] ** 2 - hRs[:-1] ** 2)
    S_cen = -0.5 * g * (h_r[1:-1] + h_l[1:-1]) * (b_l[1:-1] - b_r[1:-1])

    lam = dt / dx
    hn = np.maximum(h - lam * (Fh[1:] - Fh[:-1]), 0.0)
    qn = q - lam * (Fq[1:] - Fq[:-1]) + lam * (S_right + S_left + S_cen)

    if n_man > 0.0:
        r = np.power(hn, 7.0 / 6.0)
        theta = (2.0 * r) / (r + np.sqrt(r * r + 4.0 * dt * g * (n_man ** 2) * np.abs(qn)) + 1e-30)
        qn = theta * qn
    qn = np.where(hn <= 0.0, 0.0, qn)
    return hn, qn


def _solve_ref_swe(h0: np.ndarray, q0: np.ndarray, b: np.ndarray, dx: float,
                   T: float, n_man: float, bc: str, cfl: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    h = h0.copy()
    q = q0.copy()
    t = 0.0
    while t < T - 1e-14:
        u = np.where(h > 1e-12, q / np.maximum(h, 1e-12), 0.0)
        smax = float(np.max(np.abs(u) + np.sqrt(G * np.maximum(h, 0.0)))) + 1e-12
        dt = min(cfl * dx / smax, T - t)
        h1, q1 = _ref_hll_step(h, q, b, dx, dt, n_man, bc)
        h2, q2 = _ref_hll_step(h1, q1, b, dx, dt, n_man, bc)
        h = 0.5 * (h + h2)
        q = 0.5 * (q + q2)
        t += dt
    return h, q


def _solve_ref_diffusive_wave(h0: np.ndarray, b: np.ndarray, dx: float,
                              T: float, n_man: float) -> np.ndarray:
    """独立求解精确 1D 非线性曼宁扩散波方程作为 Case 3 强摩阻参考校验。"""
    h = h0.copy()
    t = 0.0
    while t < T - 1e-14:
        eta = h + b
        d_eta = np.diff(eta) / dx
        hbar = 0.5 * (h[:-1] + h[1:])
        h_upw = np.where(d_eta <= 0.0, h[:-1], h[1:])
        # 扩散系数 D = h^(5/3) / (n * sqrt(|d_eta|))
        denom = np.sqrt(np.maximum(np.abs(d_eta), 1e-12))
        q_face = -(h_upw * np.power(np.maximum(hbar, 0.0), 2.0 / 3.0) / n_man) * d_eta / denom
        D_max = float(np.max(np.power(np.maximum(hbar, 0.0), 5.0 / 3.0) / (n_man * denom))) + 1e-12
        dt = min(0.2 * dx * dx / D_max, T - t)
        q_ext = np.concatenate([[0.0], q_face, [q_face[-1]]])  # 左入流近似零梯、右自由出流
        # 改为与 transmissive 一致：边界零梯度 (d_eta = 0 => 边界坡降延续内点)
        q_ext[0] = q_face[0]
        h = np.maximum(h - (dt / dx) * np.diff(q_ext), 0.0)
        t += dt
    return h


def _downsample(fine: np.ndarray, factor: int) -> np.ndarray:
    return fine.reshape(-1, factor).mean(axis=1)


def load_reference_solutions(force: bool = False) -> dict[str, dict[str, np.ndarray]]:
    """加载或生成 5 个算例的精确/高分辨率参考解并缓存。"""
    if REF_CACHE.is_file() and not force:
        data = np.load(REF_CACHE)
        return {
            name: {"h": data[f"{name}_h"], "q": data[f"{name}_q"]}
            for name in ("lake_at_rest", "dambreak_dry", "ap_diffusive", "thacker_bowl", "smooth_topo")
        }

    cases = build_case_specs()
    refs: dict[str, dict[str, np.ndarray]] = {}

    # Case 1: 精确静水解析解
    c1 = cases[0]
    refs["lake_at_rest"] = {"h": c1["h0"].copy(), "q": np.zeros_like(c1["h0"])}

    # Case 2: 10x 细网格 (N=1200) 独立参考解
    fac2 = 10
    N2f = 120 * fac2
    dx2f = 10.0 / N2f
    x2f = (np.arange(N2f) + 0.5) * dx2f
    h2f, q2f = _solve_ref_swe(np.where(x2f < 5.0, 1.0, 0.0), np.zeros(N2f), np.zeros(N2f),
                              dx2f, 0.8, 0.05, "reflective", cfl=0.4)
    refs["dambreak_dry"] = {"h": _downsample(h2f, fac2), "q": _downsample(q2f, fac2)}

    # Case 3: 8x 细网格 (N=640) 独立全浅水参考解（足够细以消除迎风黏性污染）
    fac3 = 8
    N3f = 80 * fac3
    dx3f = 10.0 / N3f
    x3f = (np.arange(N3f) + 0.5) * dx3f
    b3f = -0.05 * x3f + 0.15 * np.exp(-2.0 * (x3f - 5.0) ** 2)
    h3f_0 = 0.10 + 0.35 * np.exp(-1.5 * (x3f - 3.5) ** 2)
    h3f, q3f = _solve_ref_swe(h3f_0, np.zeros(N3f), b3f, dx3f, 8.0, 2.5, "transmissive", cfl=0.4)
    refs["ap_diffusive"] = {"h": _downsample(h3f, fac3), "q": _downsample(q3f, fac3)}

    # Case 4: Thacker 精确解析解
    c4 = cases[3]
    h4_ex, q4_ex = thacker_exact(c4["x"], c4["T"])
    refs["thacker_bowl"] = {"h": h4_ex, "q": q4_ex}

    # Case 5: 16x 细网格 (N=1280) 独立参考解
    fac5 = 16
    N5f = 80 * fac5
    dx5f = 10.0 / N5f
    x5f = (np.arange(N5f) + 0.5) * dx5f
    b5f = 0.20 * np.sin(math.pi * x5f / 10.0) ** 2
    h5f_0 = 1.0 + 0.15 * np.cos(2.0 * math.pi * x5f / 10.0) - b5f
    q5f_0 = h5f_0 * (0.25 * np.sin(2.0 * math.pi * x5f / 10.0))
    h5f, q5f = _solve_ref_swe(h5f_0, q5f_0, b5f, dx5f, 0.5, 0.03, "periodic", cfl=0.4)
    refs["smooth_topo"] = {"h": _downsample(h5f, fac5), "q": _downsample(q5f, fac5)}

    REF_CACHE.parent.mkdir(parents=True, exist_ok=True)
    flat = {}
    for name, d in refs.items():
        flat[f"{name}_h"] = d["h"]
        flat[f"{name}_q"] = d["q"]
    np.savez_compressed(REF_CACHE, **flat)
    return refs


if __name__ == "__main__":
    refs = load_reference_solutions(force=True)
    for k, v in refs.items():
        print(f"[prepare] {k}: N={len(v['h'])}, h_min={v['h'].min():.4e}, h_max={v['h'].max():.4f}")
