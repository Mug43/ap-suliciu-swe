"""tools/plot_paper_figures.py —— 按顶刊视觉规范生成 v4 全部 7 张高清 PDF + PNG 论文图表（含局部收敛阶趋势、Barenblatt 精确解析 AP 解、米级薄层坡面流、严格 CFL<=0.40 审计、通量次数 Work-Precision 与 2D V 型粗糙汇水区）。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Polygon
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# 色盲友好出版主色板（Okabe-Ito 体系）
C_BLUE = "#0072B2"     # AP-Suliciu-HR2 (主方法：深海蓝)
C_ORANGE = "#D55E00"   # Audusse-Rusanov (经典一阶基线：暖橙)
C_GREEN = "#009E73"    # AP-Suliciu-HR1 (一阶底盘：松石绿)
C_PURPLE = "#CC79A7"   # MUSCL-HLL (公平二阶基线：紫红)
C_GOLD = "#E69F00"     # AP-HLL / Uncoupled (金琥珀)
C_SKY = "#56B4E9"      # 辅助浅蓝 / H05
C_DARK = "#111111"     # 参考真值 / 解析解 (纯黑)
C_BED = "#DFD3C3"      # 河床地形填充
C_BED_EDGE = "#7B6853" # 河床边界线


def _apply_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.8,
        "axes.titlesize": 10.6,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.0,
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.85,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.24,
        "grid.linestyle": "--",
        "grid.linewidth": 0.6,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#CCCCCC",
        "legend.fontsize": 8.2,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
    })


def _save(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.pdf", dpi=300, bbox_inches="tight", pad_inches=0.11)
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=220, bbox_inches="tight", pad_inches=0.11)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Fig 1: Method Principle Schematic (Placed in Section 2)
# --------------------------------------------------------------------------- #
def plot_fig1_method_schematic() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6.8))
    fig.subplots_adjust(hspace=0.38, wspace=0.25)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) 1D Hydrostatic Reconstruction + Four-State Suliciu Riemann Fan
    ax_a.grid(False)
    ax_a.fill_between([-1.0, 0.0], 0.0, 0.15, color=C_BED, edgecolor=C_BED_EDGE, lw=1.2)
    ax_a.fill_between([0.0, 1.0], 0.0, 0.32, color=C_BED, edgecolor=C_BED_EDGE, lw=1.2)
    ax_a.plot([-1.0, 0.0, 0.0, 1.0], [0.15, 0.15, 0.32, 0.32], color=C_BED_EDGE, lw=1.6)
    ax_a.hlines(0.32, -0.95, 0.95, colors=C_BED_EDGE, linestyles=":", lw=1.1)
    ax_a.text(-0.88, 0.06, r"$b_L$", fontsize=9.5, color="#4A3B2C", fontweight="bold")
    ax_a.text(0.75, 0.14, r"$b_R = b^*$", fontsize=9.5, color="#4A3B2C", fontweight="bold")

    t0, t1 = 0.32, 1.00
    ax_a.plot([0.0, -0.82], [t0, t1], "-", color=C_BLUE, lw=2.0)
    ax_a.plot([0.0, 0.24], [t0, t1], "--", color=C_ORANGE, lw=2.2)
    ax_a.plot([0.0, 0.86], [t0, t1], "-", color=C_BLUE, lw=2.0)
    ax_a.axvline(0.0, ymin=0.32, ymax=0.98, color="#777777", ls=":", lw=1.0)

    ax_a.add_patch(Polygon([[0.0, t0], [-0.82, t1], [0.24, t1]], closed=True, facecolor=C_SKY, alpha=0.14))
    ax_a.add_patch(Polygon([[0.0, t0], [0.24, t1], [0.86, t1]], closed=True, facecolor=C_GREEN, alpha=0.14))

    ax_a.text(-0.88, 0.62, r"$(h_L^*, u_L, \pi_L)$", fontsize=8.8, ha="left")
    ax_a.text(0.88, 0.62, r"$(h_R^*, u_R, \pi_R)$", fontsize=8.8, ha="right")
    ax_a.text(-0.24, 0.85, r"$(h_L^{**}, u^*_{\mathrm{AP}}, \pi_L^*)$", fontsize=8.3, ha="center", color=C_BLUE, fontweight="bold")
    ax_a.text(0.45, 0.87, r"$(h_R^{**}, u^*_{\mathrm{AP}}, \pi_R^*)$", fontsize=8.2, ha="center", color=C_GREEN, fontweight="bold")
    ax_a.text(-0.84, 1.02, r"$\lambda_L = u_L - a$", fontsize=8.8, ha="center", color=C_BLUE)
    ax_a.text(0.24, 1.02, r"$\lambda_M = u^*_{\mathrm{AP}}$", fontsize=8.8, ha="center", color=C_ORANGE, fontweight="bold")
    ax_a.text(0.84, 1.02, r"$\lambda_R = u_R + a$", fontsize=8.8, ha="center", color=C_BLUE)
    ax_a.annotate("Contact jump:\n" + r"$\pi_R^* - \pi_L^* = F_{\mathrm{fric}}$",
                  xy=(0.13, 0.68), xytext=(0.24, 0.42), ha="left",
                  fontsize=8.2, color=C_ORANGE, fontweight="bold",
                  arrowprops=dict(arrowstyle="->", color=C_ORANGE, lw=1.2))
    ax_a.set_xlim(-1.0, 1.0)
    ax_a.set_ylim(0.0, 1.12)
    ax_a.set_xticks([-0.5, 0.0, 0.5])
    ax_a.set_xticklabels([r"Cell $L$", r"$x_{i+1/2}$", r"Cell $R$"])
    ax_a.set_yticks([])
    ax_a.set_ylabel(r"Time $t$ / Bed elevation $b$")
    ax_a.set_title("(a) Hydrostatic Step & Four-State Suliciu Fan")

    # (b) Division-free damping factor theta*(hbar) -> 0 smoothly
    hbar = np.logspace(-4, 0.2, 300)
    dx_s, g_s, u_s = 0.1, 9.81, 0.5
    a_s = 4.0 * u_s + 3.0 * np.sqrt(g_s * hbar)
    s_s = np.power(hbar, 2.0 / 3.0)
    for n_val, col, ls in [(0.05, C_GREEN, "-."), (0.50, C_BLUE, "-"), (2.50, C_ORANGE, "--")]:
        rad = np.sqrt(s_s * s_s + (2.0 * dx_s * g_s * n_val * n_val / a_s) * u_s)
        theta = (2.0 * s_s) / (s_s + rad)
        ax_b.semilogx(hbar, theta, ls, color=col, lw=2.0, label=rf"$\theta^*(\bar{{h}})$, $n={n_val}$")
    ax_b.set_xlim(1e-4, 1.5)
    ax_b.set_ylim(-0.04, 1.08)
    ax_b.set_xlabel(r"Mean reconstructed interface depth $\bar{h}$ (m)")
    ax_b.set_ylabel(r"Division-free damping factor $\theta^* \in [0, 1]$")
    ax_b.set_title(r"(b) Smooth Dry-Bed Regularization ($\bar{h} \to 0^+$)")
    ax_b.annotate(r"Smooth $\theta^* \to 0$" + "\n(zero cutoff, no $1/h$)",
                  xy=(2.5e-4, 0.03), xytext=(2.8e-3, 0.44),
                  fontsize=8.3, color=C_BLUE,
                  arrowprops=dict(arrowstyle="->", color=C_BLUE, lw=1.1))
    ax_b.legend(loc="upper left")

    # (c) Face-First Dual Product Friction Partition (uniform cell sum = 1)
    X = np.logspace(-3, 3, 300)
    gam_ap = 1.0 / (1.0 + X * X)
    gam_face = gam_ap * gam_ap
    sig_hi = 1.0 - gam_face
    nonstiff = X / (1.0 + X * X)
    ax_c.semilogx(X, gam_face, "-", color=C_BLUE, lw=2.1, label=r"$\gamma^{\mathrm{cell}} = (\gamma^{\mathrm{AP}})^2$")
    ax_c.semilogx(X, sig_hi, "--", color=C_ORANGE, lw=2.1, label=r"$\sigma^{\mathrm{hi}} = 1 - \gamma^{\mathrm{face}}$")
    ax_c.semilogx(X, nonstiff, ":", color=C_GREEN, lw=1.9, label=r"$X/(1{+}X^2) \leq \frac{1}{2}$")
    ax_c.axvspan(1e-3, 1e-1, color=C_SKY, alpha=0.10)
    ax_c.axvspan(1e1, 1e3, color=C_ORANGE, alpha=0.09)
    ax_c.text(1.2e-2, 0.72, "Smooth 2nd-order\n" + r"$\sigma^{\mathrm{hi}} = \mathcal{O}(\Delta x^2)$", fontsize=8.1, ha="center", color=C_BLUE)
    ax_c.text(1e2, 0.68, "Stiff AP limit\n" + r"$\gamma^{\mathrm{cell}} = \mathcal{O}(\varepsilon^8)$", fontsize=8.1, ha="center", color=C_ORANGE)
    ax_c.set_xlim(1e-3, 1e3)
    ax_c.set_ylim(-0.04, 1.08)
    ax_c.set_xlabel(r"Dimensionless friction stiffness $X = \Delta x\, g n^2 / h^{4/3}$")
    ax_c.set_ylabel("Dual partition weight / Stiffness bound")
    ax_c.set_title("(c) Face-First Dual Friction Partition")
    ax_c.legend(loc="center left", bbox_to_anchor=(0.015, 0.25), fontsize=7.6, handlelength=1.8, borderpad=0.35)

    # (d) 2D Center-Wet Transverse Gradient Gating Stencil
    ax_d.grid(False)
    ax_d.set_aspect("equal")
    for ox, is_levee, title_txt in [(0.0, False, "Wet interior\n(isotropic active)"), (3.8, True, "1-cell dry levee\n(cross-leak blocked)")]:
        for ii in range(3):
            for jj in range(3):
                is_dry = is_levee and (jj == 1)
                fc = C_BED if is_dry else "#CFE8F7"
                ec = C_BED_EDGE if is_dry else C_BLUE
                rect = FancyBboxPatch((ox + ii, jj), 0.92, 0.92, boxstyle="round,pad=0.02",
                                      facecolor=fc, edgecolor=ec, lw=1.2)
                ax_d.add_patch(rect)
                lbl = r"$h=0$" if is_dry else (r"$\eta_1$" if (is_levee and jj == 0) else (r"$\eta_2$" if (is_levee and jj == 2) else r"$h>0$"))
                if not is_levee and ii == 1 and jj == 1:
                    lbl = r"$(i,j)$"
                ax_d.text(ox + ii + 0.46, jj + 0.46, lbl, ha="center", va="center", fontsize=7.8,
                          color="#4A3B2C" if is_dry else "#0B3B5C", fontweight="bold" if (ii == 1 and jj == 1) else "normal")
        if not is_levee:
            ax_d.annotate("", xy=(ox + 1.46, 2.35), xytext=(ox + 1.46, 0.55),
                          arrowprops=dict(arrowstyle="<->", color=C_BLUE, lw=2.0))
            ax_d.text(ox + 1.46, -0.38, r"$\Delta_y \eta_{i,j} = \frac{1}{2}(\eta_{i,j+1}-\eta_{i,j-1})$",
                      ha="center", va="top", fontsize=8.2, color=C_BLUE, fontweight="bold")
        else:
            ax_d.plot([ox + 1.15, ox + 1.77], [1.15, 1.77], "-", color=C_ORANGE, lw=2.2)
            ax_d.plot([ox + 1.15, ox + 1.77], [1.77, 1.15], "-", color=C_ORANGE, lw=2.2)
            ax_d.text(ox + 1.46, -0.38, r"$h_{i,j}=0 \Rightarrow \Delta_y\eta_{i,j} \equiv 0$",
                      ha="center", va="top", fontsize=8.2, color=C_ORANGE, fontweight="bold")
        ax_d.text(ox + 1.46, 3.12, title_txt, ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#222222")

    ax_d.set_xlim(-0.3, 7.0)
    ax_d.set_ylim(-0.95, 3.75)
    ax_d.set_xticks([])
    ax_d.set_yticks([])
    for sp in ax_d.spines.values():
        sp.set_visible(False)
    ax_d.set_title("(d) 2D Center-Wet Transverse Gating Stencil")

    _save(fig, "fig1_method_schematic")


# --------------------------------------------------------------------------- #
# Fig 2: Convergence (N=40..1280 + Local Order Inset) + AP Sweep + Exact Barenblatt
# --------------------------------------------------------------------------- #
def plot_fig2_convergence_and_ap(data: np.lib.npyio.NpzFile, metrics: dict) -> None:
    conv = metrics["convergence"]
    conv_hn = metrics["convergence_high_n"]
    ap = metrics["ap_sweep"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.2, 4.05))
    fig.subplots_adjust(wspace=0.28)

    # (a) Local empirical order vs N (N=80..1280): proves partition vs unpartitioned collapse & pre-asymptotic O(n^4 dx^3) transition
    Ns_rate = np.array(conv["N"][1:])
    c02 = conv_hn["cases"]["0.20"]
    c05 = conv_hn["cases"]["0.50"]
    ax1.semilogx(Ns_rate, conv["rates_hr1"], "^-.", color=C_GREEN, lw=1.5, ms=4.8, label=r"HR1 ($n{=}0.03, h$)")
    ax1.semilogx(Ns_rate, c02["rates_nopart_h"], "x--", color=C_ORANGE, lw=1.6, ms=5.5, label=r"No-part. ($n{=}0.20, h$)")
    ax1.semilogx(Ns_rate, c05["rates_nopart_h"], "+:", color=C_GOLD, lw=1.6, ms=6.0, label=r"No-part. ($n{=}0.50, h$)")
    ax1.semilogx(Ns_rate, conv["rates_hr2_q"], "o-", color=C_BLUE, lw=2.0, ms=5.2, label=r"HR2 ($n{=}0.03, q$)")
    ax1.semilogx(Ns_rate, c02["rates_hr2_q"], "s-", color=C_PURPLE, lw=1.8, ms=4.8, label=r"HR2 ($n{=}0.20, q$)")
    ax1.semilogx(Ns_rate, c05["rates_hr2_h"], "D-", color=C_SKY, lw=1.8, ms=4.8, label=r"HR2 ($n{=}0.50, h$, pre-asymp.)")
    ax1.axhline(2.0, ls=":", color="#333333", lw=1.1)
    ax1.axhline(1.0, ls=":", color="#888888", lw=1.0)
    ax1.set_xticks([80, 160, 320, 640, 1280])
    ax1.set_xticklabels(["80", "160", "320", "640", "1280"])
    ax1.xaxis.set_minor_formatter(mticker.NullFormatter())
    ax1.set_ylim(0.32, 3.35)
    ax1.set_xlabel(r"Grid cells $N$ (domain $[0, 10]\,$m)")
    ax1.set_ylabel("Local empirical order $p(N)$")
    ax1.set_title("(a) Local Convergence Order ($N{=}80$–$1280$)")
    ax1.legend(loc="lower left", fontsize=6.9, ncol=2)

    # (b) AP epsilon-sweep (non-degenerate O(eps) + degenerate flat-surface O(sqrt(eps))) with coarse PDE inset
    eps = np.array(ap["eps"])
    ax2.loglog(eps, ap["flux_err_rus"], "s--", color=C_ORANGE, lw=1.7, ms=4.8, label="Rusanov")
    ax2.loglog(eps, ap["flux_err_ap"], "o-", color=C_BLUE, lw=2.0, ms=5.0, label=r"AP-Suliciu ($\Delta\eta^*\neq 0$)")
    if "flux_err_ap_degen" in ap:
        ax2.loglog(eps, ap["flux_err_ap_degen"], "d-.", color=C_GREEN, lw=1.7, ms=4.6, label=r"Degenerate ($\Delta\eta^*=0$)")
        e_sq = np.array([2e-6, 3e-4])
        ax2.loglog(e_sq, 1.5 * np.sqrt(e_sq), ":", color=C_GREEN, lw=1.1)
        ax2.text(1.5e-5, 5.2e-2, r"$\mathcal{O}(\sqrt{\varepsilon})$", fontsize=8.4, color=C_GREEN)
    e_ref = np.array([3e-6, 3e-4])
    ax2.loglog(e_ref, 3.0 * e_ref, ":", color="#444444", lw=1.1)
    ax2.text(9.0e-5, 5.5e-4, r"$\mathcal{O}(\varepsilon)$", fontsize=8.6, color="#444444")
    ax2.set_ylim(1e-5, 5e5)
    ax2.set_xlabel(r"Stiffness parameter $\varepsilon$ ($n = \tilde{n}/\varepsilon$)")
    ax2.set_ylabel("Diffusive-wave flux error")
    ax2.set_title(r"(b) AP Limit ($\Delta x = 0.1\,$m fixed)")
    ax2.legend(loc="lower left", fontsize=7.2)
    ax2.invert_xaxis()

    axins = ax2.inset_axes([0.16, 0.62, 0.37, 0.33])
    nv = np.array(ap["n_vals"])
    axins.semilogy(nv, ap["pde_err_rus"], "s--", color=C_ORANGE, lw=1.3, ms=3.3, label="Rus.")
    axins.semilogy(nv, ap["pde_err_mhll"], "d:", color=C_PURPLE, lw=1.3, ms=3.3, label="MUSCL")
    axins.semilogy(nv, ap["pde_err_aphll"], "^-.", color=C_GOLD, lw=1.3, ms=3.3, label="AP-HLL")
    axins.semilogy(nv, ap["pde_err_hr2"], "o-", color=C_BLUE, lw=1.5, ms=3.6, label="HR2")
    axins.set_ylim(2.2e-4, 0.40)
    axins.set_xlim(-0.1, 5.4)
    axins.set_xlabel(r"$n$", fontsize=7.4, labelpad=0.5)
    axins.set_ylabel(r"$L^1$", fontsize=7.4, labelpad=0.5)
    axins.tick_params(labelsize=6.8)
    axins.set_title("Coarse PDE ($N{=}80$)", fontsize=7.6, pad=2)
    axins.set_facecolor("white")
    axins.grid(True, alpha=0.22, ls="--", lw=0.5)
    axins.legend(loc="lower right", fontsize=5.8, ncol=2, frameon=True, framealpha=0.92, edgecolor="none",
                 columnspacing=0.6, handlelength=1.4, borderpad=0.2)

    # (c) Exact Analytical Barenblatt Self-Similar Moving-Front Diffusive-Wave Solution (Zero Same-Origin Bias!)
    xb = data["bb_x"]
    ax3.plot(xb, data["bb_h0"], ":", color="#888888", lw=1.3, label=r"Initial $h(x, \tau_0)$")
    ax3.plot(xb, data["bb_h_exact"], "-", color=C_DARK, lw=2.3, label="Exact Barenblatt")
    ax3.plot(xb, data["bb_h_rus"], "--", color=C_ORANGE, lw=1.5, label="Rusanov (1st)")
    ax3.plot(xb, data["bb_h_mhll"], ":", color=C_PURPLE, lw=1.8, label="MUSCL-HLL (2nd)")
    ax3.plot(xb, data["bb_h_aphll"], "-.", color=C_GOLD, lw=1.5, label="AP-HLL (1st)")
    ax3.plot(xb, data["bb_h_hr2"], "-", color=C_BLUE, lw=1.9, marker="o", ms=3.3, mfc="white", markevery=6,
             label="AP-Suliciu-HR2")
    ax3.set_xlim(1.0, 9.6)
    ax3.set_ylim(-0.05, 1.35)
    ax3.set_xlabel(r"$x$ (m)")
    ax3.set_ylabel(r"Water depth $h$ (m)")
    ax3.set_title("(c) Exact Barenblatt Moving Front ($n{=}5.0$)")
    ax3.legend(loc="upper right", fontsize=7.0, framealpha=0.94)

    _save(fig, "fig2_convergence_and_ap")


# --------------------------------------------------------------------------- #
# Fig 3: 1D Physical Benchmarks
# --------------------------------------------------------------------------- #
def plot_fig3_1d_benchmarks(data: np.lib.npyio.NpzFile, metrics: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.4, 6.6))
    fig.subplots_adjust(hspace=0.33, wspace=0.22)
    ax_a, ax_b, ax_c, ax_d = axes.ravel()

    # (a) Lake-at-rest with emergent island
    x1, b1, h1_2 = data["prof_lake_at_rest_x"], data["prof_lake_at_rest_b"], data["prof_lake_at_rest_h_hr2"]
    eta1 = h1_2 + b1
    ax_a.fill_between(x1, 0.0, b1, color=C_BED, alpha=0.92, label="Bed topography $b(x)$")
    ax_a.plot(x1, b1, color=C_BED_EDGE, lw=1.2)
    ax_a.fill_between(x1, b1, eta1, where=(h1_2 > 1e-12), color=C_BLUE, alpha=0.20)
    ax_a.plot(x1, eta1, "-", color=C_BLUE, lw=2.0, label=r"AP-Suliciu-HR2 $\eta = h + b$")
    ax_a.axhline(1.0, ls=":", color=C_DARK, lw=1.2, label=r"Exact $H_0 = 1.0\,$m")
    ax_a.annotate("Emergent dry island", xy=(7.02, 1.24), xytext=(7.6, 1.32),
                  fontsize=8.4, arrowprops=dict(arrowstyle="->", color="#444444", lw=1.0), color="#222222")
    ax_a.set_title("(a) Lake-at-Rest with Emergent Island ($n = 0.08$)")
    ax_a.set_xlabel(r"$x$ (m)")
    ax_a.set_ylabel("Elevation (m)")
    ax_a.set_ylim(0.0, 1.48)
    ax_a.legend(loc="upper left")

    # (b) Dry-bed dam-break with friction + fair baselines
    x2 = data["prof_dambreak_dry_x"]
    ax_b.plot(x2, data["prof_dambreak_dry_h_ref"], "-", color=C_DARK, lw=2.2, label="Ref ($N{=}1200$)")
    ax_b.plot(x2, data["prof_dambreak_dry_h_rus"], "--", color=C_ORANGE, lw=1.5, label="Rusanov (1st)")
    ax_b.plot(x2, data["prof_dambreak_dry_h_aphll"], ":", color=C_GOLD, lw=1.6, label="AP-HLL (1st)")
    ax_b.plot(x2, data["prof_dambreak_dry_h_mhll"], "-.", color=C_PURPLE, lw=1.5, label="MUSCL-HLL (2nd)")
    ax_b.plot(x2, data["prof_dambreak_dry_h_hr2"], "-", color=C_BLUE, lw=1.8, marker="o",
              ms=3.4, mfc="white", markevery=8, label="AP-Suliciu-HR2")
    ax_b.set_title(r"(b) Dry-Bed Dam-Break with Friction ($n{=}0.05$, $T{=}0.8\,$s)")
    ax_b.set_xlabel(r"$x$ (m)")
    ax_b.set_ylabel(r"Water depth $h$ (m)")
    ax_b.legend(loc="lower left", fontsize=7.9)

    axins_b = ax_b.inset_axes([0.54, 0.52, 0.43, 0.43])
    mask_b = (x2 >= 5.8) & (x2 <= 8.8)
    axins_b.plot(x2[mask_b], data["prof_dambreak_dry_h_ref"][mask_b], "-", color=C_DARK, lw=1.8)
    axins_b.plot(x2[mask_b], data["prof_dambreak_dry_h_rus"][mask_b], "--", color=C_ORANGE, lw=1.2)
    axins_b.plot(x2[mask_b], data["prof_dambreak_dry_h_mhll"][mask_b], "-.", color=C_PURPLE, lw=1.2)
    axins_b.plot(x2[mask_b], data["prof_dambreak_dry_h_hr2"][mask_b], "-", color=C_BLUE, lw=1.5,
                 marker="o", ms=3.0, mfc="white", markevery=3)
    axins_b.set_title("Wet-dry front zoom", fontsize=8.0, pad=2)
    axins_b.set_facecolor("white")
    axins_b.tick_params(labelsize=7.4)
    axins_b.grid(True, alpha=0.22, ls="--", lw=0.5)

    # (c) Stiff Manning overland flow (n=2.5)
    x3 = data["prof_ap_diffusive_x"]
    ax_c.plot(x3, data["prof_ap_diffusive_h0"], ":", color="#888888", lw=1.3, label=r"Initial $h(x,0)$")
    ax_c.plot(x3, data["prof_ap_diffusive_h_ref"], "-", color=C_DARK, lw=2.3, label="Ref ($N{=}640$)")
    ax_c.plot(x3, data["prof_ap_diffusive_h_rus"], "--", color=C_ORANGE, lw=1.6, label="Rusanov (1st)")
    ax_c.plot(x3, data["prof_ap_diffusive_h_mhll"], ":", color=C_PURPLE, lw=1.8, label="MUSCL-HLL (2nd)")
    ax_c.plot(x3, data["prof_ap_diffusive_h_aphll"], "-.", color=C_GOLD, lw=1.5, label="AP-HLL (1st)")
    ax_c.plot(x3, data["prof_ap_diffusive_h_hr2"], "-", color=C_BLUE, lw=1.9, marker="o",
              ms=3.5, mfc="white", markevery=6, label="AP-Suliciu-HR2")
    ax_c.set_title(r"(c) Stiff Manning Overland Flow ($n{=}2.5$, $N{=}80$, $T{=}8\,$s)")
    ax_c.set_xlabel(r"$x$ (m)")
    ax_c.set_ylabel(r"Water depth $h$ (m)")
    ax_c.legend(loc="upper right", fontsize=7.9)

    # (d) Thacker 1D parabolic bowl
    x4, b4 = data["prof_thacker_bowl_x"], data["prof_thacker_bowl_b"]
    ax_d.fill_between(x4, 0.0, b4, color=C_BED, alpha=0.88, label="Parabolic bed $b(x)$")
    ax_d.plot(x4, b4, color=C_BED_EDGE, lw=1.2)
    ax_d.plot(x4, b4 + data["prof_thacker_bowl_h_ref"], "-", color=C_DARK, lw=2.2, label=r"Thacker exact ($T{=}\pi/\omega$)")
    ax_d.plot(x4, b4 + data["prof_thacker_bowl_h_rus"], "--", color=C_ORANGE, lw=1.5, label="Rusanov (1st)")
    ax_d.plot(x4, b4 + data["prof_thacker_bowl_h_mhll"], "-.", color=C_PURPLE, lw=1.5, label="MUSCL-HLL (2nd)")
    ax_d.plot(x4, b4 + data["prof_thacker_bowl_h_hr2"], "-", color=C_BLUE, lw=1.9, marker="o",
              ms=3.4, mfc="white", markevery=5, label="AP-Suliciu-HR2")
    ax_d.set_ylim(0.0, 1.12)
    ax_d.set_xlim(-3.5, 3.5)
    ax_d.set_title(r"(d) Thacker Parabolic Bowl Moving Shorelines ($N{=}100$)")
    ax_d.set_xlabel(r"$x$ (m)")
    ax_d.set_ylabel("Elevation (m)")
    ax_d.legend(loc="upper center", fontsize=7.8, ncol=2)

    _save(fig, "fig3_1d_benchmarks")


# --------------------------------------------------------------------------- #
# Fig 4: Realistic Meter-Scale Sheet Flow + 2D Joint Stiff Dry-Front Spreading
# --------------------------------------------------------------------------- #
def plot_fig4_joint_stiff_wetdry(data: np.lib.npyio.NpzFile, metrics: dict) -> None:
    jm = metrics["joint_stiff_wetdry"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.4, 3.95))
    fig.subplots_adjust(wspace=0.40)

    # (a) Realistic physical-scale thin overland sheet flow (L=400m, dx=5m, n=0.08, h<=0.05m)
    xs = data["sheet1d_x"]
    ax1.plot(xs, data["sheet1d_h0"] * 100.0, ":", color="#888888", lw=1.3, label=r"Initial $h(x,0)$")
    ax1.plot(xs, data["sheet1d_h_ref"] * 100.0, "-", color=C_DARK, lw=2.3, label="Ref ($N{=}640$)")
    ax1.plot(xs, data["sheet1d_h_rus"] * 100.0, "--", color=C_ORANGE, lw=1.6, label="Rusanov (1st)")
    ax1.plot(xs, data["sheet1d_h_aphll"] * 100.0, "-.", color=C_GOLD, lw=1.5, label="AP-HLL (1st)")
    ax1.plot(xs, data["sheet1d_h_mhll"] * 100.0, ":", color=C_PURPLE, lw=1.8, label="MUSCL-HLL (2nd)")
    ax1.plot(xs, data["sheet1d_h_hr2"] * 100.0, "-", color=C_BLUE, lw=1.9, marker="o", ms=3.3, mfc="white", markevery=6,
             label="AP-Suliciu-HR2")
    ax1.set_xlim(0.0, 360.0)
    ax1.set_xlabel(r"$x$ (m)  ($\Delta x = 5\,$m)")
    ax1.set_ylabel(r"Sheet depth $h$ (cm)")
    ax1.set_title(r"(a) Realistic Sheet Flow ($n{=}0.08$, $T{=}120\,$s)")
    ax1.legend(loc="upper right", fontsize=7.4)

    # (b) 2D dry-bed stiff radial spreading contours: Iso-HR2 vs Uncoupled-1D
    Xj, Yj = data["joint2d_X"], data["joint2d_Y"]
    h_iso, h_unc = data["joint2d_h_iso"], data["joint2d_h_unc"]
    water_cmap = LinearSegmentedColormap.from_list("soft_water", ["#FFFFFF", "#DCEEF7", "#8AC4DF", "#2A82B5", "#0E4B73"])
    im = ax2.pcolormesh(Xj, Yj, h_iso, shading="auto", cmap=water_cmap, vmin=0.0, vmax=float(h_iso.max()))
    lvls = [0.02, 0.08, 0.16, 0.24, 0.32]
    ax2.contour(Xj, Yj, h_iso, levels=lvls, colors=C_DARK, linewidths=1.1, linestyles="-")
    ax2.contour(Xj, Yj, h_unc, levels=lvls, colors=C_ORANGE, linewidths=1.2, linestyles="--")
    ax2.plot([], [], "-", color=C_DARK, lw=1.2, label="Isotropic HR2")
    ax2.plot([], [], "--", color=C_ORANGE, lw=1.2, label="Uncoupled-1D")
    ax2.set_xlim(2.0, 8.0)
    ax2.set_ylim(2.0, 8.0)
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"$x$ (m)")
    ax2.set_ylabel(r"$y$ (m)")
    ax2.set_title(r"(b) 2D Dry-Bed Stiff Spreading ($n{=}2.5$)")
    ax2.legend(loc="upper right", fontsize=7.8)
    cax2 = make_axes_locatable(ax2).append_axes("right", size="4.8%", pad=0.06)
    cb = fig.colorbar(im, cax=cax2)
    cb.set_label(r"$h$ (m)", fontsize=8.5)

    # (c) 0/30/45 deg radial shoreline profiles
    rj = data["joint2d_r"]
    ax3.plot(rj, data["joint2d_iso_0"], "-", color=C_BLUE, lw=1.9, label=r"Iso $0^\circ$")
    ax3.plot(rj, data["joint2d_iso_30"], "--", color=C_SKY, lw=1.7, label=r"Iso $30^\circ$")
    ax3.plot(rj, data["joint2d_iso_45"], ":", color=C_DARK, lw=1.6, label=r"Iso $45^\circ$")
    ax3.plot(rj, data["joint2d_unc_0"], "-", color=C_ORANGE, lw=1.4, alpha=0.85, label=r"Uncoupled $0^\circ$")
    ax3.plot(rj, data["joint2d_unc_45"], "-.", color=C_GOLD, lw=1.5, alpha=0.90, label=r"Uncoupled $45^\circ$")
    ax3.axvline(1.8, color="#666666", ls=":", lw=0.9)
    ax3.text(1.84, 0.19, f"At $r{{=}}1.8\\,$m:\nIso: {100*jm['spread_2d_iso']:.2f}%\nUnc.: {100*jm['spread_2d_unc']:.2f}%",
             fontsize=7.9, color="#222222")
    ax3.set_xlim(0.0, 2.75)
    ax3.set_xlabel(r"Radial distance $r$ (m)")
    ax3.set_ylabel(r"Water depth $h$ (m)")
    ax3.set_title("(c) Dry-Front Directional Spread")
    ax3.legend(loc="lower left", fontsize=7.4, ncol=2)

    _save(fig, "fig4_joint_stiff_wetdry")


# --------------------------------------------------------------------------- #
# Fig 5: Comprehensive Energy Audit (CFL<=0.40) + Flat-Bed EC + Work-Precision (Flux Evals)
# --------------------------------------------------------------------------- #
def plot_fig5_energy_and_work_precision(metrics: dict) -> None:
    eng = metrics["energy"]
    b2 = metrics["bench_2d"]
    wp = metrics["work_precision"]
    fec = eng["flat_ec_audit"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.8, 4.0))
    fig.subplots_adjust(wspace=0.29)

    # (a) Energy decay (1D + 2D dam-break) + steep-step exact CFL^2 inset ({0.40, 0.20, 0.10, 0.05})
    t1 = np.array(eng["times"])
    E1_hr1 = np.array(eng["E_hr1"]) / eng["E_hr1"][0]
    E1_hr2 = np.array(eng["E_hr2"]) / eng["E_hr2"][0]
    t2 = np.array(b2["dam2d_times"])
    E2_hr2 = np.array(b2["dam2d_E"]) / b2["dam2d_E"][0]

    ax1.plot(t1, E1_hr1, "^-.", color=C_GREEN, lw=1.6, ms=4.2, label="1D Dam-break (HR1)")
    ax1.plot(t1, E1_hr2, "o-", color=C_BLUE, lw=2.0, ms=4.4, label="1D Dam-break (HR2)")
    ax1.plot(t2, E2_hr2, "s--", color=C_PURPLE, lw=1.8, ms=4.0, label="2D Island Dam-break (HR2)")
    ax1.set_ylim(0.65, 1.23)
    ax1.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax1.spines["left"].set_bounds(0.65, 1.01)
    ax1.set_xlabel(r"Time $t$ (s)")
    ax1.set_ylabel(r"Normalized energy $\mathcal{E}(t)/\mathcal{E}(0)$")
    ax1.set_title("(a) 1D/2D Energy Decay & Step Residual")
    ax1.legend(loc="lower left", fontsize=7.3, framealpha=0.94)

    axins = ax1.inset_axes([0.48, 0.72, 0.48, 0.26])
    cfls = np.array(eng["cfls"])
    dE_step = np.array(eng["step_rel_dE_n0_hr1"])
    axins.loglog(cfls, dE_step, "o-", color=C_ORANGE, lw=1.5, ms=3.8, label="HR1 step")
    axins.loglog(cfls, dE_step[0] * (cfls / cfls[0]) ** 2, ":", color="#444444", lw=1.1, label=r"$\propto \mathrm{CFL}^2$")
    axins.set_xticks([0.05, 0.10, 0.20, 0.40])
    axins.set_xticklabels(["0.05", "0.10", "0.20", "0.40"])
    axins.xaxis.set_minor_formatter(mticker.NullFormatter())
    axins.set_xlabel("CFL", fontsize=7.0, labelpad=0.5)
    axins.set_ylabel(r"$\max\Delta\mathcal{E}/\mathcal{E}_0$", fontsize=7.0, labelpad=0.5)
    axins.set_title(r"Steep step ($n{=}0$)", fontsize=7.2, pad=2)
    axins.tick_params(labelsize=6.5)
    axins.set_facecolor("white")
    axins.grid(True, alpha=0.22, ls="--", lw=0.5)
    axins.legend(loc="lower right", fontsize=6.2, frameon=False)

    # (b) Flat-bed EC activation curve at strict CFL=0.38 < 0.40
    gams = np.array(fec["h05_gammas"])
    idx_act = np.arange(1, len(gams) + 1)
    med_w = 1.0 - fec["h05_gamma_median"]
    ax2.plot(idx_act, 1.0 - gams, "o-", color=C_BLUE, lw=1.7, ms=4.0, label=r"$1 - \gamma_{\mathrm{lo}}$ (low-order weight)")
    ax2.axhline(med_w, ls="--", color=C_ORANGE, lw=1.4,
                label=rf"Median $1-\gamma_{{\mathrm{{lo}}}} = {med_w * 1e4:.2f}\times 10^{{-4}}$")
    ax2.fill_between(idx_act, 0.0, 1.0 - gams, color=C_SKY, alpha=0.18)
    ax2.set_ylim(0.0, 0.00075)
    ax2.ticklabel_format(axis="y", style="sci", scilimits=(-4, -4))
    ax2.set_xlabel(r"Flat-bed EC activation index ($\mathrm{CFL}=0.38$)")
    ax2.set_ylabel(r"Low-order blending weight $1 - \gamma_{\mathrm{lo}}$")
    ax2.set_title(r"(b) Flat-Bed EC Audit (H03→H05, $b{\equiv}0, n{=}0$)")
    ax2.legend(loc="upper right", fontsize=7.7)

    # (c) Work-Precision vs implementation-independent total interface flux evaluations!
    st = wp["stiff"]
    style_map = {
        "rus": ("s--", C_ORANGE, "Rusanov (1st)"),
        "aphll": ("^-.", C_GOLD, "AP-HLL (1st)"),
        "mhll": ("d:", C_PURPLE, "MUSCL-HLL (2nd)"),
        "hr1": ("P-.", C_SKY, "AP-Suliciu-HR1 (1st)"),
        "hr2": ("o-", C_BLUE, "AP-Suliciu-HR2 (2nd)"),
        "h05": ("v-", C_GREEN, "H05 (Sharp+EC)"),
    }
    for m, (fmt, col, lbl) in style_map.items():
        ax3.loglog(st[m]["flux_evals"], st[m]["err"], fmt, color=col, lw=1.8, ms=5.0, label=lbl)
    ax3.set_xlabel("Total interface flux evaluations (impl.-independent)")
    ax3.set_ylabel(r"Relative $L^1$ error ($n{=}2.5, T{=}4\,$s)")
    ax3.set_title("(c) Work–Precision ($N{=}40$–$320$, Flux Evals)")
    ax3.legend(loc="lower left", fontsize=7.2)

    _save(fig, "fig5_energy_and_work_precision")


# --------------------------------------------------------------------------- #
# Fig 6: 2D 45-deg Stiff Overland Flow & Off-Axis 0/30/45 deg Anisotropy
# --------------------------------------------------------------------------- #
def plot_fig6_2d_ap_and_anisotropy(data: np.lib.npyio.NpzFile, metrics: dict) -> None:
    b2 = metrics["bench_2d"]
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(14.8, 4.0))
    fig.subplots_adjust(wspace=0.48)

    X, Y = data["ap2d_X"], data["ap2d_Y"]
    h_hr2, h_ref = data["ap2d_h_hr2"], data["ap2d_h_ref"]
    vmin, vmax = 0.05, float(max(h_ref.max(), h_hr2.max()))

    # (a) 2D Isotropic HR2 contour map
    im = ax1.pcolormesh(X, Y, h_hr2, shading="auto", cmap="YlGnBu", vmin=vmin, vmax=vmax)
    ax1.contour(X, Y, h_hr2, levels=8, colors="white", linewidths=0.75, alpha=0.85)
    ax1.contour(X, Y, data["ap2d_b"] + 0.035 * (X + Y), levels=[0.04, 0.09], colors=C_ORANGE, linestyles="--", linewidths=1.1)
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"$x$ (m)")
    ax1.set_ylabel(r"$y$ (m)")
    ax1.set_title(r"(a) 2D Isotropic HR2 ($64^2$, $n{=}2.5$)")
    cax1 = make_axes_locatable(ax1).append_axes("right", size="4.8%", pad=0.06)
    cb = fig.colorbar(im, cax=cax1, format=mticker.FormatStrFormatter("%.2f"))
    cb.set_label(r"$h$ (m)", fontsize=8.5)

    # (b) Diagonal cross-section x=y vs 256^2 independent reference
    diag_s = np.sqrt(2.0) * np.diag(X)
    ax2.plot(diag_s, np.diag(data["ap2d_h0"]), ":", color="#888888", lw=1.2, label=r"Initial $h_0$")
    ax2.plot(diag_s, np.diag(h_ref), "-", color=C_DARK, lw=2.3, label=r"Ref ($256^2$)")
    ax2.plot(diag_s, np.diag(data["ap2d_h_rus"]), "--", color=C_ORANGE, lw=1.6, label="2D Rusanov")
    ax2.plot(diag_s, np.diag(data["ap2d_h_mhll"]), ":", color=C_PURPLE, lw=1.8, label="2D MUSCL-HLL")
    ax2.plot(diag_s, np.diag(data["ap2d_h_aniso"]), "-.", color=C_GOLD, lw=1.5, label="Uncoupled-1D HR2")
    ax2.plot(diag_s, np.diag(h_hr2), "-", color=C_BLUE, lw=1.9, marker="o", ms=3.3, mfc="white", markevery=4,
             label="Isotropic HR2")
    ax2.set_xlabel(r"Diagonal distance $s = \sqrt{2}\,x$ (m)")
    ax2.set_ylabel(r"Water depth $h$ (m)")
    ax2.set_title("(b) Diagonal Slice ($x=y$) vs. $256^2$ Ref")
    ax2.legend(loc="upper right", fontsize=7.5)

    # (c) Full 0..90 deg (10-ray) radial anisotropy envelope & mesh refinement
    rr = data["rot_r"]
    if "rot_iso_lo" in data.files:
        iso_lo, iso_hi = data["rot_iso_lo"], data["rot_iso_hi"]
        unc_lo, unc_hi = data["rot_unc_lo"], data["rot_unc_hi"]
    else:
        iso_lo = np.minimum.reduce([data["rot_iso_0"], data["rot_iso_30"], data["rot_iso_45"]])
        iso_hi = np.maximum.reduce([data["rot_iso_0"], data["rot_iso_30"], data["rot_iso_45"]])
        unc_lo = np.minimum.reduce([data["rot_unc_0"], data["rot_unc_30"], data["rot_unc_45"]])
        unc_hi = np.maximum.reduce([data["rot_unc_0"], data["rot_unc_30"], data["rot_unc_45"]])

    ax3.fill_between(rr, unc_lo, unc_hi, color=C_ORANGE, alpha=0.22, label=f"Uncoupled 0–90° ({100*b2['rot_aniso_err_uncoupled']:.2f}%)")
    ax3.plot(rr, data["rot_unc_0"], "--", color=C_ORANGE, lw=1.4, label=r"Uncoupled $0^\circ$")
    ax3.plot(rr, data["rot_unc_45"], "-.", color=C_GOLD, lw=1.4, label=r"Uncoupled $45^\circ$")
    ax3.fill_between(rr, iso_lo, iso_hi, color=C_BLUE, alpha=0.26, label=f"Isotropic 0–90° ({100*b2['rot_aniso_err_iso']:.2f}%)")
    ax3.plot(rr, data["rot_iso_0"], "-", color=C_BLUE, lw=1.8, label=r"Isotropic $0^\circ$")
    ax3.axvline(1.5, color="#666666", ls=":", lw=0.9)
    ax3.set_xlim(0.4, 3.0)
    ax3.set_xlabel(r"Radial distance $r$ (m)")
    ax3.set_ylabel(r"Water depth $h$ (m)")
    ax3.set_title(r"(c) $0^\circ$–$90^\circ$ Spread & Mesh Refinement")
    ax3.legend(loc="lower left", fontsize=6.8)

    if "rot_grid_Ns" in b2:
        axins3 = ax3.inset_axes([0.54, 0.54, 0.44, 0.42])
        Ns_r = np.array(b2["rot_grid_Ns"])
        axins3.loglog(Ns_r, 100.0 * np.array(b2["rot_e_aniso_unc"]), "s--", color=C_ORANGE, lw=1.3, ms=3.8, label="Unc.")
        axins3.loglog(Ns_r, 100.0 * np.array(b2["rot_e_aniso_iso"]), "o-", color=C_BLUE, lw=1.5, ms=4.0, label="Iso.")
        axins3.set_xticks(Ns_r)
        axins3.set_xticklabels([str(n) for n in Ns_r])
        axins3.set_yticks([1.0, 2.0, 4.0, 8.0])
        axins3.set_yticklabels(["1", "2", "4", "8"])
        axins3.xaxis.set_minor_formatter(mticker.NullFormatter())
        axins3.yaxis.set_minor_formatter(mticker.NullFormatter())
        axins3.set_xlabel(r"$N$", fontsize=7.0, labelpad=1)
        axins3.set_ylabel(r"$E_{\mathrm{aniso}}$ (%)", fontsize=7.0, labelpad=0.5)
        axins3.set_title(r"$0^\circ$–$90^\circ$ ($r{=}1.5\,$m)", fontsize=7.2, pad=2)
        axins3.tick_params(labelsize=6.5)
        axins3.set_facecolor("white")
        axins3.grid(True, alpha=0.22, ls="--", lw=0.5)
        axins3.legend(loc="lower left", fontsize=6.0, frameon=False)

    _save(fig, "fig6_2d_ap_and_anisotropy")


# --------------------------------------------------------------------------- #
# Fig 7: 2D Dry Island Dam-Break + 2D V-Tilted Rough Catchment (80^2, 400m) + Elliptical Mound
# --------------------------------------------------------------------------- #
def plot_fig7_2d_island_and_elliptical(data: np.lib.npyio.NpzFile) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.8, 3.9),
        gridspec_kw={"width_ratios": [1.0, 1.0, 1.15], "wspace": 0.44},
    )

    # (a) 2D dry dam-break around emergent island
    X3, Y3 = data["dam2d_X"], data["dam2d_Y"]
    h3, b3 = data["dam2d_h"], data["dam2d_b"]
    qx3, qy3 = data["dam2d_qx"], data["dam2d_qy"]
    water_cmap = LinearSegmentedColormap.from_list("mid_water", ["#FFFFFF", "#D8ECF6", "#7FBBD8", "#2B7CAE", "#165078"])
    im1 = ax1.pcolormesh(X3, Y3, h3, shading="auto", cmap=water_cmap, vmin=0.0, vmax=float(h3.max()))
    ax1.contour(X3, Y3, b3, levels=[0.2, 0.45, 0.7], colors="#6B4F35", linewidths=1.25, linestyles="-")
    step = 5
    Xs, Ys, hs = X3[::step, ::step], Y3[::step, ::step], h3[::step, ::step]
    wet_m = hs > 0.05
    uxs = qx3[::step, ::step][wet_m] / hs[wet_m]
    uys = qy3[::step, ::step][wet_m] / hs[wet_m]
    ax1.quiver(Xs[wet_m], Ys[wet_m], uxs, uys,
               color="#FFF7DC", edgecolor="#1E293B", linewidth=0.35, scale=26.0, width=0.0060, alpha=0.95)
    ax1.annotate("Emergent island", xy=(6.8, 5.2), xytext=(5.5, 9.0),
                 fontsize=8.2, color="#5C422B", fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color="#5C422B", lw=1.1))
    ax1.set_aspect("equal")
    ax1.set_xlabel(r"$x$ (m)")
    ax1.set_ylabel(r"$y$ (m)")
    ax1.set_title(r"(a) 2D Dry Dam-Break w/ Island ($64^2$)")
    cax1 = make_axes_locatable(ax1).append_axes("right", size="4.8%", pad=0.06)
    cb1 = fig.colorbar(im1, cax=cax1)
    cb1.set_label(r"$h$ (m)", fontsize=8.5)

    # (b) 2D Realistic Meter-Scale V-Tilted Rough Catchment (80^2, [0,400]^2 m, dx=5m, n=0.08)
    Xvc, Yvc = data["vc_X"], data["vc_Y"]
    hvc, bvc = data["vc_h_hr2"], data["vc_b"]
    im2 = ax2.pcolormesh(Xvc, Yvc, hvc * 100.0, shading="auto", cmap=water_cmap, vmin=0.0, vmax=float(hvc.max() * 100.0))
    ax2.contour(Xvc, Yvc, bvc, levels=8, colors="#6B4F35", linewidths=0.85, linestyles="--", alpha=0.75)
    ax2.axvline(200.0, color=C_ORANGE, ls=":", lw=1.0, alpha=0.8)
    ax2.set_aspect("equal")
    ax2.set_xlabel(r"$x$ (m)")
    ax2.set_ylabel(r"$y$ (m)")
    ax2.set_title(r"(b) 2D V-Catchment ($80^2$, $\Delta x{=}5\,$m, $n{=}0.08$)")
    cax2 = make_axes_locatable(ax2).append_axes("right", size="4.8%", pad=0.06)
    cb2 = fig.colorbar(im2, cax=cax2)
    cb2.set_label(r"$h$ (cm)", fontsize=8.5)

    # (c) 2D Elliptical Rough Mound Perturbation (n=0.05, 100x50)
    Xe, Ye, be = data["ellip_X"], data["ellip_Y"], data["ellip_b"]
    eta005 = data["ellip_eta_005"]
    vlim = float(np.max(np.abs(eta005 - 1.0)))
    im3 = ax3.pcolormesh(Xe, Ye, eta005 - 1.0, shading="auto", cmap="RdBu_r", vmin=-vlim, vmax=vlim)
    ax3.contour(Xe, Ye, eta005 - 1.0, levels=np.linspace(-vlim * 0.85, vlim * 0.85, 11),
                colors="#222222", linewidths=0.55, alpha=0.72)
    ax3.contour(Xe, Ye, be, levels=[0.2, 0.5, 0.7], colors="#5C422B", linestyles="--", linewidths=1.0)
    ax3.set_aspect("equal")
    ax3.set_xlabel(r"$x$ (m)")
    ax3.set_ylabel(r"$y$ (m)")
    ax3.set_title(r"(c) 2D Elliptical Mound ($n{=}0.05$, $100{\times}50$)")
    cax3 = make_axes_locatable(ax3).append_axes("right", size="4.5%", pad=0.06)
    cb3 = fig.colorbar(im3, cax=cax3)
    cb3.set_label(r"$\eta - 1$ (m)", fontsize=8.5)

    _save(fig, "fig7_2d_island_and_elliptical")


def main() -> int:
    _apply_style()
    data = np.load(ROOT / "artifacts" / "paper_experiments.npz")
    metrics = json.loads((ROOT / "artifacts" / "paper_metrics.json").read_text(encoding="utf-8"))

    plot_fig1_method_schematic()
    plot_fig2_convergence_and_ap(data, metrics)
    plot_fig3_1d_benchmarks(data, metrics)
    plot_fig4_joint_stiff_wetdry(data, metrics)
    plot_fig5_energy_and_work_precision(metrics)
    plot_fig6_2d_ap_and_anisotropy(data, metrics)
    plot_fig7_2d_island_and_elliptical(data)
    print(f"[plot] Generated all 7 polished v4 publication figures in {FIG_DIR.relative_to(ROOT).as_posix()}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
