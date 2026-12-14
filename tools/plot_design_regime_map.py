"""tools/plot_design_regime_map.py —— 生成 JCP 论文 Fig. 1（物理控制体与无量纲刚度多流态桥接图），无图例压线、1D 记号一致。"""
from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "report" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.0,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.2,
        "axes.edgecolor": "#222222",
        "axes.linewidth": 0.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.35), gridspec_kw={"width_ratios": [1.05, 1.0], "wspace": 0.22})

    # ------------------------------------------------------------------ #
    # (a) Physical Domain & Singular Manning Balance
    # ------------------------------------------------------------------ #
    x = np.linspace(0.0, 10.0, 500)
    b = (
        0.16 * np.exp(-0.08 * x)
        + 0.34 * np.exp(-((x - 4.3) / 1.15) ** 2)
        + 0.72 * np.exp(-((x - 8.2) / 0.82) ** 2)
    )
    eta_raw = 0.78 - 0.032 * x - 0.015 * np.sin(0.55 * x)
    # Find shoreline crossing around x ~ 7.5
    cross_idx = np.where((x > 6.5) & (b >= eta_raw))[0][0]
    x_shore = float(x[cross_idx])
    y_shore = float(b[cross_idx])
    eta = np.where(x <= x_shore, eta_raw, b)

    # Water & Bed fills
    ax1.fill_between(x, 0.0, b, color="#C8B49E", alpha=0.88, zorder=2)
    ax1.plot(x, b, color="#7A5F47", lw=1.5, zorder=3)
    wet_mask = x <= x_shore
    ax1.fill_between(x[wet_mask], b[wet_mask], eta[wet_mask], color="#BFE1F6", alpha=0.78, zorder=1)
    ax1.plot(x[wet_mask], eta[wet_mask], color="#1D6298", lw=2.1, zorder=4)

    # Control volume cell i (Delta x)
    xL, xR = 1.75, 2.85
    ax1.axvline(xL, ymin=0.0, ymax=0.78, color="#324B6B", ls="--", lw=1.0, zorder=5)
    ax1.axvline(xR, ymin=0.0, ymax=0.78, color="#324B6B", ls="--", lw=1.0, zorder=5)
    ax1.text(0.5 * (xL + xR), 0.045, r"Cell $i$ ($\Delta x$)", ha="center", va="bottom",
             fontsize=8.6, color="#243B55", fontweight="bold", zorder=6)

    # Depth arrow h inside cell i
    xm = 2.30
    bm = float(np.interp(xm, x, b))
    em = float(np.interp(xm, x, eta))
    ax1.annotate("", xy=(xm, em - 0.01), xytext=(xm, bm + 0.01),
                 arrowprops=dict(arrowstyle="<->", color="#1C496D", lw=1.15), zorder=6)
    ax1.text(xm + 0.14, 0.45, r"$h$", fontsize=10.5, color="#1C496D", fontweight="bold", zorder=6)

    # Bed elevation arrow b(x)
    xb = 0.72
    bb = float(np.interp(xb, x, b))
    ax1.annotate("", xy=(xb, bb), xytext=(xb, 0.0),
                 arrowprops=dict(arrowstyle="<->", color="#5C4430", lw=1.0), zorder=6)
    ax1.text(xb + 0.14, 0.075, r"$b(x)$", fontsize=9.2, color="#5C4430", zorder=6)

    # Free surface label
    ax1.text(0.32, 0.805, r"$\eta = h + b$", fontsize=9.6, color="#1D6298", fontweight="bold")

    # Flow flux arrow & Manning drag arrow
    ax1.annotate("", xy=(3.42, 0.525), xytext=(1.58, 0.525),
                 arrowprops=dict(arrowstyle="-|>", color="#1D6298", lw=2.0), zorder=6)
    ax1.annotate("", xy=(3.60, 0.495), xytext=(4.85, 0.495),
                 arrowprops=dict(arrowstyle="-|>", color="#BA5A1A", lw=2.0), zorder=6)

    # Callout boxes
    ax1.text(1.92, 0.915, r"Flux $F^h,\; \mathcal{F}^q$", ha="center", va="center", fontsize=8.7,
             color="#1E3A5F",
             bbox=dict(boxstyle="round,pad=0.24", fc="#F4F8FC", ec="#2B4C7E", lw=0.9))

    ax1.annotate(r"Manning drag: $-g n^2 \frac{|q|q}{h^{7/3}}$",
                 xy=(4.25, 0.505), xytext=(4.62, 0.915), ha="center", va="center", fontsize=8.6,
                 color="#9A4512",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#FFF7F0", ec="#BA5A1A", lw=0.9),
                 arrowprops=dict(arrowstyle="->", color="#BA5A1A", lw=1.05, ls=":"))

    # Shoreline dot & callout
    ax1.plot(x_shore, y_shore, "o", color="#9E2A2B", ms=6.2, zorder=7)
    ax1.annotate("Moving wet–dry front\n" + r"($h \to 0^+,\; q \to 0$)",
                 xy=(x_shore - 0.02, y_shore + 0.02), xytext=(7.85, 0.905), ha="center", va="center",
                 fontsize=8.4, color="#8C1D18",
                 bbox=dict(boxstyle="round,pad=0.26", fc="#FFF5F5", ec="#9E2A2B", lw=0.9),
                 arrowprops=dict(arrowstyle="->", color="#9E2A2B", lw=1.15))

    # Emergent dry bed label (cleanly centered inside the brown hill, scalar italic q=0)
    ax1.text(8.22, 0.165, "Emergent dry bed\n" + r"($h = 0,\; q = 0$)",
             ha="center", va="center", fontsize=7.9, color="#3A281A", fontweight="bold", zorder=6)

    ax1.set_xlim(0.0, 10.0)
    ax1.set_ylim(0.0, 1.07)
    ax1.set_xticks([0, 2, 4, 6, 8, 10])
    ax1.set_yticks([0.0, 0.4, 0.8])
    ax1.set_xlabel(r"Spatial coordinate $x$")
    ax1.set_ylabel(r"Elevation $z$")
    ax1.set_title("(a) Physical Domain & Singular Manning Balance", pad=8, color="#1A3251")

    # ------------------------------------------------------------------ #
    # (b) Multi-Regime Modeling Bridge Across Stiffness X
    # ------------------------------------------------------------------ #
    X = np.logspace(-2.5, 2.5, 500)
    gam_ap = 1.0 / (1.0 + X ** 2)
    sig_hi = 1.0 - gam_ap ** 2
    stiff_fac = X / (1.0 + X ** 2)

    # Three regime bands
    ax2.axvspan(10 ** -2.5, 0.5, color="#EAF2FB", alpha=0.80, zorder=0)
    ax2.axvspan(0.5, 10.0, color="#EAF5EE", alpha=0.75, zorder=0)
    ax2.axvspan(10.0, 10 ** 2.5, color="#FDF2E7", alpha=0.80, zorder=0)
    ax2.axvline(0.5, color="#2D6A9F", ls="--", lw=1.05, alpha=0.85, zorder=1)
    ax2.axvline(10.0, color="#C2641E", ls="--", lw=1.05, alpha=0.85, zorder=1)
    ax2.grid(True, which="major", ls=":", lw=0.6, alpha=0.45, color="#888888", zorder=1)

    ax2.semilogx(X, gam_ap, "-", color="#2B6CB0", lw=2.3, label=r"$\gamma^{\mathrm{AP}} = (1 + X^2)^{-1}$", zorder=4)
    ax2.semilogx(X, sig_hi, "--", color="#C05621", lw=2.2, label=r"$\sigma^{\mathrm{hi}} = 1 - (\gamma^{\mathrm{AP}})^2$", zorder=4)
    ax2.semilogx(X, stiff_fac, ":", color="#2F855A", lw=2.1, label=r"$X/(1 + X^2) \leq \frac{1}{2}$", zorder=4)

    # Regime headers at top
    ax2.text(0.042, 1.135, "Regime I\n" + r"($X \leq 0.5$)" + "\n2nd-order HR2",
             ha="center", va="center", fontsize=8.4, color="#1D4E7A", fontweight="bold")
    ax2.text(2.24, 1.135, "Regime II\n" + r"($0.5 < X < 10$)" + "\nDual partition",
             ha="center", va="center", fontsize=8.4, color="#226847", fontweight="bold")
    ax2.text(56.0, 1.135, "Regime III\n" + r"($X \geq 10$)" + "\nDiffusive AP",
             ha="center", va="center", fontsize=8.4, color="#9C4611", fontweight="bold")

    # Regime mechanism callouts cleanly placed in lower left / lower right
    ax2.text(0.035, 0.255, "Cell-centered\nfriction\n" + r"$\mathcal{O}(\Delta x^2)$",
             ha="center", va="center", fontsize=8.2, color="#1D4E7A",
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#4A85B5", lw=0.85, alpha=0.94))
    ax2.text(62.0, 0.255, "Interface-coupled\ncontact drag\n" + r"$F^h/\varepsilon \to F^{h,\mathrm{DW}}$",
             ha="center", va="center", fontsize=8.2, color="#9C4611",
             bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#C87533", lw=0.85, alpha=0.94))

    # Legend cleanly placed in the wide-open right pocket (between y=0.52 and y=0.87, X in [10, 260]) — ZERO curve overlap!
    ax2.legend(loc="center right", bbox_to_anchor=(0.985, 0.64), fontsize=8.1,
               frameon=True, facecolor="white", edgecolor="#B8B8B8", framealpha=0.95,
               handlelength=2.0, borderpad=0.38)

    ax2.set_xlim(10 ** -2.5, 10 ** 2.5)
    ax2.set_ylim(-0.02, 1.26)
    ax2.set_yticks([0.00, 0.25, 0.50, 0.75, 1.00])
    ax2.set_xlabel(r"Dimensionless friction stiffness $X = \Delta x\, g n^2 / h^{4/3}$")
    ax2.set_ylabel("Partition weight / Stiffness factor")
    ax2.set_title("(b) Multi-Regime Modeling Bridge Across Stiffness $X$", pad=8, color="#1A3251")

    fig.savefig(OUT_DIR / "fig_design_regime_map.pdf", dpi=300, bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUT_DIR / "fig_design_regime_map.png", dpi=220, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"[plot] Saved polished fig_design_regime_map.pdf/.png in {OUT_DIR}")


if __name__ == "__main__":
    main()
