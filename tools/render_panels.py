"""Render manuscript figures from the current numerical run."""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import LogLocator, NullLocator

DATA = Path(__file__).resolve().parents[1] / "artifacts"
FIG_DIR = DATA / "manuscript" / "figures"
PREV_DIR = DATA / "manuscript" / "previews"
for folder in (FIG_DIR, PREV_DIR):
    folder.mkdir(parents=True, exist_ok=True)

D_MET = json.loads((DATA / "paper_metrics.json").read_bytes())
Z = np.load((DATA / "paper_experiments.npz"), allow_pickle=False)
REF_ELLIP = np.load((DATA / "ref_2d_ellip_200_v4.npz"), allow_pickle=False)

font_manager.findfont("STIXGeneral", fallback_to_default=False)

ink = "#000000"
blue = "#0000FF"
orange = "#FF0000"
teal = "#009900"
purple = "#8B00D4"
grey = "#333333"

mpl.rcdefaults()
mpl.rcParams.update({
    "font.family": "STIXGeneral",
    "font.size": 9.5,
    "mathtext.fontset": "stix",
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "axes.titleweight": "normal",
    "axes.titlepad": 8,
    "axes.spines.right": True,
    "axes.spines.top": True,
    "axes.edgecolor": ink,
    "axes.linewidth": 0.70,
    "axes.labelcolor": ink,
    "text.color": ink,
    "xtick.color": ink,
    "ytick.color": ink,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "xtick.major.size": 3,
    "ytick.major.size": 3,
    "xtick.major.width": 0.72,
    "ytick.major.width": 0.72,
    "legend.fontsize": 8.7,
    "legend.frameon": False,
    "legend.borderpad": 0.25,
    "legend.handlelength": 3.1,
    "lines.linewidth": 1.00,
    "lines.markersize": 3.5,
    "lines.dashed_pattern": [5, 3],
    "lines.dashdot_pattern": [6, 2, 1, 2],
    "hatch.linewidth": 0.35,
    "svg.fonttype": "none",
    "svg.hashsalt": "AP-SWE",
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
    "figure.dpi": 120,
    "axes.unicode_minus": True,
})

def pair(titles, h=70):
    fig, ax = plt.subplots(1, 2, figsize=(172 / 25.4, h / 25.4), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.055, h_pad=0.045, wspace=0.055)
    for i, a in enumerate(ax):
        a.set_title("(" + chr(97 + i) + ")  " + titles[i], loc="left")
        a.set_axisbelow(True)
        a.tick_params(which="both", direction="in", top=True, right=True, length=4)
        a.tick_params(which="minor", length=2)
    return fig, ax[0], ax[1]

def curve(a, x, y, color, ls, m, label, **kw):
    a.plot(x, y, linestyle=ls, color=color, marker=m, mfc="white", mew=0.82, label=label, **kw)

saved_list = []
def save(f, stem, check_bbox=True):
    f.canvas.draw()
    if check_bbox:
        renderer = f.canvas.get_renderer()
        for ax in f.axes:
            bb = ax.get_tightbbox(renderer)
            if bb.x0 < -2 or bb.y0 < -2 or bb.x1 > f.bbox.width + 2 or bb.y1 > f.bbox.height + 2:
                raise ValueError(f"{stem} overflow: {bb} vs {f.bbox}")
    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = PREV_DIR / f"{stem}.png"
    f.savefig(pdf_path, format="pdf", dpi=300, facecolor="white", metadata={"CreationDate": None})
    f.savefig(png_path, format="png", dpi=180, facecolor="white")
    plt.close(f)
    saved_list.append(stem)
    print(f"OK {stem}.pdf ({pdf_path.stat().st_size} bytes)")

# 1. M_contact
f, a, b = pair(["Relaxation fan at a wet face", "Contact damping at fixed velocity"], 73)
for spine in a.spines.values():
    spine.set_visible(False)
a.set_xticks([])
a.set_yticks([])
a.set(xlim=(-1.05, 1.05), ylim=(0.0, 1.0))
a.plot([-1.05, 1.035], [0.0, 0.0], c=ink, lw=0.85, solid_capstyle="projecting", clip_on=False)
a.plot([-1.05, -1.05], [0.0, 0.982], c=ink, lw=0.85, solid_capstyle="projecting", clip_on=False)
a.plot(1.035, 0.0, marker=">", ms=4.0, color=ink, clip_on=False)
a.plot(-1.05, 0.982, marker="^", ms=4.0, color=ink, clip_on=False)
a.text(-0.98, 0.94, r"$t$", va="center")
a.text(1.02, -0.055, r"$x$", ha="center", va="top", clip_on=False)
for u, c, t in [(-0.66, grey, r"$u_L-a$"), (0.15, blue, r"$u^*$"), (0.78, grey, r"$u_R+a$")]:
    a.plot([0.0, u], [0.0, 0.85], color=c, lw=1.10)
    a.text(u, 0.895, t, color=c, ha="center", va="bottom")
for u, t in [(-0.78, r"$L$"), (-0.20, r"$L^{**}$"), (0.34, r"$R^{**}$"), (0.87, r"$R$")]:
    a.text(u, 0.56, t, ha="center", va="center", fontsize=11)
a.set_xlabel(r"$\pi_R^*-\pi_L^*=2\bar h a(u^*-u_{\mathrm{Sul}}^*)$", labelpad=15)
h = np.geomspace(1e-4, 1, 201)
a0 = 4 * 0.5 + 3 * np.sqrt(9.81 * h)
ss = h ** (2 / 3)
for n, c, ls in [(0.05, teal, ":"), (0.5, blue, "-"), (2.5, orange, "--")]:
    th = 2 * ss / (ss + np.sqrt(ss ** 2 + 2 * 0.1 * 9.81 * n * n * 0.5 / a0))
    b.semilogx(h, th, ls, c=c, label=r"$n=" + str(n) + "$")
b.set(
    xlabel=r"Reconstructed depth $\bar h$ (m)",
    ylabel=r"Damping factor $\theta$",
    ylim=(-0.04, 1.38),
    yticks=[0, 0.25, 0.5, 0.75, 1],
)
b.legend(loc="upper left", ncols=2, columnspacing=1)
save(f, "M_contact", check_bbox=False)

# 2. F02_flux
d = D_MET["ap_sweep"]
f, a, b = pair(["Nonzero surface jump", "Level free surface"])
for ax in [a, b]:
    ax.set(xscale="log", yscale="log", xlabel=r"Scaling parameter $\varepsilon$", xlim=(6e-7, 0.17))
    ax.set_xticks(10.0 ** np.arange(-6, 0))
    ax.xaxis.set_minor_locator(NullLocator())
curve(a, d["eps"], d["flux_err_rus"], orange, "--", "s", "Rusanov")
curve(a, d["eps"], d["flux_err_ap"], blue, "-", "o", "HR1")
a.set_ylabel("Relative flux error")
a.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
a.legend(loc="lower right", bbox_to_anchor=(1.01, 0.01))
curve(b, d["eps"], d["flux_err_ap_degen"], blue, "-", "o", "HR1")
b.set_ylabel(r"$|F^h/\varepsilon|$  (m$^2$ s$^{-1}$)")
b.set_yticks([0.01, 0.03, 0.1, 0.3])
b.set_yticklabels(["0.01", "0.03", "0.10", "0.30"])
b.legend(loc="upper left")
save(f, "F02_flux")

# 3. F05_energy
d = D_MET["energy"]
f, a, b = pair(["Dry-bed dam break on a flat bed", "Submerged step without friction"])
for k, c, ls, m in [("hr1", teal, "--", "s"), ("hr2", blue, "-", "o")]:
    e = np.array(d["E_" + k])
    curve(a, d["times"], e / e[0], c, ls, m, k.upper(), markevery=2)
a.set(xlabel="Time (s)", ylabel=r"Sampled energy $E(t)/E(0)$", xticks=np.arange(0, 0.81, 0.2))
a.legend(loc="upper right")
curve(b, d["cfls"], np.array(d["step_rel_dE_n0_hr1"]) * 1e6, teal, "--", "s", "HR1")
curve(b, d["cfls"], np.array(d["step_rel_dE_n0_hr2"]) * 1e6, blue, "-", "o", "HR2")
b.set(xlabel="CFL number", ylabel=r"Max. positive $\Delta E/E(0)$  ($\times 10^{-6}$)", xticks=sorted(d["cfls"]), ylim=(-0.36, 7.1))
b.legend(loc="upper left")
save(f, "F05_energy")

# 4. F06_direction
d = D_MET["bench_2d"]
f, a, b = pair(["Diagonal profile on a rough slope", "Radial spreading at 1.5 m"])
x = Z["ap2d_X"][:, 0]
if not np.allclose(x, Z["ap2d_Y"][0, :]):
    raise ValueError("diagonal")
s = x * np.sqrt(2)
for k, label, c, ls, m in [("ref", "Reference", ink, "-", None), ("aniso", "Uncoupled", orange, "--", "s"), ("hr2", "Coupled", blue, "-", "o")]:
    h = Z["ap2d_h_" + k]
    if k != "ref":
        err = np.abs(h - Z["ap2d_h_ref"]).sum() / np.abs(Z["ap2d_h_ref"]).sum()
        if abs(err - d["err_2d_ap_" + k]) > 1e-12:
            raise ValueError("axis mismatch")
    curve(a, s, h.diagonal(), c, ls, m, label, markevery=(1 if k == "hr2" else 3, 9), zorder=1.8 if k == "ref" else 2, lw=1.00 if k == "ref" else 0.96)
a.set(xlabel=r"Distance along $x=y$ (m)", ylabel="Water depth (m)", xticks=[0, 3, 6, 9, 12], ylim=(0.045, 0.34))
a.legend(loc="upper right", ncols=1)
for k, label, c, ls, m in [("unc", "Uncoupled", orange, "--", "s"), ("iso", "Coupled", blue, "-", "o")]:
    curve(b, d["rot_grid_Ns"], 100 * np.array(d["rot_e_aniso_" + k]), c, ls, m, label)
b.set(xlabel=r"Cells per direction $N$", ylabel="Angular spread (%)", xticks=d["rot_grid_Ns"], ylim=(0, 9))
b.legend(loc="center right")
save(f, "F06_direction")

# 5. S07_mound
f, axes = plt.subplots(2, 2, figsize=(172 / 25.4, 128 / 25.4), layout="constrained")
f.get_layout_engine().set(w_pad=0.055, h_pad=0.04, wspace=0.045, hspace=0.045)
for j, (key, n) in enumerate([("005", "0.05"), ("250", "2.50")]):
    hr = Z["ellip_eta_" + key] - 1
    rr = REF_ELLIP["eta_" + key] - 1
    if abs(np.abs(hr - rr).sum() / np.abs(rr).sum() - d["ellip_err_" + key]) > 1e-12:
        raise ValueError("ellip reference")
    for i, field in enumerate((hr, rr)):
        a = axes[i, j]
        if field.shape != (100, 50) or np.max(abs(field)) * 1000 > 8:
            raise ValueError("map limits")
        img = a.pcolormesh(np.linspace(0, 2, 101), np.linspace(0, 1, 51), field.T * 1000,
                           shading="flat", vmin=-8, vmax=8, cmap="RdBu_r", edgecolors="none", antialiased=False)
        a.contour(Z["ellip_X"], Z["ellip_Y"], Z["ellip_b"], levels=[0.4], colors=[ink], linewidths=0.70, linestyles="dashed")
        label = "HR2" if i == 0 else "Reference"
        a.set_title("(" + chr(97 + i * 2 + j) + ")  " + label + r",  $n=" + n + "$", loc="left", pad=5)
        a.set(aspect="equal", xticks=[0, 0.5, 1, 1.5, 2], yticks=[0, 0.5, 1], xlabel=r"$x$ (m)", ylabel=r"$y$ (m)")
        for sp in a.spines.values():
            sp.set_visible(True)
cb = f.colorbar(img, ax=axes.ravel().tolist(), location="bottom", fraction=0.06, pad=0.04, aspect=42, shrink=0.72, ticks=[-8, -4, 0, 4, 8])
cb.set_label(r"Free-surface displacement $\eta-1\,\mathrm{m}$  (mm)")
cb.solids.set_rasterized(False)
save(f, "S07_mound")

# 6. R_weights
f, a, b = pair(["Wet cells and an exposed bed", "Uniform wet stencil"])
x = Z["prof_lake_at_rest_x"]
bed = Z["prof_lake_at_rest_b"]
h = Z["prof_lake_at_rest_h0"]
a.fill_between(x, 0, bed, hatch="////", edgecolor="#555555", linewidth=0.0, facecolor="#EEEEEE")
a.fill_between(x, bed, bed + h, color="#F1F6FF")
a.plot(x, bed, color="#111111")
a.plot(x, np.where(h > 0, bed + h, np.nan), color=blue)
a.text(0.6, 0.48, "Water", color=ink)
a.annotate("Dry crest", xy=(x[np.argmax(bed)], bed.max()), xytext=(3.5, 1.39), arrowprops={"arrowstyle": "->", "lw": 0.8})
a.set(xlim=(0, 10), ylim=(0, 1.55), xlabel=r"$x$ (m)", ylabel="Elevation (m)")
xx = np.logspace(-2, 2, 300)
ga = 1 / (1 + xx ** 2)
b.set_xscale("log")
for w, c, ls, t in [(ga, grey, ":", "Slope"), (ga ** 2, teal, "--", "Cell drag"), (1 - ga ** 2, blue, "-", "Face drag")]:
    b.plot(xx, w, c=c, ls=ls, label=t)
b.set(xlabel=r"Stiffness $X$", ylabel="Weight", ylim=(-0.05, 1.45), xlim=(0.01, 100))
b.legend(loc="upper left", ncols=2, columnspacing=1)
save(f, "R_weights")

# 7. F02_refine
f, a, b = pair(["Smooth periodic wave", "High-friction refinement"])
cv = D_MET["convergence"]
cn = D_MET["convergence_high_n"]
for k, c, ls, m, t in [("hr1", teal, "--", "s", "HR1 depth"), ("hr2", blue, "-", "o", "HR2 depth"), ("hr2_q", orange, ":", "^", "HR2 discharge")]:
    curve(a, cv["N"], cv[k], c, ls, m, t)
a.set(xscale="log", yscale="log", ylabel=r"Relative $L^1$ error", ylim=(5e-8, 0.5))
a.legend(loc="upper right", ncols=2, columnspacing=0.9)
for n, c, m in [("0.20", blue, "o"), ("0.50", orange, "s")]:
    for k, ls, t in [("hr2_h", "-", "HR2"), ("nopart_h", "--", "No part.")]:
        curve(b, cn["N"][1:], cn["cases"][n]["rates_" + k], c, ls, m, t + ", " + n)
b.set(xscale="log", ylabel="Local order in depth", ylim=(0.55, 4.22))
b.legend(loc="upper left", ncols=2, columnspacing=0.75)
for ax, N in [(a, cv["N"]), (b, cn["N"][1:])]:
    ax.set_xticks(N, labels=N)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"Grid cells $N$")
save(f, "F02_refine")

# Shared styles for profiles & work-precision
styles = [
    ("rus", orange, "--", "s", "Rusanov"),
    ("aphll", purple, (0, (6, 2, 1, 2, 1, 2)), "D", "Local AP-HLL"),
    ("mhll", teal, (0, (1, 1.6)), "^", "MUSCL-HLL"),
    ("hr2", blue, "-.", "o", "HR2"),
]

def prof(ax, stem, scale=1, reference="ref", start=False):
    x = Z[stem + "_x"]
    ax.plot(x, Z[stem + "_h_" + reference] * scale, c=ink, lw=1.00, label=("Limit solution" if reference == "exact" else "Reference"))
    if start:
        ax.plot(x, Z[stem + "_h0"] * scale, c=grey, ls=":", label="Initial")
    for k, c, ls, m, t in styles:
        curve(ax, x, Z[stem + "_h_" + k] * scale, c, ls, None, t, lw=0.92)
    ax.set(xlabel=r"$x$ (m)", ylabel="Water depth (" + ("cm" if scale == 100 else "m") + ")")

def legend(f, a, cols=3):
    f.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=cols, columnspacing=1.1)

# 8. F02_front
f, a, b = pair(["Coarse-grid sweep", "Moving front in the diffusion limit"], 87)
d = D_MET["ap_sweep"]
for k, c, ls, m, t in styles:
    curve(a, d["n_vals"], d["pde_err_" + k], c, ls, m, t)
a.set(xscale="log", yscale="log", xlabel=r"Manning $n$ (s m$^{-1/3}$)", ylabel=r"Relative depth error ($L^1$)")
a.set_xticks(d["n_vals"], labels=d["n_vals"])
a.xaxis.set_minor_locator(NullLocator())
prof(b, "bb", reference="exact", start=True)
handles, labels = a.get_legend_handles_labels()
f.legend(b.lines[:2] + handles, [l.get_label() for l in b.lines[:2]] + labels, loc="outside lower center", ncols=3)
save(f, "F02_front")

# 9. F03_lakes
f, a, b = pair(["Lake at rest with an exposed island", "Oscillation in a parabolic basin"], 80)
for ax, name in [(a, "lake_at_rest"), (b, "thacker_bowl")]:
    k = "prof_" + name + "_"
    x = Z[k + "x"]
    bed = Z[k + "b"]
    h = Z[k + "h_hr2"]
    r = Z[k + "h_ref"]
    ax.fill_between(x, 0, bed, label="Bed", hatch="////", edgecolor="#555555", linewidth=0.0, facecolor="#EEEEEE")
    ax.fill_between(x, bed, bed + h, color="#F1F6FF")
    ax.plot(x, bed, color="#111111")
    ax.plot(x, np.where(r > 0, r + bed, np.nan), c=ink, label="Exact surface")
    ax.plot(x, np.where(h > 0, h + bed, np.nan), "o", mec=blue, mfc="white", markevery=4, label="HR2 surface")
    ax.set(xlabel=r"$x$ (m)", ylabel="Elevation (m)", ylim=(0, None), xlim=(x.min(), x.max()))
legend(f, a)
save(f, "F03_lakes")

# 10. F03_profiles
f, a, b = pair(["Dry-bed dam break at 0.8 s", "Rough slope at 8 s"], 83)
prof(a, "prof_dambreak_dry")
prof(b, "prof_ap_diffusive")
legend(f, a, 5)
save(f, "F03_profiles")

# 11. S04_sheets
f, a, b = pair(["Thin sheet at 120 s", "Initially dry slope at 6 s"], 84)
prof(a, "sheet1d", 100)
prof(b, "joint1d")
legend(f, a, 5)
save(f, "S04_sheets")

# 12. S04_rays
f, a, b = pair(["Coupled drag on a dry bed", "Uncoupled drag on a dry bed"], 76)
for ax, method in [(a, "iso"), (b, "unc")]:
    for angle, c, ls, m in [("0", blue, "-", "o"), ("30", orange, "--", "^"), ("45", teal, ":", "s")]:
        curve(ax, Z["joint2d_r"], Z["joint2d_" + method + "_" + angle], c, ls, m, angle + "°", markevery=(int(angle) // 10, 7))
    ax.set(xlabel="Radius (m)", ylabel="Water depth (m)", ylim=(-0.01, 0.32))
    ax.legend(loc="upper right")
save(f, "S04_rays")

# 13. F05_work
f, a, b = pair(["Flat bed with sharp wave speeds", "Work on a rough slope at 4 s"], 78)
e = D_MET["energy"]["flat_ec_audit"]
gams = np.array(e["h05_gammas"])
if len(gams) != e["h05_ec_activations"]:
    raise ValueError("activation count")
a.scatter(np.arange(1, len(gams) + 1), 1e4 * (1 - gams), s=14, edgecolor=blue, facecolor="none")
a.set(xlabel="Activation index", ylabel=r"Low-order weight ($\times 10^{-4}$)", ylim=(0, 5.5))
w = D_MET["work_precision"]["stiff"]
for k, c, ls, m, t in styles + [("hr1", ink, "-", "v", "HR1")]:
    curve(b, w[k]["flux_evals"], w[k]["err"], c, ls, m or {"rus": "s", "aphll": "D", "mhll": "^"}[k], t)
b.set(xscale="log", yscale="log", xlabel="Interface flux evaluations", ylabel=r"Relative depth error ($L^1$)")
legend(f, b, 5)
save(f, "F05_work")

def field(a, k, fld, limit):
    X, Y = Z[k + "_X"], Z[k + "_Y"]
    if fld.shape != X.shape or not np.allclose(X, X[:, 0, None]) or not np.allclose(Y, Y[None, 0, :]) or fld.max() > limit or fld.min() < -1e-14:
        raise ValueError(k)
    a.grid(False)
    img = a.pcolormesh(X, Y, fld, cmap="viridis", vmin=0, vmax=limit, shading="nearest", edgecolors="none", antialiased=False)
    a.set(aspect="equal", xlabel=r"$x$ (m)", ylabel=r"$y$ (m)")
    if k in ("dam2d", "vc"):
        cx = a.figure.add_axes([0.085 if k == "dam2d" else 0.58, 0.105, 0.39, 0.038])
        cb = a.figure.colorbar(img, cax=cx, orientation="horizontal", ticks=[0, 0.1, 0.2, 0.3, 0.4] if k == "dam2d" else [0, 0.02, 0.04, 0.06])
    else:
        cb = a.figure.colorbar(img, ax=a, location="bottom", fraction=0.07, shrink=0.86, pad=0.025, aspect=28)
    cb.set_label("Water depth (m)")
    cb.solids.set_rasterized(False)
    return X, Y

# 14. F06_field
f, a, b = pair(["Rough slope at 3 s", "Wet-bed angular envelope"], 94)
X, Y = field(a, "ap2d", Z["ap2d_h_hr2"], 0.26)
a.contour(X, Y, Z["ap2d_b"] + 0.035 * (X + Y), levels=[0.06], colors="white", linestyles="--", linewidths=0.95)
for k, c, ls, t in [("unc", orange, "--", "Uncoupled"), ("iso", blue, "-", "Coupled")]:
    x = Z["rot_r"]
    low = Z["rot_" + k + "_lo"]
    high = Z["rot_" + k + "_hi"]
    b.fill_between(x, low, high, color=c, alpha=0.19)
    b.plot(x, low, c=c, ls=ls, lw=1.05, label=t)
    b.plot(x, high, c=c, ls=ls, lw=1.05)
b.set(xlabel="Radius (m)", ylabel="Water depth (m)", ylim=(0.07, 0.33))
b.legend(loc="upper right")
save(f, "F06_field")

# 15. S07_fields
f, a, b = pair(["Island at 0.65 s", "V-shaped basin at 60 s"], 105)
f.set_layout_engine("none")
a.set_position([0.085, 0.255, 0.39, 0.64])
b.set_position([0.58, 0.255, 0.39, 0.64])
for ax, k, key, lim, levels in [(a, "dam2d", "h", 0.42, [0.4]), (b, "vc", "h_hr2", 0.07, [4, 8, 12])]:
    X, Y = field(ax, k, Z[k + "_" + key], lim)
    ax.contour(X, Y, Z[k + "_b"], levels=levels, colors="white", linestyles="--", linewidths=0.8)
save(f, "S07_fields")

# 16. S04_field
f, a, b = pair(["Island energy samples", "Dry-bed spreading at 2.5 s"], 94)
e = D_MET["bench_2d"]
curve(a, e["dam2d_times"], np.array(e["dam2d_E"]) / e["dam2d_E"][0], blue, "-", "o", "HR2")
a.set(xlabel="Time (s)", ylabel=r"Sampled energy $E(t)/E(0)$")
X, Y = field(b, "joint2d", Z["joint2d_h_iso"], 0.31)
for ang in [0, 30, 45]:
    theta = np.deg2rad(ang)
    b.plot([5, 5 + 2.8 * np.cos(theta)], [5, 5 + 2.8 * np.sin(theta)], color="white", lw=1)
save(f, "S04_field")

assert len(saved_list) == 16, saved_list
print(f"ALL {len(saved_list)} FIGURES REGENERATED SUCCESSFULLY.")
