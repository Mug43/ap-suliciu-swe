"""Render manuscript figures from the current numerical run."""
import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt, font_manager
from matplotlib.ticker import NullLocator

DATA = Path(__file__).resolve().parents[1] / "artifacts"
FIG_DIR = DATA / "manuscript" / "figures"
PREV_DIR = DATA / "manuscript" / "previews"
for folder in (FIG_DIR, PREV_DIR):
    folder.mkdir(parents=True, exist_ok=True)

D_MET = json.loads((DATA / "paper_metrics.json").read_bytes())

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

def single(title, w=102, h=68):
    fig, ax = plt.subplots(figsize=(w / 25.4, h / 25.4), layout="constrained")
    ax.set_title(title, loc="left")
    ax.set_axisbelow(True)
    ax.tick_params(which="both", direction="in", top=True, right=True, length=4)
    ax.tick_params(which="minor", length=2)
    return fig, ax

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
def save(f, stem):
    f.canvas.draw()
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

styles = [
    ("rus", orange, "--", "s", "Rusanov"),
    ("aphll", purple, (0, (6, 2, 1, 2, 1, 2)), "D", "Local AP-HLL"),
    ("mhll", teal, (0, (1, 1.6)), "^", "MUSCL-HLL"),
    ("hr2", blue, "-.", "o", "HR2"),
]

# 1. R_weights.pdf (single panel — redundant lake-at-rest panel removed)
f, a = single("Stiffness weights on a uniform wet stencil", w=102, h=68)
xx = np.logspace(-2, 2, 300)
ga = 1 / (1 + xx ** 2)
a.set_xscale("log")
for w_arr, c, ls, t in [(ga, grey, ":", "Slope"), (ga ** 2, teal, "--", "Cell drag"), (1 - ga ** 2, blue, "-", "Face drag")]:
    a.plot(xx, w_arr, c=c, ls=ls, label=t)
a.set(xlabel=r"Stiffness $X$", ylabel="Weight", ylim=(-0.05, 1.38), xlim=(0.01, 100))
a.legend(loc="upper left", ncols=2, columnspacing=1)
save(f, "R_weights")

# 2. F05_work.pdf (single panel — orphan panel (a) moved to ESM S05_sharp_ec.pdf)
f, a = single("Work on a rough slope at 4 s", w=112, h=78)
w_dat = D_MET["work_precision"]["stiff"]
for k, c, ls, m, t in styles + [("hr1", ink, "-", "v", "HR1")]:
    curve(a, w_dat[k]["flux_evals"], w_dat[k]["err"], c, ls, m, t)
a.set(xscale="log", yscale="log", xlabel="Interface flux evaluations", ylabel=r"Relative depth error ($L^1$)")
f.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=3, columnspacing=1.1)
save(f, "F05_work")

# 3. S05_sharp_ec.pdf (NEW ESM Fig S6 — moved from old Fig 10(a))
f, a = single("Flat bed with sharp wave speeds", w=102, h=66)
e = D_MET["energy"]["flat_ec_audit"]
gams = np.array(e["h05_gammas"])
if len(gams) != e["h05_ec_activations"]:
    raise ValueError("activation count")
a.scatter(np.arange(1, len(gams) + 1), 1e4 * (1 - gams), s=14, edgecolor=blue, facecolor="none")
a.set(xlabel="Activation index", ylabel=r"Low-order weight ($\times 10^{-4}$)", ylim=(0, 5.5))
save(f, "S05_sharp_ec")

# 4. F02_refine.pdf (unified "No part." -> "Unpart.")
f, a, b = pair(["Smooth periodic wave", "High-friction refinement"])
cv = D_MET["convergence"]
cn = D_MET["convergence_high_n"]
for k, c, ls, m, t in [("hr1", teal, "--", "s", "HR1 depth"), ("hr2", blue, "-", "o", "HR2 depth"), ("hr2_q", orange, ":", "^", "HR2 discharge")]:
    curve(a, cv["N"], cv[k], c, ls, m, t)
a.set(xscale="log", yscale="log", ylabel=r"Relative $L^1$ error", ylim=(5e-8, 0.5))
a.legend(loc="upper right", ncols=2, columnspacing=0.9)
for n, c, m in [("0.20", blue, "o"), ("0.50", orange, "s")]:
    for k, ls, t in [("hr2_h", "-", "HR2"), ("nopart_h", "--", "Unpart.")]:
        curve(b, cn["N"][1:], cn["cases"][n]["rates_" + k], c, ls, m, t + ", " + n)
b.set(xscale="log", ylabel="Local order in depth", ylim=(0.55, 4.22))
b.legend(loc="upper left", ncols=2, columnspacing=0.75)
for ax, N in [(a, cv["N"]), (b, cn["N"][1:])]:
    ax.set_xticks(N, labels=N)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel(r"Grid cells $N$")
save(f, "F02_refine")

assert len(saved_list) == 4, saved_list
print("ALL 4 STEP 2 FIGURES REGENERATED SUCCESSFULLY.")
