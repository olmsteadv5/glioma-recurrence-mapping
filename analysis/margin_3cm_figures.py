#!/home/vilem/Projects/brats-upenn-gbm/.venv/bin/python
# explainer: two charts for the 3 cm margin question, how many patients a margin covers and what it costs in brain

import csv
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from paths import results_dir

COHORTS = {"UPenn": "#0072B2", "TUM": "#009E73", "RHUH pre-op": "#E69F00", "RHUH post-op": "#D55E00",
           "LUMIERE": "#CC79A7"}
INK, SOFT, FAINT, RULE = "#1f2328", "#5c636b", "#8a9199", "#e3e6e9"
# decision: a patient counts as covered when 95% of their recurrence is inside, the Lee central cutoff
COVERED = 95.0

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": SOFT, "axes.labelcolor": SOFT, "xtick.color": SOFT, "ytick.color": SOFT,
                     "axes.titlesize": 10, "axes.titlecolor": INK, "axes.titlelocation": "left",
                     "savefig.dpi": 300, "savefig.bbox": "tight", "svg.fonttype": "none"})


def load():
    with open(results_dir("native") / "margin_3cm_curves.csv") as fh:
        rows = list(csv.DictReader(fh))
    covered, volume, n = defaultdict(list), defaultdict(list), defaultdict(set)
    for r in rows:
        key = (r["cohort"], r["grown_from"], r["recurrence"], int(r["margin_mm"]))
        covered[key].append(float(r["pct_captured"]) >= COVERED)
        volume[key].append(float(r["volume_ml"]))
        n[(r["cohort"], r["recurrence"])].add(r["patient"])
    share = {k: 100 * np.mean(v) for k, v in covered.items()}
    ml = {k: float(np.median(v)) for k, v in volume.items()}
    return share, ml, {k: len(v) for k, v in n.items()}


def coverage_chart(share, n, out):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    margins = np.arange(31)
    for ax, (code, title) in zip(axes, (("ET", "Enhancing recurrence"), ("WT", "FLAIR recurrence (whole abnormality)"))):
        for mm, label in ((20, "2 cm"), (30, "3 cm")):
            ax.axvline(mm, color=FAINT, lw=0.8, ls="--", zorder=0)
            ax.text(mm, 103, label, color=SOFT, ha="center", va="bottom", fontsize=8)
        ends = []
        for cohort, color in COHORTS.items():
            y = [share.get((cohort, "enhancing", code, m), np.nan) for m in margins]
            ax.plot(margins, y, color=color, lw=2, clip_on=False)
            ends.append([y[-1], cohort, color])
        # explainer: nudge end labels apart so they don't stack
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + 6)
        for y, cohort, color in ends:
            ax.text(31, y, f"{cohort} ({n[(cohort, code)]})", color=color, va="center", fontsize=8)
        ax.set_xlim(0, 30)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.set_title(title, pad=16)
        ax.set_xlabel("Margin around the enhancing tumor (mm)")
        ax.grid(axis="y", color=RULE, lw=0.6)
    axes[0].set_ylabel("Patients with at least 95%\nof their recurrence inside")
    fig.subplots_adjust(wspace=0.55)
    fig.suptitle("Each line shows the share of patients with at least 95% of their recurrence inside the margin",
                 x=0.0, y=1.08, ha="left", color=INK, fontsize=10)
    fig.text(0.0, -0.06, "Margin grown from enhancing tumor plus resection cavity, as in EORTC 26981. "
             "Each line is one cohort. Number of patients in brackets.", color=FAINT, fontsize=7.5)
    for ext in ("png", "svg"):
        fig.savefig(out / f"margin_3cm_coverage.{ext}")
    plt.close(fig)


def cost_chart(share, ml, out):
    fig, axes = plt.subplots(1, 5, figsize=(12, 3.2), sharey=True, sharex=True)
    for ax, (cohort, color) in zip(axes, COHORTS.items()):
        for source, style, name in (("enhancing", "-", "from enhancing"), ("whole", ":", "from FLAIR")):
            x = [ml[(cohort, source, "WT", m)] for m in range(31)]
            y = [share[(cohort, source, "WT", m)] for m in range(31)]
            ax.plot(x, y, color=color if source == "enhancing" else SOFT, lw=2 if source == "enhancing" else 1.4, ls=style)
        marks = (("enhancing", 20, "2 cm", color), ("enhancing", 30, "3 cm", color), ("whole", 20, "US 46 Gy", SOFT))
        for source, mm, label, c in marks:
            x, y = ml[(cohort, source, "WT", mm)], share[(cohort, source, "WT", mm)]
            ax.plot(x, y, "o", ms=6, mfc="white", mec=c, mew=1.6, zorder=3)
            # explainer: 2 cm sits where the two lines cross, so its label goes up and left, clear of both
            offset, align = {"2 cm": ((-6, 6), "right"), "3 cm": ((7, -3), "left"), "US 46 Gy": ((7, -12), "left")}[label]
            ax.annotate(label, (x, y), xytext=offset, textcoords="offset points", color=c, fontsize=7.5, ha=align,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none"))
        ax.set_title(cohort, color=color)
        ax.set_ylim(0, 100)
        ax.set_xlim(0, 700)
        ax.yaxis.set_major_formatter(PercentFormatter())
        ax.grid(axis="y", color=RULE, lw=0.6)
        ax.set_xlabel("Treated brain (mL, median)")
    axes[0].set_ylabel("Patients with at least 95% of\nFLAIR recurrence inside")
    fig.suptitle("Every line and circle shows the share of patients with at least 95% of their FLAIR recurrence inside the margin",
                 x=0.0, y=1.1, ha="left", color=INK, fontsize=10)
    fig.text(0.0, -0.08, "Solid line: margin grown from the enhancing tumor (EORTC style), 0 to 30 mm. Coloured circles: that margin at 2 cm and 3 cm.\n"
             "Dotted grey line: margin grown from the whole FLAIR abnormality, 0 to 30 mm. Grey circle: that margin at 2 cm, the US NRG 46 Gy plan.",
             color=SOFT, fontsize=7.5, va="top", linespacing=1.5)
    for ext in ("png", "svg"):
        fig.savefig(out / f"margin_3cm_cost.{ext}")
    plt.close(fig)


def main():
    share, ml, n = load()
    out = results_dir("native", "figures") / "margin_3cm"
    out.mkdir(parents=True, exist_ok=True)
    coverage_chart(share, n, out)
    cost_chart(share, ml, out)
    print(out)


if __name__ == "__main__":
    main()
