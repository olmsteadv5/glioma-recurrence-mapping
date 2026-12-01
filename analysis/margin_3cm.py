#!/home/vilem/Projects/brats-upenn-gbm/.venv/bin/python
# explainer: recurrence caught by uniform margins out to 3 cm, grown from the enhancing tumor as in the EORTC/Stupp trial and from the NRG volumes for comparison

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import measure
from geometry import distance, ml_per_voxel
from paths import COHORTS, results_dir

# decision: EORTC 26981 grows from enhancing tumor, a post-op scan's cavity counts with it, NRG grows its two phases from the whole abnormality and the core
SOURCES = {"enhancing": (3, 4), "core": (1, 3, 4), "whole": (1, 2, 3, 4)}
TARGETS = {"ET": (3,), "WT": (1, 2, 3)}
MARGINS = tuple(range(31))
SHOWN = (20, 25, 30)
LEE = ((0.95, "central"), (0.80, "in-field"), (0.20, "marginal"), (0.0, "distant"))


def pattern(share):
    return next(name for floor, name in LEE if share >= floor or floor == 0.0)


def one(first, later, cohort):
    pre, image = measure._seg(first, "native")
    now, _ = measure._seg(later, "native")
    brain = measure._brain(first, "native")
    ml = ml_per_voxel(image)
    rows = []
    for source, labels in SOURCES.items():
        seed = np.isin(pre, labels)
        fallback = not seed.any()
        if fallback:
            # explainer: no enhancement on the scan, the whole abnormality stands in and the row says so
            seed = pre > 0
        far = distance(seed, image)
        inside = np.sort(far[brain | seed])
        for target, values in TARGETS.items():
            recurrence = np.isin(now, values)
            if recurrence.sum() < 10:
                continue
            # decision: outside the brain counts as never reached, as in every earlier capture curve
            reach = np.sort(np.where(brain[recurrence] | seed[recurrence], far[recurrence], np.inf))
            for mm in MARGINS:
                share = float(np.searchsorted(reach, mm, side="right") / reach.size)
                rows.append({"patient": first[-8:-3], "cohort": cohort, "grown_from": source,
                             "no_enhancing_fallback": fallback, "recurrence": target, "margin_mm": mm,
                             "pct_captured": round(100 * share, 1),
                             "volume_ml": round(float(np.searchsorted(inside, mm, side="right")) * ml, 1),
                             "pattern": pattern(share)})
    measure.forget()
    return rows


def main():
    rows = []
    for cohort in COHORTS.values():
        for first, later in measure.pairs("native", cohorts=(cohort,)):
            rows += one(first, later, cohort)
            print(cohort, first[-8:-3], flush=True)
    out = results_dir("native") / "margin_3cm_curves.csv"
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = []
    keys = sorted({(r["cohort"], r["grown_from"], r["recurrence"]) for r in rows},
                  key=lambda k: (list(COHORTS.values()).index(k[0]), list(SOURCES).index(k[1]), k[2]))
    for cohort, source, target in keys:
        for mm in SHOWN:
            mine = [r for r in rows if (r["cohort"], r["grown_from"], r["recurrence"], r["margin_mm"]) == (cohort, source, target, mm)]
            pct = np.array([r["pct_captured"] for r in mine])
            counts = {name: sum(r["pattern"] == name for r in mine) for _, name in LEE}
            summary.append({"cohort": cohort, "grown_from": source, "recurrence": target, "margin_mm": mm, "n": len(mine),
                            "fallback_n": sum(r["no_enhancing_fallback"] for r in mine),
                            "median_pct": round(float(np.median(pct)), 1), "mean_pct": round(float(pct.mean()), 1),
                            "fully_caught_n": int((pct >= 100).sum()),
                            **{f"{k}_n": v for k, v in counts.items()},
                            "median_volume_ml": round(float(np.median([r["volume_ml"] for r in mine])), 1)})
    with open(results_dir("native") / "margin_3cm_summary.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for s in summary:
        print(" ".join(f"{v}" for v in s.values()))


if __name__ == "__main__":
    main()
