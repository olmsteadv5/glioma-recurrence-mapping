#!/home/vilem/Projects/brats-upenn-gbm/.venv/bin/python
# explainer: does pre-op edema or the later recurrence follow tissue type, each test against a null that shares its image

import csv
import subprocess
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
from scipy import ndimage
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis import measure
from paths import THREADS, anatomy, out_dir, pair_cache, pair_dir, results_dir, stripped_dir

# explainer: SynthSeg labels grouped into tissue classes
WM, CORTEX, DEEP, FLUID, OTHER = 1, 2, 3, 4, 5
GROUPS = {WM: (2, 41, 7, 46), DEEP: (10, 49, 11, 50, 12, 51, 13, 52, 26, 58, 28, 60),
          FLUID: (4, 43, 5, 44, 14, 15, 24), CORTEX: (3, 42, 8, 47, 17, 53, 18, 54)}
CLASS_NAMES = {WM: "white matter", CORTEX: "cortex", DEEP: "deep gray"}
VENTRICLE = (4, 43, 5, 44)
# decision: shells by distance from the pre-op tumor, so every comparison is made at the same distance
SHELLS = ((0, 5), (5, 10), (10, 20), (20, 40))
# decision: 8 and 12 mm along each axis, far enough to leave the edge, near enough to stay in similar brain
SHIFTS = [s * np.eye(3, dtype=int)[a] * d for a in range(3) for s in (1, -1) for d in (8, 12)]
NEAR_MM = 1.0
CONTACT_MM = 2.0
MIN_ML = 1.0


def classes(labels):
    out = np.full(labels.shape, OTHER, np.int8)
    out[labels == 0] = 0
    for k, values in GROUPS.items():
        out[np.isin(labels, values)] = k
    out[(labels >= 1000) & (labels < 3000)] = CORTEX
    return out


def load(path):
    return np.asarray(nib.load(path).dataobj).astype(np.int32)


def preop_tissue_on_later(first, later):
    # decision: the same moved copy the viewer draws, robust SynthSeg of the pre-op scan through the pair's rigid fit
    dest = pair_cache(later) / "first_SEG_in_later.nii.gz"
    source = out_dir(first) / "tissue_robust.nii.gz"
    rigid = pair_dir(later) / "rigid_first_to_later.mat"
    if not dest.exists() or dest.stat().st_mtime < max(source.stat().st_mtime, rigid.stat().st_mtime):
        subprocess.run(["greedy", "-d", "3", "-rf", str(anatomy(stripped_dir(later), later)), "-ri", "LABEL", "0.2vox",
                        "-rm", str(source), str(dest), "-r", str(rigid), "-threads", THREADS],
                       capture_output=True, check=True)
    return load(dest)


def mirror(volume, brain):
    # explainer: flip left to right about the middle of the brain's extent, axis 0 is left-right on these grids
    xs = np.flatnonzero(brain.any(axis=(1, 2)))
    centre = xs.min() + xs.max()
    out = np.zeros_like(volume)
    src = centre - np.arange(volume.shape[0])
    ok = (src >= 0) & (src < volume.shape[0])
    out[ok] = volume[src[ok]]
    return out


def boundary(tissue):
    # explainer: white matter voxels touching gray, and gray touching white matter
    wm = tissue == WM
    gray = (tissue == CORTEX) | (tissue == DEEP)
    return (wm & ndimage.binary_dilation(gray)) | (gray & ndimage.binary_dilation(wm))


def near_share(points, near):
    return float(near[tuple(points)].mean()) if points.shape[1] else np.nan


def inside(points, shape):
    ok = np.all((points >= 0) & (points < np.array(shape)[:, None]), axis=0)
    return points[:, ok]


def edge_tests(edema_edge, tissue, brain, wt):
    # explainer: share of the edema edge within 1 mm of a white-gray boundary, against the same edge moved or mirrored
    near = ndimage.distance_transform_edt(~boundary(tissue)) <= NEAR_MM
    usable = brain & ~wt
    points = np.array(np.nonzero(edema_edge))
    real = near_share(points, near)
    shifted = []
    for shift in SHIFTS:
        p = inside(points + shift[:, None], wt.shape)
        p = p[:, usable[tuple(p)]]
        if p.shape[1] > 0.5 * points.shape[1]:
            shifted.append(near_share(p, near))
    xs = np.flatnonzero(brain.any(axis=(1, 2)))
    m = points.copy()
    m[0] = xs.min() + xs.max() - m[0]
    m = inside(m, wt.shape)
    m = m[:, usable[tuple(m)]]
    return real, float(np.mean(shifted)) if shifted else np.nan, near_share(m, near)


def edema_by_class(tissue, edema, zone):
    # explainer: of each tissue class inside the zone, the share that is edema
    return {k: float(edema[zone & (tissue == k)].mean()) if (zone & (tissue == k)).sum() > 50 else np.nan
            for k in CLASS_NAMES}


def enrichment(found, tissue, far, pool, k):
    # explainer: observed class k voxels among the found ones, over what the same distances would give by chance
    observed = expected = 0.0
    for lo, hi in SHELLS:
        shell = pool & (far > lo) & (far <= hi)
        n = int((found & shell).sum())
        if n == 0 or not shell.any():
            continue
        observed += float(((tissue == k) & found & shell).sum())
        expected += n * float((tissue[shell] == k).mean())
    return observed / expected if expected > 0 else np.nan


def one(first, later):
    row = {"patient": first[-8:-3], "pathology": measure.pathology(first)}

    # explainer: tests 1 to 3 and 7 on the pre-op scan's own grid, its own BraTS labels and its own robust SynthSeg
    seg1 = load(out_dir(first) / "seg.nii.gz")
    t1 = classes(load(out_dir(first) / "tissue_robust.nii.gz"))
    core1, wt1, edema1 = np.isin(seg1, (1, 3)), seg1 > 0, seg1 == 2
    brain1 = (t1 > 0) | wt1
    edge = edema1 & ~ndimage.binary_erosion(wt1) & brain1
    if edge.sum() > 100:
        own = edge_tests(edge, t1, brain1, wt1)
        # decision: second boundary map from the healthy hemisphere flipped over, it never saw the edema
        flipped = mirror(t1, brain1)
        flipped[mirror(wt1.astype(np.int8), brain1) > 0] = 0
        flip = edge_tests(edge, flipped, brain1 & (flipped > 0), wt1)
        row.update({"T1 edge near boundary": own[0], "T1 shifted edge": own[1], "T1 mirrored edge": own[2],
                    "T1b edge near flipped boundary": flip[0], "T1b shifted edge": flip[1]})

    from_core = ndimage.distance_transform_edt(~core1) if core1.any() else ndimage.distance_transform_edt(~wt1)
    reach_edema = float(np.percentile(from_core[edema1], 95)) if edema1.any() else 0.0
    zone = brain1 & ~core1 & (from_core <= max(reach_edema, 5.0))
    flipped = mirror(t1, brain1)
    clean_flip = zone & (mirror(wt1.astype(np.int8), brain1) == 0)
    for source, tissue, z in (("own", t1, zone), ("flipped", flipped, clean_flip)):
        for k, share in edema_by_class(tissue, edema1, z).items():
            row[f"T2 {source} edema share of {CLASS_NAMES[k]}"] = share

    # decision: only labels outside the tumor count, SynthSeg's guesses inside it would make every tumor touch something
    ventricle = np.isin(load(out_dir(first) / "tissue_robust.nii.gz"), VENTRICLE) & ~wt1
    near_vent = ndimage.distance_transform_edt(~ventricle) <= CONTACT_MM
    near_ctx = ndimage.distance_transform_edt(~((t1 == CORTEX) & ~wt1)) <= CONTACT_MM
    row.update({"T7 core touches ventricle": bool((core1 & near_vent).any()),
                "T7 core touches cortex": bool((core1 & near_ctx).any()),
                "T8 edema to core ratio": float(edema1.sum() / max(core1.sum(), 1)),
                "T8 edema reach mm": reach_edema})

    # explainer: tests 4 to 6 and outcomes on the follow-up grid, pre-op labels and tissue moved by the same rigid fit
    seg2 = load(out_dir(later) / "seg.nii.gz")
    pre = load(pair_dir(later) / "first_seg_in_later.nii.gz")
    pre_t = classes(preop_tissue_on_later(first, later))
    own_t = classes(load(out_dir(later) / "tissue_robust.nii.gz"))
    brain2 = load(out_dir(later) / "brainmask.nii.gz") > 0
    pre_core, pre_wt, pre_edema = np.isin(pre, (1, 3)), pre > 0, pre == 2
    rec = np.isin(seg2, (1, 2, 3))
    new = rec & ~pre_wt & brain2 & (pre_t > 0)
    far_wt = ndimage.distance_transform_edt(~pre_wt)
    pool = brain2 & ~pre_wt & (pre_t > 0)
    row["new recurrence ml"] = float(new.sum()) / 1000
    if new.sum() / 1000 >= MIN_ML:
        for k in CLASS_NAMES:
            row[f"T4 pre-op tissue {CLASS_NAMES[k]} enrichment"] = enrichment(new, pre_t, far_wt, pool, k)
            row[f"T4 follow-up tissue {CLASS_NAMES[k]} enrichment"] = enrichment(new, own_t, far_wt, pool & (own_t > 0), k)
        for part, labels in (("edema", (2,)), ("core", (1, 3))):
            piece = np.isin(seg2, labels) & new
            if piece.sum() / 1000 >= MIN_ML:
                row[f"T4 {part} white matter enrichment"] = enrichment(piece, pre_t, far_wt, pool, WM)

    # explainer: at the same distance from the pre-op core, is a voxel inside pre-op edema more likely to hold recurrence
    far_core = ndimage.distance_transform_edt(~pre_core) if pre_core.any() else far_wt
    candidates = brain2 & ~pre_core & (far_core <= 30)
    for name, target in (("whole", rec), ("enhancing", seg2 == 3)):
        observed = expected = 0.0
        for lo, hi in ((0, 5), (5, 10), (10, 20), (20, 30)):
            shell = candidates & (far_core > lo) & (far_core <= hi)
            if not shell.any():
                continue
            rate = float(target[shell].mean())
            observed += float((target & shell & pre_edema).sum())
            expected += rate * float((shell & pre_edema).sum())
        row[f"T5 {name} in pre-op edema obs over expected"] = observed / expected if expected > 0 else np.nan

    # explainer: direction from the pre-op core to its edema, and to new recurrence outside the old abnormality
    if pre_core.any() and (pre_edema & ~pre_core).any() and new.sum() / 1000 >= MIN_ML:
        centre = np.array(np.nonzero(pre_core)).mean(axis=1)
        to_edema = np.array(np.nonzero(pre_edema)).mean(axis=1) - centre
        to_new = np.array(np.nonzero(new)).mean(axis=1) - centre
        # decision: control is the shell around the old abnormality at the recurrence's own distances, it already leans toward the edema
        total, weighted = 0, np.zeros(3)
        for lo, hi in SHELLS:
            band = (far_wt > lo) & (far_wt <= hi)
            n = int((new & band).sum())
            if n and (pool & band).any():
                weighted += n * np.array(np.nonzero(pool & band)).mean(axis=1)
                total += n
        to_shell = weighted / max(total, 1) - centre
        row["T6 edema direction"] = to_edema / (np.linalg.norm(to_edema) + 1e-9)
        row["T6 new direction"] = to_new / (np.linalg.norm(to_new) + 1e-9)
        row["T6 shell direction"] = to_shell / (np.linalg.norm(to_shell) + 1e-9)

    reach = measure.reach(first, later, "WT", "native")
    row["outcome WT reach95 mm"] = float(np.percentile(reach[np.isfinite(reach)], 95)) if reach is not None else np.nan
    measure.forget()
    return row


def summarise(rows):
    out = []

    def paired(test, a, b, note):
        x = np.array([(r.get(a, np.nan), r.get(b, np.nan)) for r in rows], float)
        x = x[~np.isnan(x).any(axis=1)]
        p = wilcoxon(x[:, 0], x[:, 1]).pvalue if len(x) > 5 else np.nan
        out.append({"test": test, "n": len(x), "value": f"{np.median(x[:, 0]):.3f}", "null": f"{np.median(x[:, 1]):.3f}",
                    "higher in": f"{(x[:, 0] > x[:, 1]).sum()}/{len(x)}", "p": p, "reads as": note})

    def vs_one(test, a, note):
        x = np.array([r.get(a, np.nan) for r in rows], float)
        x = x[~np.isnan(x)]
        p = wilcoxon(x - 1).pvalue if len(x) > 5 else np.nan
        out.append({"test": test, "n": len(x), "value": f"{np.median(x):.2f}", "null": "1.00",
                    "higher in": f"{(x > 1).sum()}/{len(x)}", "p": p, "reads as": note})

    paired("T1 edema edge on white-gray boundary, own tissue vs shifted edge", "T1 edge near boundary", "T1 shifted edge",
           "share of edge within 1 mm of a boundary")
    paired("T1 edema edge on white-gray boundary, own tissue vs mirrored edge", "T1 edge near boundary", "T1 mirrored edge",
           "share of edge within 1 mm of a boundary")
    paired("T1b edema edge on flipped healthy-side boundary vs shifted edge", "T1b edge near flipped boundary",
           "T1b shifted edge", "same, boundary map never saw edema")
    for source in ("own", "flipped"):
        paired(f"T2 edema share of white matter vs cortex ({source} tissue)", f"T2 {source} edema share of white matter",
               f"T2 {source} edema share of cortex", "within the edema's reach from the core")
        paired(f"T2 edema share of white matter vs deep gray ({source} tissue)", f"T2 {source} edema share of white matter",
               f"T2 {source} edema share of deep gray", "within the edema's reach from the core")
    for k in CLASS_NAMES.values():
        vs_one(f"T4 new recurrence in {k}, pre-op tissue (distance matched)", f"T4 pre-op tissue {k} enrichment",
               "observed over chance at the same distances, 1 = no preference")
        vs_one(f"T4 new recurrence in {k}, follow-up tissue (distance matched)", f"T4 follow-up tissue {k} enrichment",
               "same, but tissue from the same scan as the recurrence")
    vs_one("T4 new recurrent edema in white matter", "T4 edema white matter enrichment", "pre-op tissue")
    vs_one("T4 new recurrent core in white matter", "T4 core white matter enrichment", "pre-op tissue")
    vs_one("T5 whole recurrence inside pre-op edema (distance matched)", "T5 whole in pre-op edema obs over expected",
           "above 1 = pre-op edema marks where it comes back")
    vs_one("T5 enhancing recurrence inside pre-op edema (distance matched)",
           "T5 enhancing in pre-op edema obs over expected", "same, enhancing only")

    have = [r for r in rows if "T6 edema direction" in r]
    if len(have) > 5:
        e = np.array([r["T6 edema direction"] for r in have])
        n = np.array([r["T6 new direction"] for r in have])
        real = (e * n).sum(axis=1)
        rng = np.random.default_rng(0)
        null = [np.median((e[rng.permutation(len(e))] * n).sum(axis=1)) for _ in range(5000)]
        p = float((np.sum(np.array(null) >= np.median(real)) + 1) / (len(null) + 1))
        out.append({"test": "T6 new recurrence heads the way the edema points (cosine)", "n": len(have),
                    "value": f"{np.median(real):.2f}", "null": f"{np.median(null):.2f}",
                    "higher in": f"{(real > 0).sum()}/{len(real)} positive", "p": p,
                    "reads as": "null pairs edema of one patient with recurrence of another"})
        shell = (e * np.array([r["T6 shell direction"] for r in have])).sum(axis=1)
        out.append({"test": "T6 new recurrence vs distance-matched shell, cosine with edema direction", "n": len(have),
                    "value": f"{np.median(real):.2f}", "null": f"{np.median(shell):.2f}",
                    "higher in": f"{(real > shell).sum()}/{len(real)}", "p": wilcoxon(real, shell).pvalue,
                    "reads as": "above the shell = leans toward the edema more than geometry alone"})

    for flag in ("T7 core touches ventricle", "T7 core touches cortex"):
        yes = [r["outcome WT reach95 mm"] for r in rows if r[flag] and not np.isnan(r["outcome WT reach95 mm"])]
        no = [r["outcome WT reach95 mm"] for r in rows if not r[flag] and not np.isnan(r["outcome WT reach95 mm"])]
        p = mannwhitneyu(yes, no).pvalue if len(yes) > 2 and len(no) > 2 else np.nan
        out.append({"test": f"{flag}: recurrence reach (95th pct mm)", "n": f"{len(yes)} vs {len(no)}",
                    "value": f"{np.median(yes):.1f}" if yes else "", "null": f"{np.median(no):.1f}" if no else "",
                    "higher in": "", "p": p, "reads as": "touching vs not touching"})
    for x in ("T8 edema to core ratio", "T8 edema reach mm"):
        pts = np.array([(r[x], r["outcome WT reach95 mm"]) for r in rows], float)
        pts = pts[~np.isnan(pts).any(axis=1)]
        rho, p = spearmanr(pts[:, 0], pts[:, 1])
        out.append({"test": f"{x} vs recurrence reach", "n": len(pts), "value": f"rho {rho:.2f}", "null": "rho 0",
                    "higher in": "", "p": p, "reads as": "Spearman"})
    return out


def main():
    pairs = measure.pairs("native")
    rows = []
    for first, later in pairs:
        rows.append(one(first, later))
        print(first[-8:-3], flush=True)
    flat = [{k: (" ".join(f"{x:.3f}" for x in v) if isinstance(v, np.ndarray) else v) for k, v in r.items()} for r in rows]
    fields = sorted({k for r in flat for k in r}, key=lambda k: (k != "patient", k))
    tables = results_dir("native")
    with open(tables / "edema_tissue_per_patient.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)
    groups = {"all": rows, "pathology 3 to 6": [r for r in rows if (r["pathology"] or 0) >= 3]}
    summary = []
    for name, chosen in groups.items():
        for s in summarise(chosen):
            summary.append({"group": name, **s})
    with open(tables / "edema_tissue_summary.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    for s in summary:
        print(f"{s['group']:16s} {s['test'][:70]:70s} n={s['n']!s:7s} {s['value']:>9s} vs {s['null']:>7s} "
              f"{s['higher in']:>14s} p={s['p']:.3g}")


if __name__ == "__main__":
    main()
