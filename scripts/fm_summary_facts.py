#!/usr/bin/env python
"""Print the numbers the text of the encoder summary report quotes that none of its tables holds.

    python scripts/fm_summary_facts.py > /tmp/fm_facts.txt

The report (``scripts/make_fm_summary_notebook.py``) reads values off its figures in the text: mean
gaps per cohort, fitted lines and curves, paired differences between two age-bias corrections,
R², medians of the gap per clinical group. This script runs the report's own code cells (figures
drawn off screen, nothing written to ``docs/``) and prints those values from the same frames, so
the text can be checked against them after the tables are regenerated. Aggregates only; cells below
the small-cell limits are not printed.
"""
import os
import sys
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]
import make_fm_summary_notebook as gen  # noqa: E402


def run_cells():
    """The namespace of the report's code cells; tables and figures go to a temporary folder."""
    ns = {"__name__": "fm_summary_facts"}
    tmp = tempfile.mkdtemp(prefix="fm_facts_")
    for cell in gen.cells:
        if cell.cell_type != "code":
            continue
        exec(compile(cell.source, "<cell>", "exec"), ns)
        if "TABLES" in ns and not ns["TABLES"].startswith(tmp):
            ns["TABLES"], ns["FIGS"] = os.path.join(tmp, "tables"), os.path.join(tmp, "figs")
            os.makedirs(ns["TABLES"])
            os.makedirs(ns["FIGS"])
            ns["display"] = lambda *a, **k: None
        plt.close("all")
    return ns


def head(title):
    print(f"\n=== {title}")


def f2(v):
    return "–" if pd.isna(v) else f"{v:+.2f}"


def main():
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 400)
    ns = run_cells()
    fc, M = ns["fc"], ns["M"]
    test_all, test, ext, oof = ns["test_all"], ns["test"], ns["ext"], ns["oof"]
    test_c, ext_c, test_g, ext_g = ns["test_c"], ns["ext_c"], ns["test_g"], ns["ext_g"]
    SETS, METHODS = ns["SETS"], ns["METHODS"]
    P4F, RV, PAIRF, P4FENS, REVEENS, BOTHF = fc.P4F, fc.RV, fc.PAIRF, fc.P4FENS, fc.REVEENS, fc.BOTHF
    short = {P4FENS: "P4Fens", REVEENS: "REVEens", BOTHF: "Both"}
    mae = lambda x, m: float((x[m] - x["age"]).abs().mean())  # noqa: E731
    gap = lambda x, m: float((x[m] - x["age"]).mean())  # noqa: E731

    head("A. single fold models: REVE fold k minus P4F fold k per set (Figure 3.1)")
    for name, s in SETS:
        d = [mae(s, f"REVE f{k}") - mae(s, f"P4F f{k}") for k in fc.FOLDS]
        print(f"{name:34s} " + " ".join(f2(v) for v in d) + f"   range {min(d):+.2f} .. {max(d):+.2f}")

    head("B. shares and fold-0 values (Table 3.2 bullets)")
    print("out of fold: Temple share %.1f %%; test: Harvard share %.1f %%" % (
        100 * (oof["family"] == "temple").mean(), 100 * (test_all["family"] == "harvard").mean()))
    for fam in ("harvard", "temple"):
        print(f"out of fold {fam}: P4F {mae(oof[oof['family'] == fam], P4F):.2f}  REVE {mae(oof[oof['family'] == fam], RV):.2f}")
    print(f"fold-0 single models on test: P4F {mae(test_all, P4F):.2f}  REVE {mae(test_all, RV):.2f};  Harvard test: "
          f"P4F {mae(test_all[test_all['family'] == 'harvard'], P4F):.2f}")
    print(f"out of fold all: P4F {mae(oof, P4F):.3f} REVE {mae(oof, RV):.3f} pair {mae(oof, PAIRF):.3f}")

    head("C. mean gap per set: as predicted | after lin-all | after quad-norm (Figure 3.2, Table 4.5)")
    raw, cor, gem = dict(SETS), dict(ns["cohort_sets"](test_c, ext_c)), dict(ns["cohort_sets"](test_g, ext_g))
    for name in raw:
        print(f"{name:34s} " + " | ".join(" ".join(f2(gap(src[name], m)) for m in M) for src in (raw, cor, gem)))

    head("D. groups above the diagonal of Figure 3.3(b) (model MAE > P4Fens MAE)")
    T31 = ns["T31"]
    bands = {"test": fc.compare(fc.band_sets(test)[1:], M), "external": fc.compare(fc.band_sets(ext)[1:], M)}
    for m in (REVEENS, BOTHF):
        above = [i for i in T31.index if T31.loc[i, m] > T31.loc[i, P4FENS]]
        above += [f"{k} {i}" for k, t in bands.items() for i in t.index if t.loc[i, m] > t.loc[i, P4FENS]]
        print(short[m], "above:", "; ".join(above))
    pg = ns["path"]
    pg = pg[(pg["source"] == "test") & (pg["family"] == "harvard") & (pg["kind"] == "pathology")
            & (~pg["suppressed"].astype(bool)) & (pg["n_subjects"] >= 30)]
    for k in ("REVEens", "Both"):
        print(k, "pathology groups above:", list(pg.loc[pg[f"mae_{k}"] > pg["mae_P4Fens"], "label"]))

    head("E. age bias: mean gap per age band and slope of predicted on real age (Figure 4.2)")
    for name, x in (("test", test), ("external", ext),
                    ("external healthy (no CHBP, TDBRAIN healthy only)",
                     ext[(ext["cohort"] != "chbp") & ((ext["cohort"] != "tdbrain") | (ext["label"] == "normal"))])):
        g = fc.band_gap(x, M).pivot(index="band", columns="model", values="gap")[M]
        print(name)
        print(g.round(2).rename(columns=short).to_string())
        print("  slope of predicted on age: " + ", ".join(
            f"{short[m]} {np.polyfit(x['age'], x[m], 1)[0]:.3f}" for m in M))

    head("F. lin-all line fitted on the adult test split (Eq. (2.5))")
    for m in M:
        a, b = ns["FIT"][m]
        print(f"{short[m]}: a {a:.2f}, b {b:.4f}; at 25 {a + 25 * b:+.2f}, at 70 {a + 70 * b:+.2f}, at 20 {a + 20 * b:+.2f}, "
              f"at 85 {a + 85 * b:+.2f}")

    head("H. quad-norm curve and its fit set (Figure 4.5)")
    normal = oof[oof["label"] == "normal"]
    print(f"fit set: {len(normal):,} recordings ({(normal['family'] == 'harvard').sum():,} Harvard, "
          f"{(normal['family'] == 'temple').sum():,} Temple) of {normal['subject'].nunique():,} people")
    ages = np.array([20, 25, 40, 55, 60, 70, 80, 85])
    curves = {}
    for m in (P4FENS, REVEENS, BOTHF):
        q = fc.bias_curve(normal, fc.OOF_SOURCE[m], 2)
        qh = fc.bias_curve(normal[normal["family"] == "harvard"], fc.OOF_SOURCE[m], 2)
        curves[m] = q
        a, b = ns["FIT"][m]
        print(short[m], "age      ", ages)
        print("   lin-all    ", np.round(a + b * ages, 2))
        print("   quad-norm  ", np.round(np.polyval(q, ages), 2))
        print("   quad-norm-H", np.round(np.polyval(qh, ages), 2))
    grid = np.linspace(18, 90, 73)
    print("max |quad-norm curve REVEens - P4Fens| over 18-90: %.2f" % np.abs(
        np.polyval(curves[REVEENS], grid) - np.polyval(curves[P4FENS], grid)).max())
    for fam in ("harvard", "temple"):
        b = fc.binned(normal[normal["family"] == fam], P4F, width=5.0).set_index("bin")
        print(f"out-of-fold normal reports, {fam}, P4F fold models: gap in bin 18-22 {b.loc[18.0, 'gap']:+.1f}, "
              f"83-87 {b.loc[83.0, 'gap'] if 83.0 in b.index else float('nan'):+.1f}")
    b = fc.binned(test, P4FENS, width=5.0).set_index("bin")
    print("test split, P4Fens, gap per 5-year bin:", {int(k): round(v, 1) for k, v in b["gap"].items()})

    head("I. gap per age band after quad-norm (Figure 4.6), P4Fens")
    tq = test_g[test_g["age"] >= 18]
    for name, x in (("test split", tq), ("Harvard abnormal", tq[(tq["family"] == "harvard") & (tq["label"] == "abnormal")]),
                    ("Harvard normal", tq[(tq["family"] == "harvard") & (tq["label"] == "normal")])):
        g = fc.band_means(x, [P4FENS])
        print(f"{name:18s} " + "  ".join(f"{b} {v:+.1f}" for b, v in zip(g["band"], g["gap"])))

    head("J. corrections per age band: gap under each correction and paired MAE differences [95 % interval]")
    subset, cohort = ns["subset"], ns["cohort"]
    picks = [("Harvard", lambda t, e: subset(t, "harvard")), ("Harvard normal", lambda t, e: subset(t, "harvard", "normal")),
             ("Harvard abnormal", lambda t, e: subset(t, "harvard", "abnormal")),
             ("Harvard no report", lambda t, e: subset(t, "harvard", "unlabelled")),
             ("Temple", lambda t, e: subset(t, "temple")), ("LEMON", cohort("lemon")), ("Dortmund", cohort("dortmund")),
             ("TDBRAIN", cohort("tdbrain")), ("TDBRAIN healthy", cohort("tdbrain", True)), ("SRM", cohort("srm")),
             ("CHBP", cohort("chbp"))]
    pairs = [("lin-all", "none"), ("quad-norm", "none"), ("quad-norm-H", "none"), ("quad-norm-H", "lin-all"),
             ("quad-norm", "lin-all"), ("quad-norm", "quad-norm-H")]
    for name, pick in picks:
        frames = {k: pick(t, e) for k, (t, e) in METHODS.items()}
        for band, _ in fc.band_sets(frames["none"]):
            sub = {k: dict(fc.band_sets(v))[band] for k, v in frames.items()}
            s0 = sub["none"]
            if len(s0) < fc.MIN_N or s0["subject"].nunique() < fc.MIN_SUBJECTS:
                continue
            for m in (P4FENS, REVEENS, BOTHF):
                gaps = " ".join(f"{k} {gap(sub[k], m):+.1f}" for k in METHODS)
                deltas = "; ".join(
                    f"{a}-{b} " + fc.fmt_delta(*fc.paired_delta(sub[a][m] - sub[a]["age"], sub[b][m] - sub[b]["age"],
                                                                s0["subject"]))
                    for a, b in pairs)
                print(f"{name}, {band}, {short[m]} (n {len(s0):,}): gap {gaps} | {deltas}")

    head("K. Section 5: R2, median absolute error, slopes, oldest bins")
    TC, TQ, TQH = ns["TC"], ns["TQ"], ns["TQH"]
    for what, x in (("as predicted", test), ("lin-all", TC), ("quad-norm", TQ), ("quad-norm-H", TQH)):
        for m in M:
            e = x[m] - x["age"]
            r2 = 1 - (e ** 2).sum() / ((x["age"] - x["age"].mean()) ** 2).sum()
            b = fc.binned(x, m)
            print(f"{what:13s} {short[m]:8s} R2 {r2:.3f}  median |error| {e.abs().median():.2f}  slope pred~age "
                  f"{np.polyfit(x['age'], x[m], 1)[0]:.3f}  oldest bin: age {b['age'].iloc[-1]:.0f} pred {b['pred'].iloc[-1]:.1f}"
                  f"  gap by bin: " + " ".join(f"{int(k)}:{v:+.1f}" for k, v in zip(b["bin"], b["gap"])))
    HV, HVC, HVQ = ns["HV"], ns["HVC"], ns["HVQ"]
    for what, x in (("as predicted", HV), ("lin-all", HVC), ("quad-norm", HVQ)):
        for lab in ("normal", "unlabelled", "abnormal"):
            for m in (P4FENS, REVEENS):
                b = fc.binned(x[x["label"] == lab], m)
                print(f"Harvard {lab:10s} {what:13s} {short[m]:8s} " + " ".join(f"{int(k)}:{v:+.1f}" for k, v in zip(b["bin"], b["gap"])))
    for label, x, pat, ref, width in (("Harvard abnormal - normal", HV, "abnormal", "normal", 5.0),
                                      ("TDBRAIN others - healthy", ns["TD"], "unlabelled", "normal", 10.0)):
        for m in M:
            a = fc.binned(x[x["label"] == pat], m, width=width).set_index("bin")
            n = fc.binned(x[x["label"] == ref], m, width=width).set_index("bin")
            j = a.join(n, lsuffix="_a", rsuffix="_n", how="inner")
            d, se = j["gap_a"] - j["gap_n"], np.sqrt(j["se_a"] ** 2 + j["se_n"] ** 2)
            print(f"{label} {short[m]:8s} " + " ".join(
                f"{int(k)}:{v:+.1f}[{v - 1.96 * s:+.1f},{v + 1.96 * s:+.1f}]" for k, v, s in zip(j.index, d, se)))
    for what, x in (("as predicted", ns["TD"]), ("lin-all", ns["TDC"])):
        for lab in ("normal", "unlabelled"):
            for m in M:
                b = fc.binned(x[x["label"] == lab], m, width=10.0)
                print(f"TDBRAIN {lab:10s} {what:13s} {short[m]:8s} " + " ".join(f"{int(k)}:{v:+.1f}" for k, v in zip(b["bin"], b["gap"])))
    for what, x in (("as predicted", ns["O"]), ("lin-all", ns["OC"])):
        for m in M:
            b = fc.binned(x, m)
            print(f"open cohorts {what:13s} {short[m]:8s} " + " ".join(f"{int(k)}:{v:+.1f}" for k, v in zip(b["bin"], b["gap"])))
    for m in M:
        print(f"CHBP mean gap {short[m]}: as predicted {gap(ext[ext['cohort'] == 'chbp'], m):+.1f}, "
              f"after lin-all {gap(ext_c[ext_c['cohort'] == 'chbp'], m):+.1f}")

    head("L. Section 6: reference spread, FDR counts, scaled gaps, medians of Figure 6.2")
    H, KEY, SIGMA = ns["H"], ns["KEY"], ns["SIGMA"]
    print("reference spread:", {short[m]: round(v, 2) for m, v in SIGMA.items()})
    pgs = H[H["kind"] == "pathology"]
    for k in KEY:
        q = pgs[f"gapadj_q_{k}"]
        print(f"{k}: FDR q < 0.05 in {(q < 0.05).sum()} of {len(pgs)} pathology groups: {list(pgs.loc[q < 0.05, 'label'])}")
    print(pgs.set_index("label")[[f"gapadj_{k}" for k in KEY] + [f"gapadj_sd_{k}" for k in KEY]].round(2).to_string())
    groups62 = ns["groups62"]
    for src, what in ns["PANELS62"]:
        Hc = src[(src["family"] == "harvard") & (src["age"] >= 18)]
        print(what)
        for name, mask in groups62(Hc):
            print(f"   {name:26s} median " + " ".join(f"{np.median((Hc[m] - Hc['age'])[mask]):+.2f}" for m in M)
                  + "   mean " + " ".join(f"{(Hc[m] - Hc['age'])[mask].mean():+.2f}" for m in M))
    OOF_A, MO = ns["OOF_A"], ns["MO"]
    fit = fc.reference_fit_set(OOF_A)
    for fam in ("harvard", "temple"):
        x = OOF_A[(OOF_A["family"] == fam) & fit]
        print(f"quad-ref fit set {fam}: {len(x):,} recordings; no report {100 * (x['label'] == 'unlabelled').mean():.0f} %, "
              f"healthy reference {100 * (x['reference'] == 1).mean():.0f} %")
    hx = OOF_A[OOF_A["family"] == "harvard"]
    qr = fc.bias_curve(hx[fit.loc[hx.index]], P4F, 2)
    qn = fc.bias_curve(normal, P4F, 2)
    a_ = np.array([20, 30, 40, 50, 60, 70, 80])
    print("quad-ref (Harvard) minus quad-norm curve, P4F, at", a_, np.round(np.polyval(qr, a_) - np.polyval(qn, a_), 2))

    head("M. Tables 6.3 / 6.4 and Figure 6.5: agreement of the fold models, distribution per group")
    OOF_REF, path_groups = ns["OOF_REF"], ns["path_groups"]
    for fam in ("harvard", "temple"):
        x = OOF_REF[OOF_REF["family"] == fam]
        G = path_groups(x)
        t = fc.group_band_gap(x, G, MO)
        allages = t[t["band"] == "all ages"].set_index("group")
        diff = (allages[P4F] - allages[RV]).abs()
        print(fam, "max |P4F - REVE| at all ages:", diff.round(2).sort_values(ascending=False).head(4).to_dict())
        cells = t[t[PAIRF].notna()]
        print(cells[["group", "band", "n", "people", PAIRF, PAIRF + " se"]].assign(
            half=lambda d: 1.96 * d[PAIRF + " se"]).round(2).to_string(index=False))
        for name, mask in G:
            g = (x[PAIRF] - x["age"])[mask]
            p5, q1, med, q3, p95 = np.percentile(g, [5, 25, 50, 75, 95])
            print(f"   {fam} {name:26s} n {int(mask.sum()):6,d} p5 {p5:+.1f} q1 {q1:+.1f} median {med:+.1f} q3 {q3:+.1f} "
                  f"p95 {p95:+.1f} box {q3 - q1:.1f} mean {g.mean():+.1f}")


if __name__ == "__main__":
    main()
