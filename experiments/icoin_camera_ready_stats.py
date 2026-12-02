#!/usr/bin/env python3
"""ICOIN 2027 camera-ready: statistics on EXISTING predictions only (no training).

Paper: ICOIN 2027 camera-ready, Sec. IV-A (Part B) and Sec. III-A (Part D).

Part B -- interval for the paired accuracy difference (reviewers 1 and 2:
  "not significant is not equivalent", "effect-size bounds").
  METHOD FIXED BEFORE ANY INTERVAL WAS COMPUTED (2026-11-30):
    * quantity: delta = acc(reference) - acc(ablated) = (b - c) / n on the same
      504 out-of-fold sessions; b = only the reference is right, c = only the
      ablated detector is right.
    * primary: Tango (1998) score interval for a paired difference of
      proportions, two-sided 95 %, one comparison at a time.  It does not
      collapse to a point when b = c = 0.
    * cross-checks: Newcombe (1998) method 10 (square-and-add of Wilson limits
      with the phi correction) and a paired percentile bootstrap (20 000
      resamples, seed 0; known to degenerate to [0, 0] when b = c = 0 -- it is
      reported so that this is visible, not used).
    * sensitivity: the same Tango interval at the Bonferroni level of the
      paper's 11-test family (two-sided 1 - 0.05 / 11).
    * NO equivalence margin is chosen.  The output is "the loss is at most
      X points at 95 %", never "equivalent".
  The b / c of the 11 NetMamba+ comparisons must equal
  outputs/relabel_sel/mcnemar_table1_family11.json entry by entry (asserted).

Part D -- test-time exclusion of the non-browser Direct flows.
  14 flows = outputs/icoin_camera_ready/nonbrowser_flags_v1.csv, desktop_app == 1
  (11 relabelled + 3 flows of a desktop application in WARP-off runs, all
  identified by their server name); 16 = those + two suspected non-browser
  flows (suspect == 1).  The flag file is derived from a private per-flow
  table; server names are not published, the flags are.
  Every Table I row, NetMamba+ and random forest, is re-scored on the 504
  out-of-fold predictions with these flows removed from the TEST side only
  (they stay in training; nothing is retrained).

Inputs (read-only):
  outputs/e3r_kfold_sel/<cond>/fold*/preds.json                 NetMamba+
  outputs/icoin_r2/relabel_sel/nolen_pad_nobytes/fold*/preds.json   No-Length
  outputs/icoin_r2/relabel/rf_preds/table1_<cond>.json          RF, per flow
  outputs/icoin_r2/relabel/rf_summary.json                      RF No-Length (cm only)
  outputs/relabel_sel/mcnemar_table1_family11.json
  outputs/icoin_camera_ready/nonbrowser_flags_v1.csv            flow, relabeled, desktop_app, suspect
Output: outputs/icoin_camera_ready/{paired_diff_ci.json, drop_nonbrowser.json,
  summary.md}

Run (Windows python or WSL MAMBA):  python experiments/icoin_camera_ready_stats.py
"""
import csv
import glob
import json
import math
import os

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binomtest, norm

_ROOT = os.environ.get("MASQUE_ROOT") or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTS = os.path.join(_ROOT, "outputs")
OUT = os.path.join(OUTS, "icoin_camera_ready")
E3R = os.path.join(OUTS, "e3r_kfold_sel")
NOLEN = os.path.join(OUTS, "icoin_r2", "relabel_sel", "nolen_pad_nobytes")
RF_PREDS = os.path.join(OUTS, "icoin_r2", "relabel", "rf_preds")
RF_SUMMARY = os.path.join(OUTS, "icoin_r2", "relabel", "rf_summary.json")
FAMILY11 = os.path.join(OUTS, "relabel_sel", "mcnemar_table1_family11.json")
FLAGS = os.path.join(OUT, "nonbrowser_flags_v1.csv")

N = 504

# Table I as printed in paper_conf/masque_conf.tex (2026-10-16), for the
# "does the file reproduce the paper" assertion.  (row label, condition key,
# NetMamba+ %, RF %)
TABLE1 = [
    ("Full baseline", "full", 100.00, 100.00),
    ("No-Intervals", "no_intervals", 100.00, 100.00),
    ("No-Direction", "no_direction", 100.00, 100.00),
    ("No-Bytes", "no_bytes", 100.00, 100.00),
    ("No-Length", "nolen_pad_nobytes", 99.60, 99.60),
    ("No-Sizes", "no_sizes", 99.21, 99.80),
    ("Length only", "suff_mag", 100.00, 100.00),
    ("Direction only", "suff_dir", 99.60, 99.60),
    ("Timing only", "nosizes_nobytes", 99.01, 99.40),
    ("Bytes only", "suff_bytes", 75.99, 99.80),
]
NECESSITY = ["no_intervals", "no_direction", "no_bytes", "nolen_pad_nobytes", "no_sizes"]
FAMILY = NECESSITY + ["nosizes_nobytes", "c1", "c2", "c3", "c123", "c123_nobytes"]


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def load_nm(cond):
    d = NOLEN if cond == "nolen_pad_nobytes" else os.path.join(E3R, cond)
    files = sorted(glob.glob(os.path.join(d, "fold*", "preds.json")))
    assert len(files) == 5, (cond, files)
    out = {}
    for f in files:
        for k, v in jload(f).items():
            assert k not in out, ("flow in two folds", cond, k)
            out[k] = (int(v["pred"]), int(v["label"]))
    assert len(out) == N, (cond, len(out))
    return out


def load_rf(cond):
    p = os.path.join(RF_PREDS, "table1_%s.json" % cond)
    if not os.path.exists(p):
        return None
    out = {k: (int(v["pred"]), int(v["label"])) for k, v in jload(p).items()}
    assert len(out) == N, (cond, len(out))
    return out


def acc(preds, drop=()):
    keep = [k for k in preds if k not in drop]
    ok = sum(1 for k in keep if preds[k][0] == preds[k][1])
    return ok, len(keep)


def wilson(k, n, z):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def tango_T(delta, b, c, n):
    """Tango (1998) score statistic for H0: p_ref - p_abl = delta."""
    A = 2 * n
    B = -b - c + (2 * n - b + c) * delta
    C = -c * delta * (1 - delta)
    q21 = (math.sqrt(max(B * B - 4 * A * C, 0.0)) - B) / (2 * A)
    var = n * (2 * q21 + delta * (1 - delta))
    num = b - c - n * delta
    if var <= 0:
        return 0.0 if num == 0 else math.copysign(float("inf"), num)
    return num / math.sqrt(var)


def tango_ci(b, c, n, level=0.95):
    z = norm.ppf(1 - (1 - level) / 2)
    d = (b - c) / n
    eps = 1e-12
    # T is decreasing in delta: T(lower) = +z, T(upper) = -z
    lo = brentq(lambda x: tango_T(x, b, c, n) - z, -1 + eps, d) if d > -1 + eps else -1.0
    hi = brentq(lambda x: tango_T(x, b, c, n) + z, d, 1 - eps) if d < 1 - eps else 1.0
    return lo, hi


def newcombe10_ci(a, b, c, dd, level=0.95):
    """Newcombe (1998) paired method 10.  a both right, b ref only, c abl only, dd both wrong."""
    z = norm.ppf(1 - (1 - level) / 2)
    n = a + b + c + dd
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    den = (a + b) * (c + dd) * (a + c) * (b + dd)
    if den == 0:
        phi = 0.0
    else:
        num = a * dd - b * c
        if num > n / 2:
            num -= n / 2
        elif num >= 0:
            num = 0
        phi = num / math.sqrt(den)
    d = p1 - p2
    dl1, du1, dl2, du2 = p1 - l1, u1 - p1, p2 - l2, u2 - p2
    lo = d - math.sqrt(max(dl1 ** 2 - 2 * phi * dl1 * du2 + du2 ** 2, 0.0))
    hi = d + math.sqrt(max(du1 ** 2 - 2 * phi * du1 * dl2 + dl2 ** 2, 0.0))
    return lo, hi


def bootstrap_ci(diffs, level=0.95, reps=20000, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(diffs, dtype=float)
    idx = rng.integers(0, len(x), size=(reps, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.quantile(m, (1 - level) / 2)), float(np.quantile(m, 1 - (1 - level) / 2))


def paired_counts(ref, abl):
    assert set(ref) == set(abl)
    a = b = c = dd = 0
    diffs = []
    for k in sorted(ref):
        assert ref[k][1] == abl[k][1], ("label mismatch", k)
        r, s = ref[k][0] == ref[k][1], abl[k][0] == abl[k][1]
        a += r and s
        b += r and not s
        c += s and not r
        dd += (not r) and (not s)
        diffs.append(int(r) - int(s))
    return a, b, c, dd, diffs


def interval_record(a, b, c, dd, diffs):
    n = a + b + c + dd
    bonf = 1 - 0.05 / 11
    rec = {
        "n": n, "both_right": a, "b_only_ref_right": b, "c_only_abl_right": c, "both_wrong": dd,
        "diff_pp": 100 * (b - c) / n,
        "mcnemar_exact_p": binomtest(b, b + c, 0.5).pvalue if b + c else 1.0,
        "tango95_pp": [100 * v for v in tango_ci(b, c, n)],
        "newcombe10_95_pp": [100 * v for v in newcombe10_ci(a, b, c, dd)],
        "tango_bonf11_pp": [100 * v for v in tango_ci(b, c, n, bonf)],
    }
    rec["bootstrap95_pp"] = [100 * v for v in bootstrap_ci(diffs)] if diffs is not None else None
    return rec


def part_b():
    fam = jload(FAMILY11)
    fam_bc = {x["B"]: (x["b_only_A_correct"], x["c_only_B_correct"]) for x in fam["comparisons"]}
    assert set(fam_bc) == set(FAMILY), (sorted(fam_bc), FAMILY)
    nm_full = load_nm("full")
    res = {"netmamba": {}, "rf": {}}
    for cond in FAMILY:
        a, b, c, dd, diffs = paired_counts(nm_full, load_nm(cond))
        assert (b, c) == tuple(fam_bc[cond]), ("b/c differs from family11.json", cond, (b, c), fam_bc[cond])
        res["netmamba"][cond] = interval_record(a, b, c, dd, diffs)
    rf_full = load_rf("full")
    assert acc(rf_full) == (N, N)
    for cond in NECESSITY + ["nosizes_nobytes"]:
        rf = load_rf(cond)
        if rf is not None:
            a, b, c, dd, diffs = paired_counts(rf_full, rf)
            rec = interval_record(a, b, c, dd, diffs)
            rec["source"] = "per-flow rf_preds"
        else:
            # No per-flow RF predictions for this row; RF full is 504/504, so
            # b = number of errors of the ablated forest, c = 0.
            cm = jload(RF_SUMMARY)[cond]["cm"]
            b = cm[0][1] + cm[1][0]
            assert sum(map(sum, cm)) == N
            rec = interval_record(N - b, b, 0, 0, None)
            rec["source"] = "rf_summary.json confusion matrix (no per-flow file; bootstrap skipped)"
        res["rf"][cond] = rec
    return res


def part_d():
    rows = list(csv.DictReader(open(FLAGS, encoding="utf-8")))
    assert len(rows) == 245
    d14 = {r["flow"] for r in rows if r["desktop_app"] == "1"}
    sus = {r["flow"] for r in rows if r["suspect"] == "1"}
    assert len(d14) == 14 and len(sus) == 2 and not (d14 & sus)
    assert sum(1 for r in rows if r["desktop_app"] == "1" and r["relabeled"] == "1") == 11
    d16 = d14 | sus
    out = {"drop14": sorted(d14), "drop16_extra": sorted(sus), "rows": []}
    for label, cond, nm_paper, rf_paper in TABLE1:
        row = {"row": label, "cond": cond}
        for det, paper in (("netmamba", nm_paper), ("rf", rf_paper)):
            preds = load_nm(cond) if det == "netmamba" else load_rf(cond)
            if preds is not None:
                assert d16 <= set(preds), (det, cond)
                assert all(preds[k][1] == 0 for k in d16), "dropped flows must be labelled Direct"
                ok, n = acc(preds)
                ok14, n14 = acc(preds, d14)
                ok16, n16 = acc(preds, d16)
                err14 = sum(1 for k in d14 if preds[k][0] != preds[k][1])
                err16 = sum(1 for k in d16 if preds[k][0] != preds[k][1])
                src = "per-flow predictions"
            else:
                # RF No-Length: only a confusion matrix.  The dropped flows are
                # all Direct; if no Direct flow is misclassified the result is
                # determined without per-flow predictions.
                cm = jload(RF_SUMMARY)[cond]["cm"]
                assert cm[0][1] == 0, "needs per-flow predictions"
                ok, n = cm[0][0] + cm[1][1], N
                ok14, n14, ok16, n16, err14, err16 = ok - 14, n - 14, ok - 16, n - 16, 0, 0
                src = "confusion matrix (no Direct error, so determined)"
            a_all, a14, a16 = 100 * ok / n, 100 * ok14 / n14, 100 * ok16 / n16
            assert abs(round(a_all, 2) - paper) < 1e-9, ("Table I mismatch", det, cond, a_all, paper)
            row[det] = {
                "paper": paper, "acc_all": a_all, "n": n,
                "acc_drop14": a14, "n14": n14, "delta14_pp": a14 - a_all, "errors_among_14": err14,
                "acc_drop16": a16, "n16": n16, "delta16_pp": a16 - a_all, "errors_among_16": err16,
                "source": src,
            }
        out["rows"].append(row)
    out["max_abs_delta14_pp"] = max(abs(r[d]["delta14_pp"]) for r in out["rows"] for d in ("netmamba", "rf"))
    out["max_abs_delta16_pp"] = max(abs(r[d]["delta16_pp"]) for r in out["rows"] for d in ("netmamba", "rf"))
    out["within_0.3pp"] = out["max_abs_delta14_pp"] <= 0.3
    return out


def fmt_ci(v):
    return "n/a" if v is None else "[%+.2f, %+.2f]" % (v[0], v[1])


def main():
    os.makedirs(OUT, exist_ok=True)
    b = part_b()
    d = part_d()
    json.dump(b, open(os.path.join(OUT, "paired_diff_ci.json"), "w", encoding="utf-8"), indent=1)
    json.dump(d, open(os.path.join(OUT, "drop_nonbrowser.json"), "w", encoding="utf-8"), indent=1)
    L = ["# ICOIN camera-ready statistics (experiments/icoin_camera_ready_stats.py)", "",
         "## B. Paired accuracy difference, reference (full) minus ablated, percentage points, n = 504", "",
         "| detector | condition | b | c | diff | Tango 95% | Newcombe-10 95% | bootstrap 95% | Tango Bonferroni-11 | McNemar p |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for det in ("netmamba", "rf"):
        for cond, r in b[det].items():
            L.append("| %s | %s | %d | %d | %+.2f | %s | %s | %s | %s | %.4f |" % (
                det, cond, r["b_only_ref_right"], r["c_only_abl_right"], r["diff_pp"],
                fmt_ci(r["tango95_pp"]), fmt_ci(r["newcombe10_95_pp"]), fmt_ci(r["bootstrap95_pp"]),
                fmt_ci(r["tango_bonf11_pp"]), r["mcnemar_exact_p"]))
    L += ["", "NetMamba+ b / c equal outputs/relabel_sel/mcnemar_table1_family11.json for all 11 comparisons (asserted).",
          "", "## D. Table I re-scored without the non-browser Direct flows at test time", "",
          "| row | detector | all 504 | drop 14 (n=490) | delta | errors among the 14 | drop 16 (n=488) | delta |",
          "|---|---|---|---|---|---|---|---|"]
    for r in d["rows"]:
        for det in ("netmamba", "rf"):
            x = r[det]
            L.append("| %s | %s | %.2f | %.2f | %+.2f | %d | %.2f | %+.2f |" % (
                r["row"], det, x["acc_all"], x["acc_drop14"], x["delta14_pp"], x["errors_among_14"],
                x["acc_drop16"], x["delta16_pp"]))
    L += ["", "max |delta|, drop 14: %.3f pp; drop 16: %.3f pp; within 0.3 pp: %s" % (
        d["max_abs_delta14_pp"], d["max_abs_delta16_pp"], d["within_0.3pp"])]
    open(os.path.join(OUT, "summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
