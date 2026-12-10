#!/usr/bin/env python3
"""Solution C: matched comparison of two work methods in comparable situations.

CIVA's goal is to say whether one way of working beats another. Situation is a
confounder: an operator may load on the move exactly where wood is sparse. This
script splits usable loading phases by a work-method column ("treated" = above a
threshold), matches every treated phase to its most similar control phase using
the same situation distance as civa_match.py, and then:

  1. shows covariate balance (standardised mean differences) before and after
     matching. This is the real test of whether "comparable situations" were found;
  2. only then, reports the outcome difference within matched pairs, with a
     bootstrap interval (ATT: average effect on the treated).

    python civa_balance.py --data data/civa_training_dataset.xlsx \
        --treatment action_L01_crane_while_driving
    python civa_balance.py --data data/civa_training_dataset.xlsx \
        --treatment action_L04_both_sides_share --caliper 1.2

Outcomes are used here, after matching, to compare methods. They are never used
to decide which phases are similar.
"""
from __future__ import annotations

import argparse
import math
import sys

import numpy as np
import pandas as pd

import civa_match as cm

OUTCOMES = {
    "loading min per m³ (log)": lambda L: np.log(
        (pd.to_numeric(L["outcome_duration_s"], errors="coerce") / 60)
        / pd.to_numeric(L["outcome_load_m3"], errors="coerce").where(lambda v: v > 5)),
    "loading duration (min)": lambda L: pd.to_numeric(L["outcome_duration_s"], errors="coerce") / 60,
    "new ground driven (m²)": lambda L: pd.to_numeric(L["outcome_new_ground_m2"], errors="coerce"),
}


def smd(t: pd.Series, c: pd.Series, sd_pool: float, wc=None) -> float:
    if wc is None:
        mc = c.mean()
    else:
        mc = np.average(c, weights=wc)
    return (t.mean() - mc) / sd_pool if sd_pool > 0 else math.nan


def run(paths, treatment, threshold=None, caliper=1.0, n_boot=2000, seed=0):
    phases = cm.load_phases(paths)
    feats = cm.build_features(phases)
    usable = feats.index[feats["flags"] == ""]
    L = phases[phases["phase"] == "loading"].set_index("phase_id").loc[usable]
    if treatment not in L.columns:
        raise SystemExit(f"unknown column {treatment}")
    x = pd.to_numeric(L[treatment], errors="coerce")
    ok = x.notna()
    F, x, L = feats.loc[usable][ok.to_numpy()], x[ok], L[ok]
    thr = float(x.median()) if threshold is None else threshold
    treated = x.index[x > thr]
    control = x.index[x <= thr]

    print(f"Treatment: {treatment} > {thr:.3g}  "
          f"(treated n={len(treated)}, control n={len(control)}, of {len(x)} usable)")
    print(f"Matching: nearest control by situation distance, with replacement, "
          f"caliper D ≤ {caliper}, vetoes applied\n")

    pairs, unmatched = [], []
    for t in treated:
        best = None
        for c in control:
            if F.at[c, "load_id"] == F.at[t, "load_id"]:
                continue
            r = cm.compare(F.loc[t], F.loc[c])
            if r["vetoes"] or r["coverage"] < cm.MIN_COVERAGE or r["distance"] > caliper:
                continue
            if best is None or r["distance"] < best[1]:
                best = (c, r["distance"])
        if best:
            pairs.append((t, best[0], best[1]))
        else:
            unmatched.append(t)

    print(f"matched {len(pairs)}/{len(treated)} treated phases "
          f"(distinct controls used: {len({c for _, c, _ in pairs})}); "
          f"unmatched: {', '.join(unmatched) or 'none'}")
    for t, c, d in pairs:
        print(f"  {t}  ({treatment.split('_', 2)[-1]} {x[t]:.2f})  ↔  {c}  ({x[c]:.2f})  D={d:.2f}")

    # ---- balance ----
    names = [ft.name for ft in cm.FEATURES]
    mt = pd.Index([t for t, _, _ in pairs])
    mc = [c for _, c, _ in pairs]
    print(f"\nCovariate balance (standardised mean difference; |SMD| < 0.1 good, "
          f"< 0.25 acceptable)")
    print(f"  {'feature':38s} {'before':>8s} {'after':>8s}")
    rows = []
    for ft in cm.FEATURES:
        v = F[ft.name]
        sd = math.sqrt((v[treated].var() + v[control].var()) / 2)
        b = smd(v[treated].dropna(), v[control].dropna(), sd)
        a = math.nan
        if len(pairs):
            tv = v[mt]
            cv = v[mc]
            keep = tv.notna().to_numpy() & cv.notna().to_numpy()
            a = smd(tv[keep], cv[keep], sd) if keep.any() else math.nan
        rows.append((ft.label, b, a))
        flag = "" if math.isnan(a) or abs(a) < 0.25 else "  <- still imbalanced"
        print(f"  {ft.label:38s} {b:8.2f} {a:8.2f}{flag}")
    worst_b = np.nanmax(np.abs([r[1] for r in rows]))
    worst_a = np.nanmax(np.abs([r[2] for r in rows])) if pairs else math.nan
    print(f"  {'max |SMD|':38s} {worst_b:8.2f} {worst_a:8.2f}")

    # ---- outcomes ----
    if len(pairs) < 3:
        print("\nToo few matched pairs to compare outcomes.")
        return
    rng = np.random.default_rng(seed)
    print(f"\nOutcome difference, treated − matched control (ATT), "
          f"{n_boot} bootstrap resamples of pairs")
    print(f"  {'outcome':30s} {'naive':>9s} {'matched':>9s} {'95% CI':>20s}  n")
    for name, fn in OUTCOMES.items():
        y = fn(L)
        diffs = np.array([y[t] - y[c] for t, c, _ in pairs
                          if not (pd.isna(y[t]) or pd.isna(y[c]))])
        naive = y[treated].mean() - y[control].mean()
        if len(diffs) < 3:
            print(f"  {name:30s} {naive:9.2f} {'–':>9s}")
            continue
        boots = [rng.choice(diffs, len(diffs)).mean() for _ in range(n_boot)]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        print(f"  {name:30s} {naive:9.2f} {diffs.mean():9.2f} "
              f"   [{lo:7.2f}, {hi:7.2f}]  {len(diffs)}")
    print("\nRead outcomes only if balance after matching is acceptable. With this few "
          "pairs, intervals that include 0 mean 'no detectable difference', not 'no effect'.")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--treatment", default="action_L01_crane_while_driving",
                    help="work-method column on loading phases (action_*)")
    ap.add_argument("--threshold", type=float, help="treated = value above this (default median)")
    ap.add_argument("--caliper", type=float, default=1.0, help="max situation distance")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    run(a.data, a.treatment, a.threshold, a.caliper, seed=a.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
