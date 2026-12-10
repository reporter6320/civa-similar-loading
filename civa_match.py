#!/usr/bin/env python3
"""Find forwarder loading phases that faced comparable working conditions.

Given one loading phase id, rank the other loading phases by how similar the
situation was *at the start of loading* (information known beforehand only),
explain each match feature by feature, and return no match when nothing is
close enough.

Usage
    python civa_match.py --data data/civa_training_dataset.xlsx --query 2024-09-18-80-ld
    python civa_match.py --data base.xlsx --data extra.xlsx --query 2024-09-19-97-ld
    python civa_match.py --data data/civa_training_dataset.xlsx --list
    python civa_match.py --data data/civa_training_dataset.xlsx --validate

`--data` can be given several times (.xlsx with a "Phases" sheet in the CIVA
format, or .csv with the same column names). Rows are concatenated; a phase_id
seen twice keeps the last copy. Nothing in the code depends on how many rows
there are.
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# What makes two loading situations comparable
# --------------------------------------------------------------------------
# tol    = the difference an operator would still call "the same situation".
#          Each feature distance is |q - c| / tol, so 1.0 means "at the edge".
# weight = how much the feature matters for the loading work itself.
# veto   = a candidate is rejected outright if this one feature is more than
#          `veto` tolerances away, however close everything else is.


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    tol: float
    weight: float
    veto: float = 3.0
    unit: str = ""


FEATURES = [
    Feature("wood_15m_m3", "wood within reach now", 2.5, 3.0, 2.5, "m³"),
    Feature("wood_15m_initial_m3", "wood within reach before forwarding", 4.0, 1.0, 3.0, "m³"),
    Feature("depletion", "share already forwarded here", 0.25, 1.0, 3.0, ""),
    Feature("share_bollsta", "assortment share Bollsta", 0.15, 0.5, 3.0, ""),
    Feature("share_tunadal", "assortment share Tunadal", 0.15, 0.5, 3.0, ""),
    Feature("share_barrmassa", "assortment share Barrmassa", 0.15, 0.5, 3.0, ""),
    Feature("landing_dist_m", "distance to landing", 50.0, 1.5, 2.5, "m"),
    Feature("abs_slope_across", "side slope", 0.05, 1.0, 3.0, ""),
    Feature("abs_slope_along", "slope along heading", 0.06, 0.5, 3.0, ""),
    Feature("roughness", "surface roughness", 0.02, 0.5, 3.0, ""),
    Feature("wetness", "soil wetness (SLU map)", 0.10, 1.0, 3.0, ""),
]

# Raw columns the features are built from. All must be timing == "causal" in the
# Columns sheet; the loader checks this when the sheet is present.
RAW_COLUMNS = [
    "situation_start_wood_15m_m3",
    "situation_start_wood_15m_initial_m3",
    "situation_start_wood_Tunadal_m3",
    "situation_start_wood_Bollsta_m3",
    "situation_start_wood_Barrmassa_m3",
    "situation_start_landing_dist_m",
    "situation_start_slope_along",
    "situation_start_slope_across",
    "situation_start_roughness",
    "situation_start_wetness",
    # used only for quality flags, not for similarity
    "situation_start_bunk_m3",
    "situation_start_pose_valid",
]
KEYS = ["load_id", "day", "phase_id", "phase", "phase_start", "phase_quality"]

MAX_DISTANCE = 1.0      # accept a candidate when its weighted distance <= this
MIN_COVERAGE = 0.70     # share of total feature weight that must be comparable
MAX_LANDING_M = 2000.0  # farther than this = position glitch, not a real trip
MAX_START_BUNK = 2.0    # m³ on the bunk when loading starts = mis-segmented / top-up


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def _read_one(path: Path) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        # Phases sheet: row 0 = group banner, row 1 = column names
        raw = pd.read_excel(path, sheet_name="Phases", header=None, nrows=3)
        header_row = 1 if "phase_id" in raw.iloc[1].astype(str).tolist() else 0
        phases = pd.read_excel(path, sheet_name="Phases", header=header_row)
        try:
            cols = pd.read_excel(path, sheet_name="Columns")
        except ValueError:
            cols = None
        return phases, cols
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path), None
    raise SystemExit(f"Unsupported file type: {path}")


def load_phases(paths: list[str]) -> pd.DataFrame:
    frames, dictionary = [], None
    for p in paths:
        df, cols = _read_one(Path(p))
        missing = [c for c in KEYS + RAW_COLUMNS if c not in df.columns]
        if missing:
            raise SystemExit(f"{p}: missing columns {missing}")
        df["_source"] = Path(p).name
        frames.append(df)
        if cols is not None and dictionary is None:
            dictionary = cols
    if dictionary is not None:
        check_causal(dictionary)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates("phase_id", keep="last")
    return df


def check_causal(dictionary: pd.DataFrame) -> None:
    """Refuse to run if a similarity column is not known at phase start."""
    d = dictionary[dictionary["sheet"] == "Phases"].set_index("column")["timing"]
    bad = [c for c in RAW_COLUMNS if c in d.index and d[c] != "causal"]
    if bad:
        raise SystemExit(f"Columns not known at loading start: {bad}")


# --------------------------------------------------------------------------
# Features and quality flags
# --------------------------------------------------------------------------
def raw_situation(phases: pd.DataFrame) -> pd.DataFrame:
    """Loading rows, situation_start_* columns as numbers, indexed by phase_id."""
    L = phases[phases["phase"] == "loading"].set_index("phase_id")
    return L[[c for c in RAW_COLUMNS]].apply(pd.to_numeric, errors="coerce")


def features_from_raw(R: pd.DataFrame) -> pd.DataFrame:
    """Vectorised feature construction (also used on resampled inputs)."""
    s = lambda c: R[f"situation_start_{c}"]  # noqa: E731
    wood, init = s("wood_15m_m3"), s("wood_15m_initial_m3")
    has_wood = wood > 0
    f = pd.DataFrame(index=R.index)
    f["wood_15m_m3"] = wood
    f["wood_15m_initial_m3"] = init
    f["depletion"] = np.where(init > 0, (1 - wood / init).clip(0, 1), np.nan)
    for a in ("Bollsta", "Tunadal", "Barrmassa"):
        f[f"share_{a.lower()}"] = np.where(has_wood, s(f"wood_{a}_m3") / wood, np.nan)
    f["landing_dist_m"] = s("landing_dist_m")
    f["abs_slope_across"] = s("slope_across").abs()
    f["abs_slope_along"] = s("slope_along").abs()
    f["roughness"] = s("roughness")
    f["wetness"] = s("wetness")
    return f


def build_features(phases: pd.DataFrame) -> pd.DataFrame:
    L = phases[phases["phase"] == "loading"].copy()
    f = features_from_raw(raw_situation(phases))
    f.index = L.index

    flags = []
    for i in L.index:
        r, fl = L.loc[i], []
        if str(r["phase_quality"]) != "clean":
            fl.append("phase not clean")
        if r["situation_start_pose_valid"] != 1:
            fl.append("position invalid")
        if not (f.at[i, "landing_dist_m"] <= MAX_LANDING_M):
            fl.append("landing distance implausible / missing")
        if not (f.at[i, "wood_15m_m3"] > 0):
            fl.append("no wood within reach at start (pile model)")
        if pd.to_numeric(r["situation_start_bunk_m3"], errors="coerce") > MAX_START_BUNK:
            fl.append(f"bunk already {r['situation_start_bunk_m3']:.1f} m³ at loading start")
        if f.loc[i, ["roughness", "wetness"]].isna().any():
            fl.append("terrain missing")
        flags.append("; ".join(fl))
    f["flags"] = flags
    f.insert(0, "phase_id", L["phase_id"])
    f.insert(1, "load_id", L["load_id"])
    f.insert(2, "phase_start", pd.to_datetime(L["phase_start"]))
    f["_source"] = L["_source"]
    return f.set_index("phase_id")


# --------------------------------------------------------------------------
# Similarity
# --------------------------------------------------------------------------
def compare(q: pd.Series, c: pd.Series) -> dict:
    """Per-feature scaled distances, weighted RMS distance, coverage, vetoes."""
    parts, num, den, total_w = [], 0.0, 0.0, sum(ft.weight for ft in FEATURES)
    vetoes = []
    for ft in FEATURES:
        a, b = q[ft.name], c[ft.name]
        if pd.isna(a) or pd.isna(b):
            parts.append((ft, a, b, math.nan))
            continue
        d = abs(a - b) / ft.tol
        parts.append((ft, a, b, d))
        num += ft.weight * d * d
        den += ft.weight
        if d > ft.veto:
            vetoes.append(f"{ft.label} differs by {d:.1f}× tolerance")
    dist = math.sqrt(num / den) if den else math.inf
    return {"distance": dist, "coverage": den / total_w, "vetoes": vetoes, "parts": parts}


def search(feats: pd.DataFrame, query_id: str, top: int = 5,
           include_flagged: bool = False) -> dict:
    if query_id not in feats.index:
        raise SystemExit(f"{query_id} is not a loading phase in the data "
                         f"(loading ids end in '-ld'; try --list)")
    q = feats.loc[query_id]
    out = {"query": query_id, "query_row": q, "query_flags": q["flags"],
           "matches": [], "rejected": []}
    if q["flags"] and not include_flagged:
        out["no_match_reason"] = ("the query itself is unreliable "
                                  f"({q['flags']}); not comparable")
        return out
    for cid, c in feats.drop(index=query_id).iterrows():
        if c["load_id"] == q["load_id"]:
            continue
        if c["flags"] and not include_flagged:
            continue
        r = compare(q, c)
        r["id"], r["row"] = cid, c
        reasons = list(r["vetoes"])
        if r["coverage"] < MIN_COVERAGE:
            reasons.append(f"only {r['coverage']:.0%} of features comparable")
        if r["distance"] > MAX_DISTANCE:
            reasons.append(f"overall distance {r['distance']:.2f} > {MAX_DISTANCE}")
        r["reasons"] = reasons
        (out["rejected"] if reasons else out["matches"]).append(r)
    out["matches"].sort(key=lambda r: r["distance"])
    out["rejected"].sort(key=lambda r: r["distance"])
    out["matches"] = out["matches"][:top]
    if not out["matches"]:
        out["no_match_reason"] = "no candidate is within tolerance"
    return out


# --------------------------------------------------------------------------
# Solution B: probabilistic retrieval (Monte Carlo over measurement error)
# --------------------------------------------------------------------------
# The situation inputs are not exact. Wood comes from a pile model, and terrain
# and landing distance are sampled at one point while loading covers a strip.
# We resample the inputs under an explicit error model and report how often each
# candidate passes the same acceptance rule: P(match).
WOOD_REL_SD = 0.20     # assumed relative error of pile-model wood amounts (lognormal)
TERRAIN = ["landing_dist_m", "slope_across", "slope_along", "roughness", "wetness"]
P_TRUST, P_PLAUSIBLE, P_WEAK = 0.80, 0.50, 0.20


def noise_model(phases: pd.DataFrame, usable: pd.Index, scale: float = 1.0) -> dict:
    """SD per terrain column = spread of (during-loading mean − start value) across
    usable phases. This is calibration at population level: it measures how well a
    start-point value describes the loading strip. It never uses the query's own
    hindsight values."""
    L = phases[phases["phase"] == "loading"].set_index("phase_id").loc[usable]
    sd = {}
    for v in TERRAIN:
        s = pd.to_numeric(L[f"situation_start_{v}"], errors="coerce")
        d = pd.to_numeric(L.get(f"situation_during_{v}"), errors="coerce")
        if "slope" in v:
            s, d = s.abs(), d.abs()
        gap = (d - s).dropna()
        sd[v] = scale * float(gap.std()) if len(gap) >= 5 else math.nan
    sd["wood_rel"] = scale * WOOD_REL_SD
    return sd


def _resample(R: pd.DataFrame, sd: dict, rng) -> pd.DataFrame:
    P = R.copy()
    n = len(P)
    for c in ["wood_15m_m3", "wood_15m_initial_m3", "wood_Tunadal_m3", "wood_Bollsta_m3",
              "wood_Barrmassa_m3"]:
        col = f"situation_start_{c}"
        P[col] = P[col] * np.exp(rng.normal(0, sd["wood_rel"], n) - sd["wood_rel"] ** 2 / 2)
    # remaining wood cannot exceed the initial amount
    P["situation_start_wood_15m_m3"] = np.minimum(P["situation_start_wood_15m_m3"],
                                                  P["situation_start_wood_15m_initial_m3"])
    for v in TERRAIN:
        if not math.isnan(sd[v]):
            col = f"situation_start_{v}"
            P[col] = P[col] + rng.normal(0, sd[v], n)
    P["situation_start_landing_dist_m"] = P["situation_start_landing_dist_m"].clip(lower=0)
    P["situation_start_roughness"] = P["situation_start_roughness"].clip(lower=0)
    P["situation_start_wetness"] = P["situation_start_wetness"].clip(0, 1)
    return P


def _accept_matrix(F: np.ndarray, qi: int) -> np.ndarray:
    """Vectorised version of the acceptance rule in compare()/search()."""
    tol = np.array([ft.tol for ft in FEATURES])
    w = np.array([ft.weight for ft in FEATURES])
    veto = np.array([ft.veto for ft in FEATURES])
    d = np.abs(F - F[qi]) / tol
    valid = ~np.isnan(d)
    wv = np.where(valid, w, 0.0)
    den = wv.sum(1)
    D = np.sqrt(np.where(valid, w * d * d, 0).sum(1) / np.where(den > 0, den, np.nan))
    vetoed = np.where(valid, d > veto, False).any(1)
    return (D <= MAX_DISTANCE) & ~vetoed & (den / w.sum() >= MIN_COVERAGE)


def match_probability(phases: pd.DataFrame, feats: pd.DataFrame, query_id: str,
                      n_draws: int = 1000, seed: int = 0, scale: float = 1.0) -> pd.Series:
    usable = feats.index[feats["flags"] == ""]
    R = raw_situation(phases).loc[usable]
    sd = noise_model(phases, usable, scale)
    qi = R.index.get_loc(query_id)
    rng = np.random.default_rng(seed)
    names = [ft.name for ft in FEATURES]
    hits = np.zeros(len(R))
    for _ in range(n_draws):
        F = features_from_raw(_resample(R, sd, rng))[names].to_numpy(float)
        hits += _accept_matrix(F, qi)
    p = pd.Series(hits / n_draws, index=R.index)
    same_load = feats.loc[usable, "load_id"] == feats.at[query_id, "load_id"]
    return p[~same_load.to_numpy()]


def grade(p: float) -> str:
    return "trust" if p >= P_TRUST else "plausible" if p >= P_PLAUSIBLE else "weak"


def search_probabilistic(phases, feats, query_id, top=5, n_draws=1000, seed=0, scale=1.0):
    res = search(feats, query_id, top=10_000)          # deterministic pass + explanations
    if "no_match_reason" in res and res["query_flags"]:
        return res
    p = match_probability(phases, feats, query_id, n_draws, seed, scale)
    every = res["matches"] + res["rejected"]
    for r in every:
        r["p_match"] = float(p.get(r["id"], 0.0))
    every.sort(key=lambda r: (-r["p_match"], r["distance"]))
    res["matches"] = [r for r in every if r["p_match"] >= P_WEAK][:top]
    res["rejected"] = [r for r in every if r["p_match"] < P_WEAK]
    res["noise"] = noise_model(phases, feats.index[feats["flags"] == ""], scale)
    res["n_draws"] = n_draws
    if res["matches"]:
        res.pop("no_match_reason", None)
    else:
        res["no_match_reason"] = f"no candidate reaches P(match) ≥ {P_WEAK}"
    return res


# --------------------------------------------------------------------------
# Presentation
# --------------------------------------------------------------------------
def _fmt(v, ft: Feature) -> str:
    if pd.isna(v):
        return "–"
    if ft.unit == "m":
        return f"{v:.0f} m"
    if ft.unit == "m³":
        return f"{v:.1f} m³"
    return f"{v:.2f}"


def explain(r: dict) -> list[str]:
    lines = []
    close = [p for p in r["parts"] if not math.isnan(p[3]) and p[3] <= 1]
    far = [p for p in r["parts"] if not math.isnan(p[3]) and p[3] > 1]
    missing = [p[0].label for p in r["parts"] if math.isnan(p[3])]
    if close:
        lines.append("    similar : " + ", ".join(
            f"{ft.label} {_fmt(b, ft)} (query {_fmt(a, ft)})"
            for ft, a, b, _ in sorted(close, key=lambda p: -p[0].weight)))
    if far:
        lines.append("    differs : " + ", ".join(
            f"{ft.label} {_fmt(b, ft)} vs {_fmt(a, ft)} ({d:.1f}× tol)"
            for ft, a, b, d in sorted(far, key=lambda p: -p[3])))
    if missing:
        lines.append("    not compared (missing): " + ", ".join(missing))
    return lines


def print_result(res: dict, show_rejected: int = 3) -> None:
    q = res["query_row"]
    print(f"\nQuery {res['query']}  (load {q['load_id']}, {q['phase_start']:%Y-%m-%d %H:%M})")
    print("  " + ", ".join(f"{ft.label} {_fmt(q[ft.name], ft)}" for ft in FEATURES))
    if res["query_flags"]:
        print(f"  ! flags: {res['query_flags']}")
    if "no_match_reason" in res:
        print(f"\n  NO MATCH: {res['no_match_reason']}")
    prob = "p_match" in (res["matches"] + res["rejected"] + [{}])[0]
    if prob:
        nz = res["noise"]
        print(f"  method: probabilistic, {res['n_draws']} draws; error model: wood ×e^N(0,"
              f"{nz['wood_rel']:.2f}), landing ±{nz['landing_dist_m']:.0f} m, side slope "
              f"±{nz['slope_across']:.3f}, wetness ±{nz['wetness']:.3f} (1 SD)")
    for k, r in enumerate(res["matches"], 1):
        sim = 1 / (1 + r["distance"])
        tag = ""
        if prob:
            tag = (f"  P(match) {r['p_match']:.2f} "
                   f"[{grade(r['p_match'])}]")
        print(f"\n  #{k} {r['id']}  distance {r['distance']:.2f}{tag}  "
              f"(similarity {sim:.2f}, {r['coverage']:.0%} of features compared)"
              f"{'  [' + r['row']['_source'] + ']' if r['row']['_source'] else ''}")
        for line in explain(r):
            print(line)
    if show_rejected and res["rejected"]:
        print("\n  Closest rejected candidates:")
        for r in res["rejected"][:show_rejected]:
            why = (f"P(match) {r['p_match']:.2f}" if prob else "; ".join(r["reasons"]))
            print(f"  x {r['id']}  distance {r['distance']:.2f} — {why}")
            for line in explain(r):
                print(line)


def list_phases(feats: pd.DataFrame) -> None:
    cols = ["load_id", "wood_15m_m3", "depletion", "landing_dist_m", "abs_slope_across",
            "wetness", "flags"]
    with pd.option_context("display.width", 200, "display.max_rows", None,
                           "display.max_colwidth", 70):
        print(feats[cols].round(2).to_string())
    n_ok = (feats["flags"] == "").sum()
    print(f"\n{len(feats)} loading phases, {n_ok} usable, {len(feats) - n_ok} flagged")


def validate(feats: pd.DataFrame, phases: pd.DataFrame) -> None:
    """Sanity check, not used for retrieval: do matched pairs also end up with
    more similar loading outcomes than random pairs of usable phases?"""
    L = phases[phases["phase"] == "loading"].set_index("phase_id")
    m3 = pd.to_numeric(L["outcome_load_m3"], errors="coerce")
    minutes = pd.to_numeric(L["outcome_duration_s"], errors="coerce") / 60
    rate = np.log((minutes / m3).where(m3 > 5))          # log min per m³ loaded
    ok = feats.index[feats["flags"] == ""]
    pairs_match, n_q, n_nomatch = [], 0, 0
    for qid in ok:
        res = search(feats, qid, top=3)
        n_q += 1
        if not res["matches"]:
            n_nomatch += 1
        for r in res["matches"]:
            if not (pd.isna(rate[qid]) or pd.isna(rate[r["id"]])):
                pairs_match.append(abs(rate[qid] - rate[r["id"]]))
    ids = [i for i in ok if not pd.isna(rate[i])]
    pairs_all = [abs(rate[a] - rate[b]) for k, a in enumerate(ids) for b in ids[k + 1:]
                 if feats.at[a, "load_id"] != feats.at[b, "load_id"]]
    rng = np.random.default_rng(0)
    pm, pa = np.array(pairs_match), np.array(pairs_all)
    # permutation test: is the matched-pair mean lower than random pairs of same count?
    if len(pm):
        sims = [rng.choice(pa, len(pm), replace=False).mean() for _ in range(5000)]
        p = (np.sum(np.array(sims) <= pm.mean()) + 1) / (len(sims) + 1)
    print(f"usable queries: {n_q}; with no match: {n_nomatch}")
    if not len(pm):
        print("no matched pairs with outcomes; nothing to compare")
        return
    print(f"|Δ log(loading min per m³)|  matched pairs: median {np.median(pm):.2f}, "
          f"mean {pm.mean():.2f} (n={len(pm)})")
    print(f"                              all pairs    : median {np.median(pa):.2f}, "
          f"mean {pa.mean():.2f} (n={len(pa)})")
    print(f"one-sided permutation p = {p:.3f}  (ratio {math.exp(np.median(pm)):.2f}× "
          f"vs {math.exp(np.median(pa)):.2f}× typical difference)")

    # Check 2: does the start-of-loading snapshot describe the whole loading?
    # Compare hindsight (situation_during_*) values for matched vs all pairs.
    print("\nHindsight check: conditions *during* loading (not used for matching)")
    print(f"  {'column':38s} {'matched median |Δ|':>18s} {'all pairs':>10s} {'p':>7s}")
    matched_pairs = set()
    for qid in ok:
        for r in search(feats, qid, top=3)["matches"]:
            matched_pairs.add(tuple(sorted((qid, r["id"]))))
    all_pairs = [(a, b) for k, a in enumerate(ok) for b in ok[k + 1:]
                 if feats.at[a, "load_id"] != feats.at[b, "load_id"]]
    for col in ["situation_during_wood_15m_m3", "situation_during_landing_dist_m",
                "situation_during_slope_across", "situation_during_wetness"]:
        v = pd.to_numeric(L[col], errors="coerce")
        if "slope" in col:
            v = v.abs()
        dm = np.array([abs(v[a] - v[b]) for a, b in matched_pairs
                       if not (pd.isna(v[a]) or pd.isna(v[b]))])
        da = np.array([abs(v[a] - v[b]) for a, b in all_pairs
                       if not (pd.isna(v[a]) or pd.isna(v[b]))])
        sims = [rng.choice(da, len(dm), replace=False).mean() for _ in range(5000)]
        p = (np.sum(np.array(sims) <= dm.mean()) + 1) / (len(sims) + 1)
        print(f"  {col:38s} {np.median(dm):18.3f} {np.median(da):10.3f} {p:7.3f}")

    # How many matches are simply the previous/next load in the same area?
    adj = 0
    order = feats.sort_values("phase_start").index.tolist()
    pos = {pid: i for i, pid in enumerate(order)}
    for a, b in matched_pairs:
        adj += abs(pos[a] - pos[b]) == 1
    print(f"\n{len(matched_pairs)} distinct matched pairs; {adj} are consecutive loads")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", action="append", required=True,
                    help="xlsx/csv in the CIVA Phases format; repeat to add more files")
    ap.add_argument("--query", help="loading phase id, e.g. 2024-09-18-80-ld")
    ap.add_argument("--top", type=int, default=5)
    ap.add_argument("--rejected", type=int, default=3, help="closest rejected to show")
    ap.add_argument("--include-flagged", action="store_true",
                    help="also search phases with quality flags (not recommended)")
    ap.add_argument("--method", choices=["tolerance", "probabilistic"], default="tolerance",
                    help="tolerance: yes/no rule (A); probabilistic: P(match) under "
                         "measurement error (B)")
    ap.add_argument("--draws", type=int, default=1000, help="Monte Carlo draws (B)")
    ap.add_argument("--noise-scale", type=float, default=1.0,
                    help="multiply the error model (B); 0.5 = trust inputs more")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--list", action="store_true", help="list loading phases and flags")
    ap.add_argument("--validate", action="store_true", help="outcome sanity check")
    a = ap.parse_args(argv)

    phases = load_phases(a.data)
    feats = build_features(phases)
    if a.list:
        list_phases(feats)
    if a.validate:
        validate(feats, phases)
    if a.query and a.method == "probabilistic":
        print_result(search_probabilistic(phases, feats, a.query, a.top, a.draws, a.seed,
                                          a.noise_scale), a.rejected)
    elif a.query:
        print_result(search(feats, a.query, a.top, a.include_flagged), a.rejected)
    if not (a.list or a.validate or a.query):
        ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
