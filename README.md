# CIVA thesis challenge: comparable loading situations

Give the tool one forwarder **loading phase** and it returns the other loading phases that started under similar working conditions. Each match comes with a feature-by-feature explanation. If nothing is close enough, the tool returns **no match**.

Three solutions are provided. Each one answers the question more fully than the one before:

| | Solution | Answers | Run |
|---|---|---|---|
| **A** | Tolerance retrieval | "Which loading phases are similar, and why?" A yes/no rule per feature, with explanations and *no match* | `civa_match.py --query ID` |
| **B** | Probabilistic retrieval | "How sure can we be?" P(match) when the inputs are resampled under a data-calibrated error model | `civa_match.py --query ID --method probabilistic` |
| **C** | Matched method comparison | "What is similarity for?" Matches phases worked with method X to similar phases worked without it, checks covariate balance, then compares outcomes | `civa_balance.py --treatment action_…` |

A and B never use outcomes. C uses outcomes only *after* the matching is fixed. Sections 1–4 cover A, 5 covers B, 6 covers C.

The dataset is not in this repository. Put the workbook at `data/civa_training_dataset.xlsx`; `data/` is git-ignored.

## How to run

```bash
pip install -r requirements.txt            # pandas, numpy, openpyxl
python civa_match.py --data data/civa_training_dataset.xlsx --query 2024-09-17-38-ld
python civa_match.py --data data/civa_training_dataset.xlsx --list       # all loading phases + quality flags
python civa_match.py --data data/civa_training_dataset.xlsx --validate   # sanity checks
./run_demo.sh                                # reproduces everything below into results/ (git-ignored: it prints dataset rows)
```

```bash
python civa_match.py --data data/civa_training_dataset.xlsx --query 2024-09-17-38-ld --method probabilistic
python civa_balance.py --data data/civa_training_dataset.xlsx --treatment action_L01_crane_while_driving
```

Options: `--top N` sets how many matches to show, `--rejected N` sets how many of the closest rejected candidates to show (with the reason), and `--include-flagged` also searches phases that failed the quality checks.

## 1. What makes two loading situations comparable

I use only `situation_start_*` columns, because the Columns sheet marks them `causal` (known when loading starts). The script reads the Columns sheet and stops if a chosen column is not `causal`. The retrieval never uses `situation_during_*` (hindsight), actions, consequences, outcomes or scores.

| Feature (built from `situation_start_…`) | Why it matters for loading | Tolerance | Weight |
|---|---|---|---|
| wood within 15 m now (`wood_15m_m3`) | The main driver: how much the crane can reach without moving | 2.5 m³ (veto beyond 2.5×) | 3 |
| wood within 15 m before forwarding (`wood_15m_initial_m3`) | Stand density along the strip | 4 m³ | 1 |
| share already forwarded = 1 − now/initial | A fresh strip versus picking leftovers | 0.25 | 1 |
| assortment shares Bollsta / Tunadal / Barrmassa | Sorting effort; how many piles fit one load | 0.15 each | 0.5 each |
| distance to landing (`landing_dist_m`) | Sets the trip, and with it how full the operator wants the load | 50 m (veto beyond 2.5×) | 1.5 |
| \|side slope\|, \|slope along\| | Crane and stability work; the heading at loading start is arbitrary, so I use the absolute value | 0.05 / 0.06 | 1 / 0.5 |
| roughness | Moving between loading stops | 0.02 | 0.5 |
| soil wetness (SLU map) | Ground bearing; route constraints | 0.10 | 1 |

**Left out on purpose**
- `target_share`, `nearest_target_m`: these exist only after the work order was linked (17 of 36 usable phases). Using them would split the data into two periods.
- `landing_slots_known`, `stack_located`: these describe how far the landing model had matured, so they act as a clock rather than as a working condition.
- `bunk_m3`: the documentation calls it machine state. I use it only as a quality flag.
- `pose_valid`: it is always 1. `wood_Unclassified`: it is implied by the other three shares.

**Method.** For each feature, d = |query − candidate| / tolerance, so 1.0 means "at the edge of what I'd still call the same". The overall distance is the weighted root mean square of the d values over the features both phases have. A candidate counts as a match when all of these hold:
1. overall distance ≤ 1.0,
2. no feature is beyond its veto (2.5× for wood and landing distance, 3× for the others),
3. at least 70 % of the feature weight could be compared,
4. it belongs to a different load.

Tolerances are set from domain sense, not fitted. With 36 usable phases there is nothing to fit them on.

**Quality gate.** These phases are flagged and excluded both as queries and as candidates:
- no wood within reach at loading start (the pile model saw nothing to load),
- more than 2 m³ already on the bunk when loading starts (top-up or a segmentation error),
- implausible landing distance (26.7 km on 2024-09-17-0),
- missing terrain,
- not clean.

11 of 47 loading phases are flagged; 36 are usable.

## 2. Example queries (`./run_demo.sh` writes them to `results/`)

**A match I'd trust: 2024-09-17-38-ld → 2024-09-17-35-ld (distance 0.53).** Ten of eleven features are within tolerance:
- wood within reach 10.4 vs 10.3 m³,
- 12.0 vs 12.6 m³ before forwarding,
- 13 % vs 18 % already forwarded,
- almost the same assortment mix (0.42/0.37/0.19 vs 0.43/0.28/0.25),
- landing distance 153 vs 147 m,
- flat ground.

Only roughness is 1.5× tolerance. Both loads come from the same evening, both phases pass every quality check, and the match holds when weights and tolerances are perturbed (see below). One caveat: both volumes are estimates (18.4 vs 18.6 m³), so comparing their outcomes is only approximate.

**A candidate I'd reject: 2024-09-18-87-ld vs 2024-09-17-43-ld (distance 1.46).** On wood the two look alike: 7.3 vs 5.5 m³ within reach, and 54 % vs 51 % already forwarded. But 87 is 183 m from the landing on the wettest ground in the dataset (SLU 0.57), while 43 is 37 m from the landing on ground at 0.32. A short trip next to the landing and a long trip over wet ground lead to different decisions about payload and route, so the landing-distance veto rejects it. No other candidate is close either, so **query 87 returns NO MATCH**. That is the right answer: it is a one-off situation in this data.

**Borderline: 2024-09-19-97-ld vs 2024-09-18-80-ld (distance 1.06, rejected).** Wood, landing distance and assortments all match. But 80 starts on a 24 % side slope, the steepest in the data, against 13 %. 80 has no match at all: nothing else in the data was loaded on comparable side slope.

**Unreliable query: 2024-09-19-103-ld** has no wood within reach at loading start according to the pile model, and phase start and end look mis-detected (a 6,650 s loading phase). The tool refuses to match it rather than returning confident nonsense.

Five of the 36 usable queries return no match. The median query has 3 accepted matches (range 0–9).

## 3. It works with more data

```bash
python make_holdout.py data/civa_training_dataset.xlsx      # holds back 4 loading rows
python civa_match.py --data data/base.xlsx --query 2024-09-17-38-ld
python civa_match.py --data data/base.xlsx --data data/extra_loading.xlsx --query 2024-09-17-38-ld
```

`make_holdout.py` removes 17-35, 18-49, 18-76 and 19-91. It writes them to `extra_loading.xlsx` in the same Phases layout (banner row + column-name row). Without them, query 17-38 returns 18-50 (0.82) and 17-36 (0.85). With both files passed via `--data`, the held-back rows rank #1 (17-35, 0.53) and #2 (18-76, 0.63), tagged with the file they came from. A held-back row can also be the query (`results/10_query_new_row.txt`). Any number of `--data` files is accepted, `.xlsx` or `.csv`. A repeated `phase_id` keeps the last copy, so a corrected export overrides the old row. Nothing in the code is tied to the row count.

## 4. How I checked that the matches make sense (`--validate`)

1. **Does the snapshot at loading start describe the whole loading?** I compared matched pairs (top 3 per query) with all pairs on the hindsight `situation_during_*` columns. These columns are not used for matching, so this is an independent check.

   | during loading | matched median \|Δ\| | all pairs | permutation p |
   |---|---|---|---|
   | wood within 15 m | 1.97 m³ | 2.95 m³ | 0.003 |
   | landing distance | 22 m | 36 m | 0.05 |
   | side slope | 0.022 | 0.019 | 0.34 |
   | wetness | 0.055 | 0.049 | 0.45 |

   Wood and distance carry over. **Slope and wetness measured at one point do not**: the machine moves along the strip while loading, and one start point is a poor sample of the ground it loads on.

2. **Stability.** I scaled weights by ×0.5–1.5 and tolerances by ×0.75–1.25 at random, 50 times. The original top match stayed in the top 3 in 95 % of cases.

3. **Outcome check (diagnostic only).** Matched pairs do **not** have more similar loading minutes per m³ than random pairs (median |Δ log| 0.27 vs 0.29, p = 0.57). I don't read this as a failure. The point of finding comparable situations is to expose differences in work method and operator, which is exactly what drives the remaining variation. It does mean the start-of-loading situation explains little of the loading time in this data, so a "similar situation" is necessary but far from sufficient for comparing outcomes.

4. Only 5 of 49 matched pairs are consecutive loads, so the tool is not just finding "the load before".

## 5. Solution B: how sure is a match? (`--method probabilistic`)

Solution A treats the inputs as exact, but they aren't:
- the wood amounts come from a pile model;
- slope, wetness and landing distance are read at the one point where loading starts, while loading covers a whole strip.

B resamples every input and re-applies A's acceptance rule 1,000 times. It reports **P(match)**, graded as follows:

| P(match) | grade |
|---|---|
| ≥ 0.8 | trust |
| ≥ 0.5 | plausible |
| ≥ 0.2 | weak |
| < 0.2 | no match |

**Error model.**
- **Terrain and landing distance:** the noise is calibrated from the data, as the spread of (mean during loading − value at start) across usable phases. That comes to ±53 m landing distance, ±0.059 side slope and ±0.10 wetness (1 SD). It measures how well a start point describes the strip. It is a population-level calibration and never uses the query's own hindsight values.
- **Wood:** a ±20 % lognormal error is *assumed*, because no ground truth exists for the pile model. `--noise-scale` scales the whole error model.

| | median best P(match) per query | queries with a trusted match (P ≥ 0.8) | plausible or better (P ≥ 0.5) | no match (P < 0.2) |
|---|---|---|---|---|
| error model as calibrated | 0.27 | 0 of 36 | 2 of 36 | 12 of 36 |
| error halved (`--noise-scale 0.5`) | 0.70 | 14 of 36 | 30 of 36 | 5 of 36 |

- **Query 17-38:**
  - With the calibrated error, the best candidates are 18-76 (P 0.36) and 17-35 (0.33). Both are *weak*.
  - With the error halved, 17-35 (0.93) and 18-76 (0.88) are *trusted*.
- **Query 18-87:** stays at no match under both error models (best P 0.02).
- **Agreement with A:** for every query that has matches, B's top candidate is one of A's matches (31/31). So B doesn't change *who* is most similar. It changes how much to trust it.

**What this means.** The tolerances are about the same size as the uncertainty in the start-point inputs. With today's data, no two strips can be *certified* comparable. The best candidates are clear, but they are still uncertain. Halving the input uncertainty, for example by summarising terrain over the strip instead of at a point, turns most queries from weak to trusted matches. This puts a number on the most valuable data improvement in section 8.

## 6. Solution C: comparing work methods in comparable situations (`civa_balance.py`)

The reason to find similar situations is to judge whether one way of working beats another. Situation confounds that comparison, so C treats it as a matching problem from causal inference:
- **Split:** phases are split at the median of a work-method column ("treated" = above the median).
- **Match:** each treated phase is matched to its nearest control by A's distance, with replacement, with caliper D ≤ 1 and the vetoes applied.
- **Check balance:** covariate balance is checked with standardised mean differences (SMD).
- **Compare outcomes:** only if balance is acceptable are the outcomes compared within pairs, with a bootstrap 95 % CI.

**Crane use while driving (`action_L01_crane_while_driving` > 0.29).** 15 of 18 treated phases are matched, using 7 distinct controls.

| feature | SMD before | after |
|---|---|---|
| distance to landing | −0.96 | −0.09 |
| wood within reach | 0.68 | −0.04 |
| wetness | 0.59 | 0.10 |
| slope along heading | −0.04 | −0.41 |

- **Before matching:** the operator loaded on the move more often close to the landing, with more wood in reach and on wetter ground. A naive comparison would credit or blame the method for those conditions.
- **After matching:** the main confounders are balanced. Only slope along the heading is worse, and that is the point-sampled feature already shown to be unreliable.
- **Outcomes (treated − control):**
  - loading min/m³: +0.11 log, CI [−0.11, 0.35];
  - duration: −3.4 min, CI [−8.6, 1.3];
  - new ground: −114 m², CI [−247, 34].
- **Reading:** no difference is detectable, and with 15 pairs over 7 reused controls, only large effects could be. Matching also changes the naive estimate of new ground driven from −57 to −114 m². Confounding matters.

**Loading from both sides (`action_L04_both_sides_share` > 0.24).** Matching makes terrain balance *worse* (roughness SMD 0.28 → 0.93, slope along 0.73 → 0.88). This dataset has no controls in comparable terrain, so the method **cannot be evaluated here**. C says so instead of reporting an outcome difference.

## 7. Shortcomings of the data

- **Very few comparable phases.** There are 47 loading phases from one machine, one site and three days. 11 fail basic checks, and the median query has 3 acceptable matches. Any comparison of methods within a group rests on 1–5 loads.
- **The situation is a point snapshot.** All `situation_start_*` values describe the machine's position at one instant. Loading spans several stops along a strip, which is why slope and wetness fail the hindsight check. Wood "within 15 m" also ignores where the next stops will be.
- **Wood amounts are modelled, not measured.** The pile model gives 0 m³ within reach at the start of 7 loading phases. At least 4 of these still ended with 17–25 m³ loaded (bunk change or forwarder report). Either the model is incomplete there or the phase boundaries are off.
- **Phase segmentation problems.** Several phases start with 25 m³ already on the bunk, which is the bunk estimate's maximum. Some loading phases last 1.1–2.7 h (17-0, 19-103, 19-105), which suggests breaks or a missed phase boundary.
- **Load volumes are often estimated.** 19 of 36 usable phases have `outcome_load_m3_estimated = TRUE`, and the bunk estimate saturates at 25 m³. Any outcome comparison inherits this noise.
- **Columns that exist for only part of the data.** Work-order columns (`target_share`, `nearest_target_m`) appear only from the afternoon of 18 Sep. Landing-model columns grow over time, so they act as a clock.
- **Bad positions.** One landing distance is 26.7 km, a position glitch.
- **Input uncertainty is as large as the tolerances** (Solution B). Under a data-calibrated error model, the median best match passes only 27 % of the time.
- **Too few controls per method** (Solution C). Matching reuses 7 controls for 15 treated phases. For loading from both sides, no balanced comparison exists at all.
- **Things that cannot be compared.** There is one operator, one machine, one stand and one season. Everything is confounded with time of day and with how far the felling area had been worked.

## 8. What would make comparisons more reliable

- **Describe the whole loading area, not a point.** Wood volume, slope and wetness summarised over the strip the operator is about to load, using the planned or known strip geometry, for example the wood within 15 m of the next 50 m of trail. That would be known beforehand and far more representative. Solution B estimates the gain: halving the input uncertainty raises the median best P(match) from 0.27 to 0.70, and the number of queries with a trusted match from 0 to 14 of 36.
- **Measured wood.** Harvester production files (StanForD .hpr) with log positions per assortment, so the pile model can be checked against what was actually cut.
- **Per-stop data.** Crane-cycle and stop positions, so loading can be compared stop by stop instead of phase by phase. That gives many more comparable units.
- **Reliable volumes.** Forwarder reports (or crane scale weights) for every load.
- **More variation.** Several operators, machines and sites, and weather and soil moisture on the day (not just the static SLU prior). Then the "same situation, different method" comparisons have enough members.
- **Work order from the start,** so target-assortment features are available for every phase.

## Files

| file | what |
|---|---|
| `civa_match.py` | Solutions A and B: loading, features, quality flags, retrieval, P(match), explanations, validation |
| `civa_balance.py` | Solution C: matched comparison of work methods with balance diagnostics |
| `make_holdout.py` | splits the workbook into `base.xlsx` + `extra_loading.xlsx` (same format) |
| `run_demo.sh` | reproduces every result into `results/` |
| `report/` | the same write-up as LaTeX and PDF |
