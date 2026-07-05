"""
Super-Sub Rate Advantage v2: Game-State-Controlled Analysis
WC 1982-2018, regulation time only (minute_regulation <= 90).

Fixes:
  1. ET accounting: goals restricted to minute_regulation <= 90
  2. Scoreline-stratified analysis: classify goals + minutes by game state
     (Trailing / Tied / Leading at time of goal/minute)
"""

import json
import math
import numpy as np
import pandas as pd
from pathlib import Path
from scipy import stats

DATA = Path("/home/user/research/wc-truth-players/data/world-cup-database")
ARTIFACTS = Path("/home/user/research/wc-truth-players-v2/artifacts")
ARTIFACTS.mkdir(exist_ok=True)

# WC 1982-2018 (regulation subs existed; each has adequate n)
TARGET_TOURNAMENTS = {
    "WC-1982", "WC-1986", "WC-1990", "WC-1994",
    "WC-1998", "WC-2002", "WC-2006", "WC-2010",
    "WC-2014", "WC-2018",
}
ALL_TOURNAMENTS = [
    "WC-1970", "WC-1974", "WC-1978",
    "WC-1982", "WC-1986", "WC-1990", "WC-1994",
    "WC-1998", "WC-2002", "WC-2006", "WC-2010",
    "WC-2014", "WC-2018",
]

# ─── Load data ────────────────────────────────────────────────────────────────
goals_raw = pd.read_csv(DATA / "goals.csv")
subs_raw = pd.read_csv(DATA / "substitutions.csv")
apps_raw = pd.read_csv(DATA / "player_appearances.csv")
matches_raw = pd.read_csv(DATA / "matches.csv")

print(f"Loaded: {len(goals_raw)} goals, {len(subs_raw)} sub events, "
      f"{len(apps_raw)} appearances, {len(matches_raw)} matches")

# ─── FIX 1: ET Accounting ─────────────────────────────────────────────────────
# Goals restricted to regulation only
goals_reg = goals_raw[
    (goals_raw["minute_regulation"] <= 90) &
    (goals_raw["own_goal"] == 0)
].copy()

print(f"\nFix 1 – Regulation goals (excl. own goals, ET): {len(goals_reg)}")

# Filter substitutions to coming-on events; restrict to minute <= 90
subs_on = subs_raw[
    (subs_raw["coming_on"] == 1) &
    (subs_raw["minute_regulation"] <= 90)
].copy()

# ─── Build per-match running scoreline (home_goals, away_goals) ──────────────
def build_scoreline(match_goals):
    """
    Returns a list of (minute, home_delta, away_delta) sorted by minute.
    home_delta: +1 if home team scored (+OG by away), -1 never (goals only positive)
    """
    events = []
    for _, g in match_goals.iterrows():
        m = int(g["minute_regulation"])
        is_own = int(g["own_goal"]) == 1
        is_home_scorer = int(g["home_team"]) == 1
        if not is_own:
            if is_home_scorer:
                events.append((m, 1, 0))   # home scores
            else:
                events.append((m, 0, 1))   # away scores
        else:
            if is_home_scorer:
                events.append((m, 0, 1))   # home OG → away gets the goal
            else:
                events.append((m, 1, 0))   # away OG → home gets the goal
    return sorted(events, key=lambda x: x[0])


def scoreline_at(events, t):
    """Cumulative (home_goals, away_goals) at end of minute t."""
    h, a = 0, 0
    for (m, dh, da) in events:
        if m <= t:
            h += dh
            a += da
        else:
            break
    return h, a


# Build scoreline events per match (using ALL goals including ET for scoreline tracking)
goals_all_no_og = goals_raw[goals_raw["own_goal"] == 0].copy()
goals_with_og = goals_raw.copy()  # includes own goals for scoreline reconstruction

match_scoreline_events = {}
for match_id, grp in goals_with_og.groupby("match_id"):
    match_scoreline_events[match_id] = build_scoreline(grp)

# ─── Classify player type (sub vs starter) per match ─────────────────────────
# apps_raw: substitute=1 means they came on as a sub
sub_set = set(zip(apps_raw[apps_raw["substitute"] == 1]["match_id"],
                  apps_raw[apps_raw["substitute"] == 1]["player_id"]))

# ─── Build sub-on lookup: (match_id, player_id) → minute_on, home_team flag ──
# subs_on already filtered to coming_on=1 and minute <= 90
sub_on_lookup = {}
for _, row in subs_on.iterrows():
    key = (row["match_id"], row["player_id"])
    sub_on_lookup[key] = {
        "minute_on": int(row["minute_regulation"]),
        "team_id": row["team_id"],
        "home_team": int(row["home_team"]),
        "tournament_id": row["tournament_id"],
    }

# ─── FIX 1 revisited: Per-tournament rate_ratio (corrected, all 13 tournaments)
print("\n=== FIX 1: Corrected Per-Tournament Rate Ratios (regulation goals only) ===")
corrected_table = []
for tid in ALL_TOURNAMENTS:
    t_goals = goals_reg[goals_reg["tournament_id"] == tid]
    t_subs_on = subs_on[subs_on["tournament_id"] == tid]
    t_apps = apps_raw[apps_raw["tournament_id"] == tid]
    t_matches = matches_raw[matches_raw["tournament_id"] == tid]

    n_matches = len(t_matches)
    total_goals = len(t_goals)
    if total_goals == 0:
        continue

    # Sub goals = goals scored by players who appeared as subs in that match
    sub_goal_mask = t_goals.apply(
        lambda r: (r["match_id"], r["player_id"]) in sub_set, axis=1
    )
    sub_goals = sub_goal_mask.sum()
    starter_goals = total_goals - sub_goals

    # Minutes: sub = from sub-on to 90; starters = from 0 to sub-off or 90
    # Use subs_on for sub minutes
    sub_minutes = sum(
        max(0, 90 - int(row["minute_regulation"]))
        for _, row in t_subs_on.iterrows()
    )
    # Starter minutes per match = sum of starter appearances
    # Each match: starters play from 0 to their substitution minute or 90
    # Use apps + subs_raw to compute
    going_off = subs_raw[
        (subs_raw["tournament_id"] == tid) & (subs_raw["going_off"] == 1)
    ]
    off_lookup = dict(zip(
        zip(going_off["match_id"], going_off["player_id"]),
        going_off["minute_regulation"]
    ))
    starter_apps = t_apps[t_apps["starter"] == 1]
    starter_minutes = 0
    for _, row in starter_apps.iterrows():
        key = (row["match_id"], row["player_id"])
        off_min = off_lookup.get(key, 90)
        starter_minutes += max(0, min(90, off_min))

    total_minutes = sub_minutes + starter_minutes
    if total_minutes == 0 or starter_minutes == 0:
        continue

    sub_rate = sub_goals / sub_minutes if sub_minutes > 0 else 0
    starter_rate = starter_goals / starter_minutes if starter_minutes > 0 else 0
    rate_ratio = sub_rate / starter_rate if starter_rate > 0 else float("nan")

    corrected_table.append({
        "tournament_id": tid,
        "n_matches": n_matches,
        "total_goals": total_goals,
        "sub_goals": int(sub_goals),
        "starter_goals": int(starter_goals),
        "sub_minutes": int(sub_minutes),
        "starter_minutes": int(starter_minutes),
        "sub_rate_per90": round(sub_rate * 90, 4),
        "starter_rate_per90": round(starter_rate * 90, 4),
        "rate_ratio": round(rate_ratio, 4),
    })
    print(f"  {tid}: rate_ratio={rate_ratio:.3f}, sub_goals={sub_goals}/{total_goals}, "
          f"sub_min={sub_minutes}, starter_min={starter_minutes}")

# ─── FIX 2: Scoreline-Stratified Analysis (core of v2) ───────────────────────
print("\n=== FIX 2: Scoreline-Stratified Analysis (WC 1982-2018) ===")

# Filter to target tournaments
goals_target = goals_reg[goals_reg["tournament_id"].isin(TARGET_TOURNAMENTS)].copy()
subs_target = subs_on[subs_on["tournament_id"].isin(TARGET_TOURNAMENTS)].copy()
apps_target = apps_raw[apps_raw["tournament_id"].isin(TARGET_TOURNAMENTS)].copy()
matches_target = matches_raw[matches_raw["tournament_id"].isin(TARGET_TOURNAMENTS)].copy()

print(f"Target: {len(matches_target)} matches, {len(goals_target)} regulation goals, "
      f"{len(subs_target)} sub-on events")

def stratum_label(deficit):
    if deficit < 0:
        return "Trailing"
    elif deficit == 0:
        return "Tied"
    else:
        return "Leading"


# ── A. Classify goals by scoreline at time of goal ───────────────────────────
# For each goal, determine the scoreline BEFORE this goal minute
# (i.e., cumulative goals up to minute-1, then this goal happens)
# We use minute_regulation of the goal. Use events up to minute-1 to get pre-goal state.

goal_strata = []
for _, g in goals_target.iterrows():
    match_id = g["match_id"]
    goal_min = int(g["minute_regulation"])
    is_home_scorer = int(g["home_team"]) == 1
    is_sub = (match_id, g["player_id"]) in sub_set

    events = match_scoreline_events.get(match_id, [])
    # Scoreline BEFORE this goal: use goals up to goal_min - 1
    # (if two goals same minute, this approximation may swap order — acceptable)
    h, a = scoreline_at(events, goal_min - 1)

    if is_home_scorer:
        deficit = h - a  # home team's perspective
    else:
        deficit = a - h  # away team's perspective

    stratum = stratum_label(deficit)
    goal_strata.append({
        "match_id": match_id,
        "player_id": g["player_id"],
        "minute": goal_min,
        "is_sub": is_sub,
        "stratum": stratum,
        "deficit": deficit,
        "tournament_id": g["tournament_id"],
    })

goals_df = pd.DataFrame(goal_strata)
print("\nGoal distribution by player type × stratum:")
print(goals_df.groupby(["is_sub", "stratum"]).size().unstack(fill_value=0))


# ── B. Sub minutes — allocated to entry-time stratum ─────────────────────────
sub_minutes_by_stratum = {"Trailing": 0, "Tied": 0, "Leading": 0}
sub_entries_by_stratum = {"Trailing": 0, "Tied": 0, "Leading": 0}

for _, row in subs_target.iterrows():
    match_id = row["match_id"]
    t_sub = int(row["minute_regulation"])
    is_home = int(row["home_team"]) == 1

    events = match_scoreline_events.get(match_id, [])
    h, a = scoreline_at(events, t_sub - 1)  # scoreline before sub enters

    deficit = (h - a) if is_home else (a - h)
    stratum = stratum_label(deficit)

    minutes = max(0, 90 - t_sub)
    sub_minutes_by_stratum[stratum] += minutes
    sub_entries_by_stratum[stratum] += 1

print(f"\nSub entries by stratum: {sub_entries_by_stratum}")
print(f"Sub minutes by stratum: {sub_minutes_by_stratum}")


# ── C. Starter minutes — time-varying scoreline per minute bin ────────────────
# Build going_off lookup for target tournaments
going_off_target = subs_raw[
    (subs_raw["tournament_id"].isin(TARGET_TOURNAMENTS)) &
    (subs_raw["going_off"] == 1)
]
off_lookup_target = {}
for _, row in going_off_target.iterrows():
    key = (row["match_id"], row["player_id"])
    off_lookup_target[key] = int(row["minute_regulation"])

# For each match, for each minute t in [1, 90]:
#   compute scoreline at t-1 → stratum for that minute
#   for each starter still on the field at minute t, add 1 minute to their team's stratum
starter_minutes_by_stratum = {"Trailing": 0, "Tied": 0, "Leading": 0}

starter_apps_target = apps_target[apps_target["starter"] == 1].copy()

# Group starters by match
match_starter_groups = starter_apps_target.groupby("match_id")

print("\nComputing starter minutes (time-varying scoreline)...")
processed = 0
for match_id, starters_in_match in match_starter_groups:
    events = match_scoreline_events.get(match_id, [])

    # Build off-minute for each starter
    starter_off = {}
    for _, row in starters_in_match.iterrows():
        pid = row["player_id"]
        key = (match_id, pid)
        off_min = off_lookup_target.get(key, 90)
        starter_off[pid] = min(90, off_min)

    # For each minute bin [t, t+1), where t from 0 to 89:
    # Starters on field: off_min > t (i.e., they play at least through minute t)
    # Scoreline at start of minute t: use goals up to t-1 (or 0 for t=0)
    # Each home starter contributes from home perspective; away from away perspective

    # Separate starters by home/away
    home_starters = {}
    away_starters = {}
    for _, row in starters_in_match.iterrows():
        pid = row["player_id"]
        if int(row["home_team"]) == 1:
            home_starters[pid] = starter_off[pid]
        else:
            away_starters[pid] = starter_off[pid]

    for t in range(90):
        h, a = scoreline_at(events, t)  # scoreline at end of minute t (start of t+1)
        # For minute bin t → t+1:
        # deficit from home perspective
        home_deficit = h - a
        away_deficit = a - h

        home_stratum = stratum_label(home_deficit)
        away_stratum = stratum_label(away_deficit)

        # Count home starters on field at minute t+1 (off_min > t)
        n_home = sum(1 for off in home_starters.values() if off > t)
        n_away = sum(1 for off in away_starters.values() if off > t)

        starter_minutes_by_stratum[home_stratum] += n_home
        starter_minutes_by_stratum[away_stratum] += n_away

    processed += 1
    if processed % 100 == 0:
        print(f"  {processed}/{len(match_starter_groups)} matches processed...")

print(f"\nStarter minutes by stratum: {starter_minutes_by_stratum}")


# ── D. Goals per stratum (from goals_df) ─────────────────────────────────────
sub_goals_by_stratum = goals_df[goals_df["is_sub"]].groupby("stratum").size().to_dict()
starter_goals_by_stratum = goals_df[~goals_df["is_sub"]].groupby("stratum").size().to_dict()

for s in ["Trailing", "Tied", "Leading"]:
    sub_goals_by_stratum.setdefault(s, 0)
    starter_goals_by_stratum.setdefault(s, 0)

print(f"\nSub goals by stratum: {sub_goals_by_stratum}")
print(f"Starter goals by stratum: {starter_goals_by_stratum}")


# ── E. Rate ratios + confidence intervals ────────────────────────────────────
print("\n=== Rate Ratios by Stratum ===")
strata_results = {}
for s in ["Trailing", "Tied", "Leading"]:
    sg = sub_goals_by_stratum[s]
    stg = starter_goals_by_stratum[s]
    sm = sub_minutes_by_stratum[s]
    stm = starter_minutes_by_stratum[s]

    sub_rate = sg / sm if sm > 0 else 0
    starter_rate = stg / stm if stm > 0 else 0

    if sub_rate == 0 or starter_rate == 0:
        rr = float("nan")
        ci_lo, ci_hi = float("nan"), float("nan")
        p_val = 1.0
    else:
        rr = sub_rate / starter_rate
        # Log-ratio CI (normal approximation)
        log_rr = math.log(rr)
        se_log_rr = math.sqrt(1/sg + 1/stg)
        ci_lo = math.exp(log_rr - 1.96 * se_log_rr)
        ci_hi = math.exp(log_rr + 1.96 * se_log_rr)

        # Fisher's exact on goal counts proportional to minutes
        # We test: (sub_goals, sub_non_goals) vs (starter_goals, starter_non_goals)
        # where non-goals are in units of 90-minute goals-against opportunity
        # Use raw counts directly as Fisher's exact input
        # This tests whether goal rate differs given the minutes allocation
        # A proper rate test: treat total minutes as exposure; compare proportions
        # Approximate: use Poisson test on goal rates
        result = stats.fisher_exact([[sg, sm], [stg, stm]], alternative="greater")
        p_val = result.pvalue

    sub_gp90 = sub_rate * 90
    starter_gp90 = starter_rate * 90

    strata_results[s] = {
        "sub_goals": sg,
        "starter_goals": stg,
        "sub_minutes": sm,
        "starter_minutes": stm,
        "sub_gp90": round(sub_gp90, 4),
        "starter_gp90": round(starter_gp90, 4),
        "rate_ratio": round(rr, 4) if not math.isnan(rr) else None,
        "ci_lo": round(ci_lo, 4) if not math.isnan(ci_lo) else None,
        "ci_hi": round(ci_hi, 4) if not math.isnan(ci_hi) else None,
        "p_value_fisher": round(p_val, 4),
    }
    print(f"  {s}: rate_ratio={rr:.3f} (CI: {ci_lo:.3f}–{ci_hi:.3f}), "
          f"p={p_val:.4f}, sub_goals={sg}, starter_goals={stg}")


# ── F. Cochran-Mantel-Haenszel test (pooled across strata) ───────────────────
# CMH: tests whether sub vs starter goal rate is consistent across strata
# Using 2x2 tables per stratum: [[sub_goals, sub_min], [starter_goals, starter_min]]
print("\n=== Cochran-Mantel-Haenszel Pooled Test ===")

cmh_tables = []
for s in ["Trailing", "Tied", "Leading"]:
    sg = sub_goals_by_stratum[s]
    stg = starter_goals_by_stratum[s]
    sm = sub_minutes_by_stratum[s]
    stm = starter_minutes_by_stratum[s]
    # 2x2: rows=player type, cols=goal/no-goal (treating minutes as exposure denominator)
    # For CMH on rate data, we use the standard approach
    cmh_tables.append(np.array([[sg, sm - sg], [stg, stm - stg]]))

# Manual CMH statistic
cmh_num = 0
cmh_denom = 0
for t in cmh_tables:
    n = t.sum()
    if n == 0:
        continue
    a = t[0, 0]
    r1 = t[0, :].sum()
    c1 = t[:, 0].sum()
    ea = r1 * c1 / n
    var_a = r1 * (n - r1) * c1 * (n - c1) / (n**2 * (n - 1)) if n > 1 else 0
    cmh_num += a - ea
    cmh_denom += var_a

cmh_stat = cmh_num**2 / cmh_denom if cmh_denom > 0 else 0
cmh_p = 1 - stats.chi2.cdf(cmh_stat, df=1)
print(f"  CMH χ² = {cmh_stat:.3f}, p = {cmh_p:.4f}")


# ── G. Deployment context (panel B data) ─────────────────────────────────────
total_sub_entries = sum(sub_entries_by_stratum.values())
total_starter_min = sum(starter_minutes_by_stratum.values())

deployment = {}
for s in ["Trailing", "Tied", "Leading"]:
    deployment[s] = {
        "pct_sub_entries": round(100 * sub_entries_by_stratum[s] / total_sub_entries, 1),
        "pct_starter_minutes": round(100 * starter_minutes_by_stratum[s] / total_starter_min, 1),
        "sub_entries": sub_entries_by_stratum[s],
        "starter_minutes": starter_minutes_by_stratum[s],
    }
    print(f"  {s}: {deployment[s]['pct_sub_entries']:.1f}% of sub entries, "
          f"{deployment[s]['pct_starter_minutes']:.1f}% of starter minutes")


# ── H. Verdict ────────────────────────────────────────────────────────────────
n_sig_above = sum(
    1 for s, r in strata_results.items()
    if r["rate_ratio"] is not None and r["rate_ratio"] > 1.3 and r["p_value_fisher"] < 0.05
)
n_null = sum(
    1 for s, r in strata_results.items()
    if r["rate_ratio"] is not None and r["rate_ratio"] <= 1.1
)

if n_sig_above >= 2:
    verdict = "REVISED GREEN — sub advantage survives game-state control"
elif n_null == 3:
    verdict = "RED — advantage fully explained by game-state deployment"
else:
    # Check if only Trailing is significant
    trailing_sig = (strata_results["Trailing"]["rate_ratio"] or 0) > 1.5 and \
                   strata_results["Trailing"]["p_value_fisher"] < 0.05
    tied_null = (strata_results["Tied"]["rate_ratio"] or 1) <= 1.1
    leading_null = (strata_results["Leading"]["rate_ratio"] or 1) <= 1.1
    if trailing_sig and tied_null and leading_null:
        verdict = "NARROWED GREEN — sub advantage only in Trailing games"
    else:
        verdict = "RED — no stratum clears the advantage threshold (rate_ratio ≤ 1.3)"

print(f"\n{'='*60}")
print(f"VERDICT: {verdict}")
print(f"CMH overall p = {cmh_p:.4f}")
print(f"{'='*60}")


# ── I. Save results JSON ──────────────────────────────────────────────────────
results = {
    "experiment": "Super-Sub Rate Advantage v2 — Game-State Controlled",
    "scope": "WC 1982-2018, regulation only (minute_regulation <= 90)",
    "n_matches": int(len(matches_target)),
    "n_regulation_goals": int(len(goals_target)),
    "n_sub_entries": int(len(subs_target)),
    "corrected_per_tournament": corrected_table,
    "strata_results": strata_results,
    "deployment_context": deployment,
    "cmh_chi2": round(float(cmh_stat), 4),
    "cmh_p": round(float(cmh_p), 4),
    "verdict": verdict,
    "sub_entries_by_stratum": sub_entries_by_stratum,
}

with open(ARTIFACTS / "v2_results.json", "w") as f:
    json.dump(results, f, indent=2)

print(f"\nResults saved to {ARTIFACTS / 'v2_results.json'}")
print("\nDone with analysis. Now run hero_chart_v2.py")
