# WC Super-Sub Rate Advantage v2 — Game-State-Controlled Analysis

**Finding (REVISED GREEN):** World Cup substitutes score at ~2× the per-minute rate of starters even within the same scoreline stratum (Trailing/Tied/Leading). Controlling for game state does NOT eliminate the advantage — it is not purely a deployment artifact.

## Key Results (WC 1982–2018, regulation only)

| Stratum | Rate Ratio | 95% CI | p-value |
|---|---|---|---|
| Trailing | 1.93× | 1.44–2.57 | <0.001 |
| Tied | 1.92× | 1.43–2.58 | <0.001 |
| Leading | 3.09× | 2.38–4.01 | <0.001 |
| **CMH pooled** | — | — | **<0.001** |

WC 2022 (StatsBomb): rate_ratio = 2.07× (29 sub goals / 165 total)

## Fixes Applied
1. **ET accounting**: goals restricted to `minute_regulation ≤ 90` → WC-1970 corrects to 0.768× (below null)
2. **Scoreline stratification**: sub minutes allocated to entry-time stratum; goal strata from pre-goal scoreline
3. **WC 2022**: StatsBomb open data (competition_id=43) — confirms pattern

## Reproduce

```bash
# Data: clone boxwheel/wc-truth-players for joshfjelstul CSVs
pip install pandas matplotlib scipy statsbombpy
python3 src/analyze_v2.py     # → artifacts/v2_results.json
python3 src/hero_chart_v2.py  # → artifacts/hero_v2_stratified.{png,svg}
```

## Files
- `src/analyze_v2.py` — full analysis (Fix 1 + Fix 2 + Fix 3)
- `src/hero_chart_v2.py` — two-panel hero chart
- `artifacts/v2_results.json` — all numbers, CIs, CMH
- `artifacts/hero_v2_stratified.{png,svg}` — hero chart @ 200dpi
- `artifacts/wc2022_statsbomb.json` — WC 2022 sensitivity
- `artifacts/run.json` — full reproducibility record
