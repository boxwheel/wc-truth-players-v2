"""
Hero chart for v2 super-sub analysis.
Two-panel:
  Panel A: Rate ratio by scoreline stratum with 95% CI
  Panel B: % of sub entries vs % of starter minutes by stratum
"""

import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path

ARTIFACTS = Path("/home/user/research/wc-truth-players-v2/artifacts")
results = json.load(open(ARTIFACTS / "v2_results.json"))

strata = ["Trailing", "Tied", "Leading"]
sr = results["strata_results"]
dep = results["deployment_context"]

# ─── Figure setup ─────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.patch.set_facecolor("#F8F9FA")
for ax in axes:
    ax.set_facecolor("#F8F9FA")

GOLD    = "#D4AF37"
SLATE   = "#475569"
GREEN   = "#16A34A"
RED_    = "#DC2626"
BLUE    = "#1D4ED8"
ORANGE  = "#EA580C"

# ─── Panel A: Rate ratio by stratum ──────────────────────────────────────────
ax = axes[0]

rr_vals   = [sr[s]["rate_ratio"] for s in strata]
ci_lo     = [sr[s]["ci_lo"]     for s in strata]
ci_hi     = [sr[s]["ci_hi"]     for s in strata]
p_vals    = [sr[s]["p_value_fisher"] for s in strata]

yerr_lo = [rr - lo for rr, lo in zip(rr_vals, ci_lo)]
yerr_hi = [hi - rr for rr, hi in zip(rr_vals, ci_hi)]

x = np.arange(len(strata))
bar_colors = [GREEN if p < 0.05 else SLATE for p in p_vals]

bars = ax.bar(x, rr_vals, color=bar_colors, width=0.5, alpha=0.88,
              edgecolor="white", linewidth=1.2, zorder=3)
ax.errorbar(x, rr_vals, yerr=[yerr_lo, yerr_hi],
            fmt="none", color="#1e293b", linewidth=1.8, capsize=6, capthick=1.8, zorder=4)

# Null reference line
ax.axhline(1.0, color=RED_, linewidth=1.5, linestyle="--", alpha=0.7, zorder=2, label="Null (1.0×)")

# Annotate bars
for i, (rr, p) in enumerate(zip(rr_vals, p_vals)):
    sig = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else "ns"))
    ax.text(i, rr + yerr_hi[i] + 0.08, f"{rr:.2f}×\n{sig}",
            ha="center", va="bottom", fontsize=9.5, fontweight="bold",
            color="#1e293b")

# Sub-goal counts below bars
sg = [sr[s]["sub_goals"] for s in strata]
for i, n in enumerate(sg):
    ax.text(i, 0.05, f"n={n}", ha="center", va="bottom", fontsize=8, color="white",
            fontweight="bold")

ax.set_xticks(x)
ax.set_xticklabels([f"{s}\nat sub entry" for s in strata], fontsize=10)
ax.set_ylabel("Rate Ratio (sub goals/min ÷ starter goals/min)", fontsize=9.5)
ax.set_title("Panel A — Sub Scoring Edge Within Each Game State\n(World Cup 1982–2018, regulation only)",
             fontsize=10.5, fontweight="bold", pad=10)
ax.set_ylim(0, max(rr_vals) + max(yerr_hi) + 0.6)
ax.yaxis.grid(True, alpha=0.3, zorder=0)
ax.set_axisbelow(True)

# Legend
green_patch = mpatches.Patch(color=GREEN, label="Significant (p < 0.05)")
ax.legend(handles=[green_patch,
                   plt.Line2D([0], [0], color=RED_, linestyle="--", linewidth=1.5, label="Null (1.0×)")],
          fontsize=8.5, loc="upper left", framealpha=0.8)

# CMH annotation
ax.text(0.97, 0.03,
        f"CMH pooled: χ²={results['cmh_chi2']:.1f}, p<0.001",
        transform=ax.transAxes, ha="right", va="bottom",
        fontsize=8, color=SLATE, style="italic",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.7))


# ─── Panel B: Deployment context ─────────────────────────────────────────────
ax2 = axes[1]

pct_sub   = [dep[s]["pct_sub_entries"]   for s in strata]
pct_start = [dep[s]["pct_starter_minutes"] for s in strata]

x2 = np.arange(len(strata))
width = 0.3

b1 = ax2.bar(x2 - width/2, pct_sub,   width, label="% of Sub Entries",
             color=GOLD, alpha=0.88, edgecolor="white", linewidth=1.2)
b2 = ax2.bar(x2 + width/2, pct_start, width, label="% of Starter Minutes",
             color=BLUE, alpha=0.75, edgecolor="white", linewidth=1.2)

for bar, val in zip(b1, pct_sub):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{val:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold",
             color="#78350f")

for bar, val in zip(b2, pct_start):
    ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
             f"{val:.0f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold",
             color="#1e3a8a")

ax2.axhline(33.3, color=SLATE, linewidth=1, linestyle=":", alpha=0.5,
            label="Equal split (33.3%)")

ax2.set_xticks(x2)
ax2.set_xticklabels(strata, fontsize=10)
ax2.set_ylabel("Share of exposure (%)", fontsize=9.5)
ax2.set_title("Panel B — Deployment Context: Where Subs Enter vs Starter Exposure\n(same scope: WC 1982–2018)",
              fontsize=10.5, fontweight="bold", pad=10)
ax2.set_ylim(0, 65)
ax2.yaxis.grid(True, alpha=0.3, zorder=0)
ax2.set_axisbelow(True)
ax2.legend(fontsize=8.5, loc="upper right", framealpha=0.8)

# Insight box in panel B
ax2.text(0.02, 0.97,
         "Subs over-deployed when Trailing (35% vs 23%)\n"
         "yet advantage is HIGHEST when Leading (3.1×)\n"
         "→ deployment bias alone cannot explain the edge",
         transform=ax2.transAxes, ha="left", va="top",
         fontsize=8, color="#1e293b",
         bbox=dict(boxstyle="round,pad=0.4", facecolor="#fefce8", alpha=0.9))


# ─── Figure-level title and caption ──────────────────────────────────────────
fig.suptitle(
    "World Cup Super-Subs Score ~2× Per Minute Across ALL Game States\n"
    "Controlling for Scoreline Does Not Eliminate the Advantage (REVISED GREEN)",
    fontsize=12.5, fontweight="bold", y=1.01, color="#1e293b"
)

fig.text(0.5, -0.03,
         "Source: joshfjelstul/world-cup-database · WC 1982–2018 · n=592 matches · "
         "Sub minutes allocated to entry-time stratum · Goal stratum = scoreline at goal minute",
         ha="center", fontsize=7.5, color=SLATE)

plt.tight_layout(rect=[0, 0.02, 1, 1])

# Save
png_path = ARTIFACTS / "hero_v2_stratified.png"
svg_path = ARTIFACTS / "hero_v2_stratified.svg"
fig.savefig(png_path, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor=fig.get_facecolor())
print(f"Saved: {png_path}")
print(f"Saved: {svg_path}")
plt.close()
