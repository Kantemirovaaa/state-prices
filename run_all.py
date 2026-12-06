#!/usr/bin/env python3
"""
run_all.py — reproduce every result of the project in one go.

Usage:
    python run_all.py          # reproduce paper tables + SPX analysis
    python run_all.py --paper  # paper tables only (no network needed)

Outputs:
    results.json   — all numerical results
    figures/       — all plots used in the presentation
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.config import (SIGMA, DELTA, R, MATURITIES, EDGES,
                        NAVY, ORANGE, GREY, LIGHT, PLOT_RC, FIG)
from src.black_scholes import bs_call, G_spread, density_butterfly, density_formula, G_formula
from src.toy_market import toy_market_demo
from src.tables import reproduce_table2, reproduce_table3, PAPER_TABLE3
from src.elasticities import elasticity_formulas, elasticity_numeric, verify_elasticities

plt.rcParams.update(PLOT_RC)
FIG.mkdir(exist_ok=True)

results = {}


# ═══════════════════════════════════════════════════════════════════════
# 1. TOY MARKET
# ═══════════════════════════════════════════════════════════════════════
print("=" * 60)
print("1. Toy market (Section II, Table 1)")
print("=" * 60)
toy = toy_market_demo()
print(toy)
results["toy_market"] = toy.to_dict()


# ═══════════════════════════════════════════════════════════════════════
# 2. BLACK-SCHOLES VERIFICATION
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("2. Black-Scholes butterflies vs closed forms")
print("=" * 60)
call_1y = lambda X: bs_call(X, 1)
up_claim = G_spread(call_1y, 1.1)
down_claim = np.exp(-R) - up_claim
print(f"$1 if the market gains 10%+: {100 * up_claim:.2f}¢")
print(f"$1 if it doesn't:            {100 * down_claim:.2f}¢")
print(f"Riskless bond:                {100 * np.exp(-R):.2f}¢")

# Figure: state-price density
Y = np.arange(0.4, 2.0, 0.001)
dens = density_butterfly(call_1y, Y, 0.001)
fig, ax = plt.subplots(figsize=(8.5, 4.2))
ax.plot(Y, dens, color=NAVY, lw=2)
ax.fill_between(Y, dens, where=Y < 1.1, color=LIGHT, alpha=0.6)
ax.fill_between(Y, dens, where=Y >= 1.1, color=ORANGE, alpha=0.5)
ax.axvline(1.1, color=GREY, lw=1, ls="--")
ax.text(0.42, 2.02, f"$1 if the market gains\nless than 10%: {100*down_claim:.1f}¢",
        color=NAVY, fontsize=12.5, fontweight="bold")
ax.text(1.32, 1.05, f"$1 if the market gains\n10% or more: {100*up_claim:.1f}¢",
        color=ORANGE, fontsize=12.5, fontweight="bold")
ax.set_xlabel("market level in one year, as a multiple of today's level")
ax.set_ylabel("price of $1 per 1% band, cents")
ax.set_xlim(0.4, 2.0); ax.set_ylim(0, 2.5)
fig.savefig(FIG / "problem_density.png"); plt.close()

# Figure: butterfly payoff
payoff_grid = np.linspace(0.7, 1.3, 601)
fig, ax = plt.subplots(figsize=(7.5, 4))
for h, color, label in [(0.1, NAVY, "0.9, 1.0, 1.1"), (0.05, ORANGE, "0.95, 1.0, 1.05")]:
    pay = (np.maximum(payoff_grid-(1-h), 0) - 2*np.maximum(payoff_grid-1, 0) + np.maximum(payoff_grid-(1+h), 0)) / h
    ax.plot(payoff_grid, pay, color=color, lw=2.4, label=label)
ax.set_xlabel("market level at maturity"); ax.set_ylabel("payoff at maturity, $")
ax.set_ylim(0, 1.3); ax.legend(frameon=False, title="strikes")
fig.savefig(FIG / "butterfly.png"); plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 3. TABLE 2
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("3. Table 2 (one year)")
print("=" * 60)
table2, check2 = reproduce_table2()
print(table2.round(3))
print(f"\nMatch: {check2}")
results["table2_check"] = check2


# ═══════════════════════════════════════════════════════════════════════
# 4. TABLE 3
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("4. Table 3 (all maturities)")
print("=" * 60)
ours_t3, check3 = reproduce_table3()
print(ours_t3.round(1))
print(f"\nMatch: {check3}")
results["table3_check"] = check3

# Figure: Table 3 curves
mid = (EDGES[:-1] + EDGES[1:]) / 2
fig, ax = plt.subplots(figsize=(8.5, 4.6))
for name, color, label, x, y in [("3 Mos.", NAVY, "3 months", 1.1, 29),
                                   ("1 Yr.", "#3A5A9C", "1 year", 1.2, 15),
                                   ("5 Yrs.", "#6E8BC2", "5 years", 0.3, 6.2),
                                   ("20 Yrs.", LIGHT, "20 years", 0.03, 2.4)]:
    ax.plot(mid, ours_t3[name], color=color, lw=2.4)
    ax.text(x, y, label, color=color, fontweight="bold")
    ax.scatter(mid, PAPER_TABLE3[name], color=ORANGE, s=30, zorder=3)
ax.set_xlabel("market level (middle of each 10% band)")
ax.set_ylabel("price of $1 paid in the band, cents")
ax.legend(frameon=False, loc="upper left")
fig.savefig(FIG / "table3.png"); plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 5. SECTION IV ELASTICITIES
# ═══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 60)
print("5. Section IV elasticities (eqs. 9–13)")
print("=" * 60)
for y in [0.7, 1.0, 1.3]:
    f = elasticity_formulas(y)
    n = elasticity_numeric(y)
    print(f"\nM/M₀ = {y}:")
    for key in f:
        print(f"  {key:30s}  formula={f[key]:+8.4f}  numeric={n[key]:+8.4f}  gap={abs(f[key]-n[key]):.6f}")
gaps = verify_elasticities()
print(f"\nLargest formula-vs-numeric gaps: {gaps}")
results["elasticity_gaps"] = {str(k): v for k, v in gaps.items()}

# Figure: volatility effect
Y = np.arange(0.3, 2.2, 0.001)
fig, ax = plt.subplots(figsize=(8.5, 4.4))
for sigma, color, lw in [(0.10, LIGHT, 2.2), (0.20, NAVY, 2.6), (0.30, ORANGE, 2.2)]:
    label = f"σ = {100*sigma:.0f}%" + (" (the paper)" if sigma == 0.2 else "")
    ax.plot(Y, density_formula(Y, 1, sigma=sigma), color=color, lw=lw, label=label)
ax.set_xlabel("market level in one year"); ax.set_ylabel("price of $1 per 1% band, cents")
ax.set_xlim(0.3, 2.2); ax.set_ylim(0, 4.6)
ax.legend(frameon=False, loc="center right")
fig.savefig(FIG / "sigma.png"); plt.close()


# ═══════════════════════════════════════════════════════════════════════
# 6. EXTRA OUTCOME: REAL SPX OPTIONS
# ═══════════════════════════════════════════════════════════════════════
parser = argparse.ArgumentParser()
parser.add_argument("--paper", action="store_true", help="Paper tables only")
args, _ = parser.parse_known_args()

if not args.paper:
    from src.spx_data import (load_chain, put_call_parity, otm_quotes,
                               fit_smile, state_prices, G_at, bs_G,
                               black_call, SPX_TARGETS)

    print("\n" + "=" * 60)
    print("6. Extra outcome: S&P 500 state prices from real options")
    print("=" * 60)

    chain, quote_time, close = load_chain()
    print(f"{len(chain):,} options, quotes of {quote_time} UTC, S&P 500 close {close:,.2f}")

    monthly = chain[chain.root == "SPX"].groupby("expiry")["T"].first()
    picked = {"nearest": monthly.index[0]}
    picked.update({name: monthly.index[np.argmin(np.abs(monthly.values - t))]
                   for name, t in SPX_TARGETS.items()})

    # Put-call parity
    rows = []
    for name, expiry in picked.items():
        x = chain[(chain.root == "SPX") & (chain.expiry == expiry)]
        B, F, n, sd = put_call_parity(x, close)
        T = x["T"].iloc[0]
        rows.append([name, expiry.date(), T, n, B, -np.log(B)/T, F, sd])
    par = pd.DataFrame(rows, columns=["maturity", "expiry", "T", "strikes",
                                       "B", "implied_rate", "F", "resid_sd"]).set_index("maturity")
    M0 = float(par.loc["nearest", "B"] * par.loc["nearest", "F"])
    print(f"Implied M₀ = {M0:,.2f}")
    print(par.round(4))

    # Fit smiles and extract state prices
    spx = {}
    for name in SPX_TARGETS:
        expiry = picked[name]
        x = chain[(chain.root == "SPX") & (chain.expiry == expiry)]
        B, F, T = par.loc[name, "B"], par.loc[name, "F"], par.loc[name, "T"]
        q = otm_quotes(x, B, F, T, M0)
        vol = fit_smile(q, T)
        sp = state_prices(vol, B, F, T, M0)
        spx[name] = {"q": q, "vol": vol, "B": B, "F": F, "T": T,
                      "atm": float(vol(0.0)), "sp": sp}

    # Claim prices
    claim_rows = []
    for name, d in spx.items():
        B, F, T, s = d["B"], d["F"], d["T"], d["atm"]
        for label, y in [("below 0.6", 0.6), ("below 0.8", 0.8),
                         ("above 1.2", 1.2), ("above 1.4", 1.4)]:
            if "below" in label:
                real = 100 * (B - float(G_at(d["sp"], y, B)))
                bs = 100 * (B - float(bs_G(y, B, F, T, s, M0)))
            else:
                real = 100 * float(G_at(d["sp"], y, B))
                bs = 100 * float(bs_G(y, B, F, T, s, M0))
            claim_rows.append([name, label, real, bs, real/bs if bs > 0 else np.nan])
    claims = pd.DataFrame(claim_rows, columns=["maturity", "claim", "SPX_cents", "BS_cents", "ratio"])
    print("\nClaim prices (1 Yr.):")
    print(claims[claims.maturity == "1 Yr."].round(2))
    results["claims_1yr"] = claims[claims.maturity == "1 Yr."].to_dict(orient="records")

    # Figure: SPX density vs BS
    d = spx["1 Yr."]
    sp = d["sp"]
    Yg = sp.Y.values
    bs_dens = np.gradient(-bs_G(Yg, d["B"], d["F"], d["T"], d["atm"], M0), Yg)
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    ax.plot(Yg, bs_dens, color=GREY, lw=2, ls="--",
            label=f"Black-Scholes, one volatility ({100*d['atm']:.1f}%)")
    ax.plot(Yg, sp.density, color=NAVY, lw=2.4, label="SPX options, smoothed")
    ax.fill_between(Yg, sp.density, where=Yg < 0.8, color=ORANGE, alpha=0.5)
    ax.set_xlim(0.3, 1.6); ax.set_ylim(-0.1, 3.3)
    ax.set_xlabel(f"S&P 500, as a multiple of today's level")
    ax.set_ylabel("price of $1 per 1% band, cents")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIG / "spx_density.png"); plt.close()

    # Figure: smile
    q = d["q"]
    kk = np.linspace(q.k.min()-0.1, q.k.max()+0.1, 400)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.scatter(q.K/M0, 100*q.iv, s=12, color=LIGHT, label="SPX quotes (OTM)")
    ax.plot(np.exp(kk)*d["F"]/M0, 100*d["vol"](kk), color=NAVY, lw=2, label="smoothing spline")
    ax.axhline(100*d["atm"], color=GREY, ls="--", lw=1.2, label="BS: one volatility")
    ax.set_xlabel("exercise price / today's level"); ax.set_ylabel("implied volatility, %")
    ax.legend(frameon=False)
    fig.savefig(FIG / "smile.png"); plt.close()

    # Figure: crash term structure
    crash = claims[claims.claim == "below 0.8"].set_index("maturity").loc[list(SPX_TARGETS)]
    paper_below = {name: PAPER_TABLE3[name].iloc[:8].sum() for name in SPX_TARGETS}
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    Ts = [SPX_TARGETS[n] for n in SPX_TARGETS]
    ax.plot(crash.index, crash.SPX_cents, color=ORANGE, lw=2.4, marker="o", label="SPX options, 2026")
    ax.plot(crash.index, crash.BS_cents, color=GREY, lw=2, ls="--", marker="o", label="Black-Scholes")
    ax.plot(list(SPX_TARGETS.keys()), [paper_below[m] for m in SPX_TARGETS],
            color=NAVY, lw=0, marker="s", ms=7, label="paper (1977 inputs)")
    ax.set_ylabel("$1 if the index falls 20%+, cents")
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(FIG / "crash_term.png"); plt.close()

    print("\nAll figures saved to figures/")
else:
    print("\n(Skipping SPX analysis — use without --paper to include it)")


# ═══════════════════════════════════════════════════════════════════════
# SAVE RESULTS
# ═══════════════════════════════════════════════════════════════════════
# Convert numpy types for JSON serialisation
def _convert(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


with open(Path(__file__).resolve().parent / "results.json", "w") as f:
    json.dump(results, f, indent=2, default=_convert)
print("\nResults saved to results.json")
print("Done.")
