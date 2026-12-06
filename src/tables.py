"""
Reproduce Tables 2 and 3 of Breeden & Litzenberger (1978).

Table 2: state prices for one year, σ = 20 %, δ = 4 %, r = 6 %.
Table 3: band prices for 10 maturities from 3 months to 20 years.
"""

import numpy as np
import pandas as pd

from .config import SIGMA, DELTA, R, MATURITIES, EDGES
from .black_scholes import bs_call, G_spread


# ── Table 2 ─────────────────────────────────────────────────────────────

PAPER_TABLE2_G = [93.7, 90.7, 81.7, 66.0, 47.1, 29.8, 17.1, 8.9, 4.3, 2.0]
PAPER_TABLE2_BAND = [3.0, 9.0, 15.7, 18.9, 17.3, 12.8, 8.1, 4.6, 2.3, np.nan]


def reproduce_table2():
    """
    Reproduce Table 2 (one-year state prices).

    Returns
    -------
    table : pd.DataFrame
        Columns: Y/M0, G paper, G ours, band paper, band ours.
    check : dict
        Summary statistics on the match.
    """
    call_1y = lambda X: bs_call(X, 1)
    Y = np.round(np.arange(0.6, 1.51, 0.1), 1)

    G_ours = 100 * G_spread(call_1y, Y)
    band_ours = np.append(G_ours[:-1] - G_ours[1:], np.nan)

    table = pd.DataFrame({
        "Y/M0": Y,
        "G, paper": PAPER_TABLE2_G,
        "G, ours": G_ours,
        "band price, paper": PAPER_TABLE2_BAND,
        "band price, ours": band_ours,
    })
    table.index = [f"{100 * (y - 1):+.0f}%" if y != 1 else "0%" for y in Y]
    table.index.name = "market change"

    # Check
    cells = pd.concat([
        pd.DataFrame({"paper": PAPER_TABLE2_G, "ours": G_ours}),
        pd.DataFrame({"paper": PAPER_TABLE2_BAND, "ours": band_ours}),
    ]).dropna()
    gap = (cells["ours"].round(1) - cells["paper"]).round(1)
    check = {
        "cells": len(cells),
        "equal": int((gap == 0).sum()),
        "off by 0.1": int((gap.abs() == 0.1).sum()),
        "largest gap": float(gap.abs().max()),
    }
    return table, check


# ── Table 3 ─────────────────────────────────────────────────────────────

PAPER_TABLE3 = pd.DataFrame({
    "3 Mos.":  [np.nan]*7  + [1.2,13.1,34.8,32.5,13.5,2.9,0.4] + [np.nan]*5,
    "6 Mos.":  [np.nan]*6  + [0.6,5.0,16.6,26.4,24.3,14.7,6.5,2.2,0.6] + [np.nan]*4,
    "9 Mos.":  [np.nan]*5  + [0.2,1.7,7.6,16.5,21.9,20.0,13.8,7.8,3.7,1.5] + [np.nan]*4,
    "1 Yr.":   [np.nan]*5  + [0.5,3.0,9.0,15.7,18.9,17.3,12.8,8.1,4.6,2.3,1.1,0.5,0.2,0.1],
    "2 Yrs.":  [np.nan]*3  + [0.1,0.6,2.5,6.1,9.9,12.4,12.9,11.7,9.6,7.3,5.3,3.7,2.5,1.6,1.0,0.6],
    "3 Yrs.":  [np.nan]*3  + [0.3,1.5,4.0,6.8,9.0,10.1,10.0,9.1,7.7,6.2,4.9,3.7,2.8,2.1,1.5,1.1],
    "4 Yrs.":  [np.nan]*2  + [0.1,0.7,2.4,4.7,6.7,8.0,8.5,8.2,7.4,6.4,5.4,4.4,3.5,2.8,2.2,1.7,1.3],
    "5 Yrs.":  [np.nan]*2  + [0.3,1.2,3.0,4.9,6.4,7.1,7.3,6.9,6.2,5.5,4.7,3.9,3.2,2.6,2.1,1.7,1.4],
    "10 Yrs.": [np.nan]    + [0.3,1.2,2.5,3.5,4.0,4.2,4.2,4.0,3.6,3.3,3.0,2.6,2.3,2.0,1.8,1.5,1.3,1.2],
    "20 Yrs.": [0.2,0.9,1.6,1.9,2.0,1.9,1.8,1.7,1.6,1.4,1.3,1.2,1.0,0.9,0.9,0.8,0.7,0.6,0.6],
})
PAPER_TABLE3.index = [f"{a:.1f}–{b:.1f}" for a, b in zip(EDGES[:-1], EDGES[1:])]


def _band_prices_bs(T):
    """Band prices for a single maturity using BS butterflies."""
    G = G_spread(lambda X: bs_call(X, T), np.maximum(EDGES, 1e-3))
    G[0] = np.exp(-R * T)
    return 100 * (G[:-1] - G[1:])


def reproduce_table3():
    """
    Reproduce Table 3 (all maturities).

    Returns
    -------
    ours : pd.DataFrame
        Our band prices for each maturity.
    check : dict
        Summary statistics on the match.
    """
    ours = pd.DataFrame(
        {name: _band_prices_bs(T) for name, T in MATURITIES.items()},
        index=PAPER_TABLE3.index,
    )

    long = pd.DataFrame({
        "paper": PAPER_TABLE3.stack(),
        "ours": ours.stack(),
    }).dropna()
    gap = (long["ours"].round(1) - long["paper"]).round(1)

    check = {
        "printed cells": len(long),
        "equal": int((gap == 0).sum()),
        "off by 0.1": int((gap.abs() == 0.1).sum()),
        "largest gap": float(gap.abs().max()),
    }
    return ours, check
