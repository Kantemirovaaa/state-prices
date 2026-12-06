"""
Toy market demonstration (Section II, Table 1).

The market can end at M = 1, 2, or 3.
Calls at X = 0, 1, 2 cost 1.7, 0.8, 0.1.
Butterflies recover the state prices 0.2, 0.6, 0.1 and the bond price 0.9.
"""

import numpy as np
import pandas as pd


def butterfly(c, m, h=1):
    """Discrete butterfly: [c(m−h) − 2c(m) + c(m+h)] / h  (eq. 1)."""
    return (c[m - h] - 2 * c[m] + c[m + h]) / h


def toy_market_demo():
    """
    Reproduce the toy market of Section II.

    Returns
    -------
    pd.DataFrame
        Columns: claim, payoff, paper, ours.
    """
    states  = np.array([1, 2, 3])
    strikes = np.array([0, 1, 2, 3, 4])
    toy_calls = pd.Series([1.7, 0.8, 0.1, 0.0, 0.0], index=strikes)

    payoff = pd.DataFrame(
        np.maximum(states[:, None] - strikes[None, :], 0),
        index=[f"M = {m}" for m in states],
        columns=[f"c({x})" for x in strikes],
    )

    paper_prices = [0.2, 0.6, 0.1]
    rows = []
    for m in states:
        pays = payoff.iloc[:, m - 1] - 2 * payoff.iloc[:, m] + payoff.iloc[:, m + 1]
        rows.append({
            "claim": f"$1 if M = {m}",
            "payoff in M = 1, 2, 3": " ".join(str(int(x)) for x in pays),
            "paper": paper_prices[m - 1],
            "ours": round(butterfly(toy_calls, m), 4),
        })

    toy = pd.DataFrame(rows).set_index("claim")
    toy.loc["riskless bond"] = ["1 1 1", 0.9, round(toy["ours"].sum(), 4)]
    return toy
