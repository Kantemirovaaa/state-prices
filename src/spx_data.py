"""
Data loading and preparation for the S&P 500 extra-outcome analysis.

Reads the CBOE delayed-quote snapshot and Treasury yields, extracts
the discount factor B(T) and forward F from put-call parity, fits
a volatility smile, and builds the state-price density from real
option prices.
"""

import json
import urllib.request

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.interpolate import UnivariateSpline

from .config import DATA


# ── URLs ────────────────────────────────────────────────────────────────
CBOE_URL = "https://cdn.cboe.com/api/global/delayed_quotes/options/_SPX.json"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id="

# Target maturities for the extra-outcome analysis
SPX_TARGETS = {
    "3 Mos.": 0.25, "6 Mos.": 0.5, "9 Mos.": 0.75,
    "1 Yr.": 1,     "2 Yrs.": 2,   "3 Yrs.": 3,
}


# ── Helpers ─────────────────────────────────────────────────────────────

def _cached(name, func):
    """Load from disk if available, otherwise run *func* and save."""
    path = DATA / name
    if not path.exists():
        func().to_csv(path, index=False)
    return pd.read_csv(path)


def _get_chain():
    """Download the SPX option chain from CBOE."""
    req = urllib.request.Request(
        CBOE_URL,
        headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.cboe.com/"},
    )
    raw = json.load(urllib.request.urlopen(req, timeout=60))
    chain = pd.DataFrame(raw["data"]["options"])[
        ["option", "bid", "ask", "iv", "open_interest", "volume"]
    ]
    chain["quote_time"] = raw["timestamp"]
    chain["spx_close"] = raw["data"]["close"]
    return chain


def _get_treasury(quote_time):
    """Download US Treasury yields from FRED."""
    series = {}
    for name in ["DGS3MO", "DGS6MO", "DGS1", "DGS2", "DGS3"]:
        series[name] = pd.read_csv(FRED_URL + name, index_col=0).iloc[:, 0]
    table = pd.DataFrame(series).apply(pd.to_numeric, errors="coerce").dropna()
    table = table[pd.to_datetime(table.index) < quote_time.normalize()].tail(1)
    return table.reset_index(names="date")


# ── Main loaders ────────────────────────────────────────────────────────

def load_chain():
    """
    Load and parse the SPX option chain.

    Returns
    -------
    chain : pd.DataFrame
    quote_time : pd.Timestamp
    close : float
    """
    chain = _cached("spx_chain.csv.gz", _get_chain)
    parts = chain.option.str.extract(r"^([A-Z]+)(\d{6})([CP])(\d{8})$")
    chain["root"]   = parts[0]
    chain["expiry"] = pd.to_datetime("20" + parts[1])
    chain["type"]   = parts[2]
    chain["K"]      = parts[3].astype(float) / 1000
    chain["mid"]    = (chain.bid + chain.ask) / 2
    quote_time = pd.Timestamp(chain.quote_time.iloc[0])
    close = float(chain.spx_close.iloc[0])
    chain["T"] = (chain.expiry - quote_time.normalize()).dt.days / 365
    return chain, quote_time, close


def put_call_parity(x, close):
    """
    Extract B(T) and forward F from put-call parity via linear regression.

    C − P = B(T)(F − K)  →  slope = −B(T), intercept = B(T)·F
    """
    c = x[x.type == "C"].set_index("K")
    p = x[x.type == "P"].set_index("K")
    k = c.index.intersection(p.index).values
    k = k[(c.bid[k].values > 0) & (p.bid[k].values > 0) & (np.abs(k / close - 1) < 0.1)]
    y = c.mid[k].values - p.mid[k].values
    slope, intercept = np.polyfit(k, y, 1)
    resid = y - (intercept + slope * k)
    return -slope, intercept / -slope, len(k), resid.std()


# ── Smile fitting and state prices ─────────────────────────────────────

def black_call(F, K, B, T, s):
    """BS call in forward/discount form."""
    K = np.asarray(K, dtype=float)
    d1 = (np.log(F / K) + s**2 * T / 2) / (s * np.sqrt(T))
    return B * (F * norm.cdf(d1) - K * norm.cdf(d1 - s * np.sqrt(T)))


def implied_vol(price, F, K, B, T):
    """Invert the BS formula for implied volatility."""
    if price <= B * max(F - K, 0) + 1e-9 or price >= B * F:
        return np.nan
    return brentq(lambda s: black_call(F, K, B, T, s) - price, 1e-4, 5)


def otm_quotes(x, B, F, T, M0):
    """Select liquid OTM quotes and compute call-equivalent prices."""
    q = x[(x.bid > 0) & (((x.type == "P") & (x.K < F)) | ((x.type == "C") & (x.K >= F)))].copy()
    q = q[(q.ask - q.bid) / q.mid < 0.5]
    shift = np.where(q.type == "C", 0, B * (F - q.K))
    q["call bid"] = q.bid + shift
    q["call mid"] = q.mid + shift
    q["call ask"] = q.ask + shift
    q["iv"] = [implied_vol(c, F, k, B, T) for c, k in zip(q["call mid"], q.K)]
    q["k"] = np.log(q.K / F)
    return q.dropna(subset=["iv"]).sort_values("K").reset_index(drop=True)


def fit_smile(q, T, tol=0.0005):
    """Fit a smoothing spline to the implied-variance surface."""
    atm = np.interp(0, q.k, q.iv)
    spline = UnivariateSpline(q.k, q.iv**2 * T, k=5, s=len(q) * (2 * atm * T * tol)**2)
    lo, hi = q.k.min(), q.k.max()
    return lambda k: np.sqrt(np.maximum(spline(np.clip(k, lo, hi)), 1e-8) / T)


GRID = np.arange(0.02, 4.0, 0.0005)


def state_prices(vol, B, F, T, M0):
    """
    Build state-price density from the fitted smile.

    Returns a DataFrame with columns Y (market level / M₀),
    density (state-price per unit), and G (cumulative pricing function).
    """
    K = GRID * M0
    c = black_call(F, K, B, T, vol(np.log(K / F)))
    h = K[1] - K[0]
    return pd.DataFrame({
        "Y":       GRID[1:-1],
        "density": (c[2:] - 2 * c[1:-1] + c[:-2]) / h**2 * M0,
        "G":       (c[:-2] - c[2:]) / (2 * h),
    })


def G_at(sp, Y, B):
    """Interpolate G at arbitrary Y from a state-price DataFrame."""
    G = np.interp(Y, sp.Y, sp.G)
    return np.where(np.asarray(Y) <= 0, B, G)


def bs_G(Y, B, F, T, s, M0):
    """G under flat BS volatility — for comparison."""
    return B * norm.cdf(
        (np.log(F / (np.asarray(Y) * M0)) - s**2 * T / 2) / (s * np.sqrt(T))
    )
