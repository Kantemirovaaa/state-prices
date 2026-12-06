"""
Section IV elasticities — how state prices react to each input.

Implements equations (9)–(13):
  (9)  ∂ ln P / ∂ ln M₀  = −d₂ / (σ√T)
  (10) ∂ ln P / ∂ ln σ   = d₂(d₂ + σ√T) − 1
  (11) ∂ ln P / ∂ ln B   = 1 + d₂ / (σ√T)
  (12) ∂ ln P / ∂ δ      = d₂ √T / σ
  (13) ∂ ln P / ∂ ln M   = d₂ / (σ√T) − 1

Also provides numerical verification via finite differences.
"""

import numpy as np

from .config import SIGMA, DELTA, R
from .black_scholes import bs_call, d2, density_butterfly


def elasticity_formulas(Y, T=1, sigma=SIGMA, delta=DELTA, r=R):
    """
    Closed-form elasticities (9)–(13).

    Parameters
    ----------
    Y : float or array
        Payoff level(s), as a multiple of M₀.
    T : float
        Time to maturity.

    Returns
    -------
    dict
        Named elasticities.
    """
    a = d2(Y, T, sigma, delta, r)
    s = sigma * np.sqrt(T)
    return {
        "(9) today's level M0":  -a / s,
        "(10) volatility":        a * (a + s) - 1,
        "(11) bond price B(T)":   1 + a / s,
        "(12) dividend yield":    a * np.sqrt(T) / sigma,
        "(13) payoff level M":    a / s - 1,
    }


def _lnP(Y, T=1, sigma=SIGMA, delta=DELTA, r=R, M0=1.0):
    """Log state-price density via butterfly."""
    return np.log(density_butterfly(
        lambda X: bs_call(X, T, sigma, delta, r, M0), Y, 1e-3
    ))


def elasticity_numeric(Y, T=1, e=1e-3):
    """
    Numerical elasticities via finite differences.

    Used to verify the closed forms (9)–(13).
    """
    L = np.log((1 + e) / (1 - e))
    return {
        "(9) today's level M0":
            (_lnP(Y, T, M0=1+e) - _lnP(Y, T, M0=1-e)) / L,
        "(10) volatility":
            (_lnP(Y, T, sigma=SIGMA*(1+e)) - _lnP(Y, T, sigma=SIGMA*(1-e))) / L,
        "(11) bond price B(T)":
            (_lnP(Y, T, r=R+e) - _lnP(Y, T, r=R-e)) / (-2*e*T),
        "(12) dividend yield":
            (_lnP(Y, T, delta=DELTA+e) - _lnP(Y, T, delta=DELTA-e)) / (2*e),
        "(13) payoff level M":
            (_lnP(Y*(1+e), T) - _lnP(Y*(1-e), T)) / L,
    }


def verify_elasticities(Y_values=(0.7, 1.0, 1.3)):
    """
    Compare closed-form and numerical elasticities.

    Returns
    -------
    dict
        For each Y, the largest absolute gap between formula and numerics.
    """
    gaps = {}
    for y in Y_values:
        f = elasticity_formulas(y)
        n = elasticity_numeric(y)
        gaps[y] = max(abs(f[k] - n[k]) for k in f)
    return gaps
