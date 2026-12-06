"""
Black-Scholes pricing and state-price extraction (Sections II–III).

Implements equations (4)–(7) of Breeden & Litzenberger (1978):
  (4)  BS call with Merton continuous dividend
  (5)  State-price density  P(M,T)/dM = B(T) · n[d₂] / (M · σ√T)
  (6)  Cumulative pricing function  G(Y,T) = B(T) · N[d₂(X=Y)]
  (7)  Delta security  Δ(Y₁,Y₂,T) = B(T) · {N[d₂(Y₁)] − N[d₂(Y₂)]}

Also provides numerical butterfly and spread helpers that approximate
(5) and (6) from call prices alone — the paper's core idea (equation 2).
"""

import numpy as np
from scipy.stats import norm

from .config import SIGMA, DELTA, R


# ── Closed-form functions ───────────────────────────────────────────────

def bs_call(X, T, sigma=SIGMA, delta=DELTA, r=R, M0=1.0):
    """Black-Scholes call price with continuous dividend yield (eq. 4)."""
    X = np.asarray(X, dtype=float)
    d1 = (np.log(M0 / X) + (r - delta + sigma**2 / 2) * T) / (sigma * np.sqrt(T))
    d2_val = d1 - sigma * np.sqrt(T)
    return M0 * np.exp(-delta * T) * norm.cdf(d1) - np.exp(-r * T) * X * norm.cdf(d2_val)


def d2(Y, T, sigma=SIGMA, delta=DELTA, r=R):
    """d₂ from eq. (4), evaluated at X = Y · M₀ with M₀ = 1."""
    return (np.log(1 / np.asarray(Y, dtype=float)) + (r - delta - sigma**2 / 2) * T) / (sigma * np.sqrt(T))


def density_formula(M, T, sigma=SIGMA, delta=DELTA, r=R):
    """State-price density, closed form (eq. 5)."""
    return np.exp(-r * T) * norm.pdf(d2(M, T, sigma, delta, r)) / (M * sigma * np.sqrt(T))


def G_formula(Y, T, sigma=SIGMA, delta=DELTA, r=R):
    """Cumulative pricing function G(Y,T), closed form (eq. 6)."""
    return np.exp(-r * T) * norm.cdf(d2(Y, T, sigma, delta, r))


# ── Numerical approximations from call prices ──────────────────────────

def density_butterfly(call_fn, M, h):
    """
    State-price density via butterfly spread (eq. 2).

    Parameters
    ----------
    call_fn : callable
        c(X) — call price as a function of exercise price.
    M : array-like
        Market levels at which to evaluate.
    h : float
        Half-width of the butterfly.

    Returns
    -------
    ndarray
        Approximate density ∂²c/∂X² at each M.
    """
    M = np.asarray(M, dtype=float)
    return (call_fn(M - h) - 2 * call_fn(M) + call_fn(M + h)) / h**2


def G_spread(call_fn, Y, h=1e-4):
    """
    Cumulative pricing function G via central-difference call spread.

    G(Y) ≈ −∂c/∂X ≈ [c(Y−h) − c(Y+h)] / (2h)
    """
    Y = np.asarray(Y, dtype=float)
    return (call_fn(Y - h) - call_fn(Y + h)) / (2 * h)
