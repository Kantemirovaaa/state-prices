"""
Global parameters used throughout the reproduction.

The paper's examples use σ = 20 %, δ = 4 %, r = 6 %, T = 1 year (Tables 2–3).
"""

from pathlib import Path
import numpy as np

# ── Paper parameters (Section III, footnote 11) ─────────────────────────
SIGMA = 0.20   # annual volatility
DELTA = 0.04   # continuous dividend yield
R     = 0.06   # risk-free rate (continuous compounding)

# Maturities for Table 3
MATURITIES = {
    "3 Mos.": 0.25, "6 Mos.": 0.5, "9 Mos.": 0.75, "1 Yr.": 1,
    "2 Yrs.": 2,    "3 Yrs.": 3,   "4 Yrs.": 4,    "5 Yrs.": 5,
    "10 Yrs.": 10,  "20 Yrs.": 20,
}

# ── Directories ─────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIG  = ROOT / "figures"

# ── Plotting defaults ───────────────────────────────────────────────────
NAVY   = "#0F2C68"
ORANGE = "#EB8C3C"
GREY   = "#A0A0A0"
LIGHT  = "#9DB2D9"

PLOT_RC = {
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 12.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.3,
}

# 10 %-wide bands used in Tables 2–3
EDGES = np.round(np.arange(0.0, 1.91, 0.1), 1)
