"""
State Prices from Option Prices
================================
Reproduction of Breeden & Litzenberger (1978),
"Prices of State-Contingent Claims Implicit in Option Prices",
Journal of Business, 51(4), 621–651.

Group 7, Research Seminar: Data Analysis in Finance, HSE University, 2026–27.
"""

from .config import SIGMA, DELTA, R, MATURITIES
from .black_scholes import bs_call, d2, density_formula, G_formula
from .black_scholes import density_butterfly, G_spread
from .toy_market import toy_market_demo
from .tables import reproduce_table2, reproduce_table3
from .elasticities import elasticity_formulas, elasticity_numeric
