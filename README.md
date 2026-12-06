# State Prices from Option Prices

Reproduction of **Breeden, D. T. and Litzenberger, R. H. (1978)**. *Prices of State-Contingent Claims Implicit in Option Prices*. Journal of Business, 51(4), 621–651.

> **Research Seminar: Data Analysis in Finance**  
> HSE University, 2026–27  
> **Group 7:** Arsentyev Arseniy, Grebennikova Polina, Kantemirova Elizaveta, Pushkarev Vladislav

---

## The Paper in a Nutshell

An **Arrow–Debreu state price** is the price today of $1 paid only if the market ends at a given level. Breeden and Litzenberger showed that these prices hide inside ordinary call prices: a **butterfly spread** of three calls pays $1 in exactly one state, so the state-price density is the **second derivative of the call price** with respect to the exercise price:

$$
\frac{P(M,\,T)}{\Delta M_T} = \frac{\partial^2\, c(X,\,T)}{\partial X^2}\bigg|_{X=M}
$$

The paper illustrates this with Black-Scholes calls (σ = 20%, δ = 4%, r = 6%), a toy market, and Tables 2–3 spanning maturities from 3 months to 20 years. No real data was used — in 1978 no index options existed.

## What We Did

### Paper Reproduction

We rebuilt every numerical result from the paper using the butterfly approach:

| Result | Paper | Ours |
|--------|-------|------|
| Toy market: state prices for M = 1, 2, 3 | 0.2, 0.6, 0.1 | 0.2, 0.6, 0.1 |
| Toy market: riskless bond | 0.9 | 0.9 |
| Table 2: all 19 cells within 0.1¢ | 19 printed | 19 of 19 ✓ |
| Table 3: all 143 cells within 0.1¢ | 143 printed | 143 of 143 ✓ |
| Section IV elasticities (eqs. 9–13) | 5 formulas | largest gap < 0.0001 ✓ |

The four Table 2 cells that differ by 0.1¢ after rounding each lie within 0.04¢ of a rounding boundary. The paper notes that N(d) was computed by polynomial approximation, which explains the tiny differences.

### Extra Outcome: Real S&P 500 Options

We applied the same butterflies to **32,708 S&P 500 index options** from CBOE's delayed quotes (1 December 2026, 09:04 UTC), six maturities from 3 months to 3 years, with the discount factor and forward price extracted from **put-call parity**.

| Claim (1 year) | Black-Scholes | SPX Options |
|----------------|:------------:|:-----------:|
| $1 if the index falls 40%+ | 0.14¢ | 3.4¢ |
| $1 if the index falls 20%+ | 8.1¢ | 10.6¢ |
| $1 if the index rises 40%+ | 3.9¢ | 0.7¢ |

Real prices diverge sharply from Black-Scholes: crash insurance costs far more, and boom insurance far less. The implied volatility smile — flat under BS — is a steep skew in the real market.

Robustness checks confirm the results are not an artefact of smoothing: raw butterflies at quoted strikes, model-free G from put/call spreads, and a hold-out test all agree.

---

## Repository Structure

```
state-prices/
├── src/                        # Modular Python source code
│   ├── __init__.py             # Package init, public API
│   ├── config.py               # Parameters (σ, δ, r), paths, plot styling
│   ├── black_scholes.py        # BS pricing + butterfly/spread helpers (eqs. 4–7)
│   ├── toy_market.py           # Section II toy market (Table 1)
│   ├── tables.py               # Table 2 and Table 3 reproduction
│   ├── elasticities.py         # Section IV elasticities (eqs. 9–13)
│   └── spx_data.py             # SPX data loading, smile fitting, state prices
│
├── notebooks/
│   └── State_Prices_reproduction.ipynb   # Interactive notebook with all outputs
│
├── data/
│   ├── spx_chain.csv.gz        # SPX option chain snapshot (CBOE, 1 Dec 2026)
│   └── treasury.csv            # US Treasury yields (FRED, 27 Nov 2026)
│
├── figures/                    # All figures (produced by run_all.py / notebook)
│   ├── butterfly.png           # Butterfly spread payoff diagram
│   ├── problem_density.png     # BS state-price density with up/down claim areas
│   ├── table3.png              # Table 3: our curves vs paper's printed values
│   ├── sigma.png               # Volatility effect on state prices (Section IV)
│   ├── smile.png               # SPX implied volatility smile
│   ├── spx_density.png         # SPX vs BS state-price density
│   ├── crash_term.png          # Crash insurance term structure
│   └── robust.png              # Robustness: smoothing levels vs raw butterflies
│
├── presentation/
│   ├── State_Prices_Breeden_Litzenberger.pdf   # Slide deck (15 slides)
│   ├── summary.pdf             # 2-page summary
│   └── speech.txt              # Presentation script (~15 min, 3 speakers)
│
├── run_all.py                  # Reproduce everything: python run_all.py
├── results.json                # All numerical results in machine-readable form
├── requirements.txt            # Python dependencies
└── README.md
```

## How to Run

### Requirements

- Python 3.10+
- Dependencies: `pip install -r requirements.txt`

### Reproduce All Results

```bash
# Full reproduction (paper + SPX analysis)
python run_all.py

# Paper tables only (no network access needed)
python run_all.py --paper
```

A full run takes about 15 seconds. The notebook reads the saved snapshot in `data/`, so it gives exactly our numbers.

### Use Today's Prices

Delete the two files in `data/` — the code then downloads the current SPX chain from CBOE and Treasury yields from FRED. Quotes taken during the New York session (9:30–16:00 ET) are cleaner than our early-morning snapshot.

### Interactive Exploration

```bash
jupyter notebook notebooks/State_Prices_reproduction.ipynb
```

### Using the Modules Directly

```python
from src import bs_call, density_formula, G_formula
from src.tables import reproduce_table2, reproduce_table3
from src.elasticities import verify_elasticities

# Check Table 2
table2, check = reproduce_table2()
print(check)  # {'cells': 19, 'equal': 15, 'off by 0.1': 4, ...}

# State-price density at M = 1.0, T = 1
print(density_formula(1.0, 1))  # ≈ 1.889 cents per 1% band
```

## Key Equations

| # | Name | Formula |
|---|------|---------|
| (2) | State-price density | P(M,T)/dM = ∂²c(X,T)/∂X² at X = M |
| (4) | BS call with dividend | c = M₀e^{−δT} N(d₁) − B(T)·X·N(d₂) |
| (5) | Density, closed form | P/dM = B(T)·n(d₂) / (M·σ√T) |
| (6) | Cumulative G | G(Y,T) = B(T)·N(d₂) |
| (9)–(13) | Elasticities | ∂ ln P / ∂ ln {M₀, σ, B, δ, M} |

## References

- Breeden, D. T. and Litzenberger, R. H. (1978). Prices of state-contingent claims implicit in option prices. *Journal of Business*, 51(4), 621–651.
- Black, F. and Scholes, M. (1973). The pricing of options and corporate liabilities. *Journal of Political Economy*, 81(3), 637–654.
- Merton, R. C. (1973). Theory of rational option pricing. *Bell Journal of Economics and Management Science*, 4(1), 141–183.

## License

This project is for educational purposes as part of the HSE University Research Seminar.
