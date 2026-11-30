# Global Low-Volatility Equity Fund – Backtest App

**Group CX · 2270 Financial Modeling · Nova SBE**
Florian Bernleithner, Timea Lopusanová, Jan Miskiewicz, Tassilo von Mylius, Klaus Oberrauch, Emma Sharifian

**Live app:** [https://groupcx-lowvol.streamlit.app/](https://groupcx-lowvol.streamlit.app/)  
**Repository:** [https://github.com/Tassilomy/GroupCX_LowVol_Fund](https://github.com/Tassilomy/GroupCX_LowVol_Fund)

An interactive Streamlit app for our fund prospectus. Every December the strategy buys the **20
lowest-volatility stocks of the MSCI World** (volatility of monthly USD returns over the last 60 months),
weights them by inverse volatility and holds them for one year. The backtest runs from January 2013 to
December 2025 in USD, after trading costs and a management fee, and is compared with the MSCI World Minimum
Volatility index (main benchmark) and the MSCI World.

In the app you can change the main assumptions and see how performance and the benchmark comparison react:

| Assumption | Range | Prospectus |
|---|---|---|
| Number of stocks | 5 – 50 | 20 |
| Volatility window | 24 / 36 / 48 / 60 months | 60 |
| Trading cost | 0 – 50 bp per unit traded | 15 bp |
| Management fee | 0 – 1.0 % p.a. | 0.30 % |
| Weighting | inverse volatility / equal weight | inverse volatility |
| Main benchmark for alpha, beta, IR | MSCI World Min Vol / MSCI World | MSCI World Min Vol |

The app shows key figures with the change against the prospectus, the value of 1 USD over time, a
performance and a regression table, calendar-year returns, the holdings and sector mix of every year,
turnover and trading costs, the methodology, and a CSV download of the monthly returns.
With the prospectus settings it reproduces the prospectus numbers exactly (badge "✓ Matches prospectus").

The full analysis is in the notebook: [`notebook/GroupCX_LowVol_Backtest.ipynb`](notebook/GroupCX_LowVol_Backtest.ipynb).

## Run locally

Requires Python 3.11 (3.12 and 3.13 also work).

```bash
git clone https://github.com/Tassilomy/GroupCX_LowVol_Fund.git
```

```bash
cd GroupCX_LowVol_Fund
```

```bash
python -m venv .venv
```

```bash
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

```bash
pip install -r requirements.txt
```

```bash
streamlit run app.py
```

The app opens at http://localhost:8501.

## Data

The app does **not** download prices when it runs. It reads a data snapshot that is committed to the
repository (`data/*.parquet`, about 6 MB):

| File | Content |
|---|---|
| `ret_usd.parquet` | monthly USD returns of the 1,250 stocks (Jan 2008 – Dec 2025) |
| `ret_local.parquet` | monthly local-currency returns (used for the stale-price filter) |
| `bench_ret.parquet` | monthly returns of the two benchmark ETFs (MVOL.L, URTH) |
| `rf_m.parquet` | monthly risk-free rate from the 13-week T-bill (^IRX), lagged one month |
| `universe.parquet` | name, sector, country, exchange and currency of each stock |

Why a snapshot: downloading about 1,250 tickers from Yahoo Finance takes several minutes, and Yahoo throttles
requests from cloud servers such as Streamlit Community Cloud, so a live download would make the app slow and
unreliable. Yahoo also revises adjusted prices over time; the snapshot keeps the app's numbers identical to the
prospectus.

### Rebuild the data

`data/build_data.py` uses the notebook's download code unchanged (same universe, Yahoo tickers, monthly
`auto_adjust=True` prices, month-end dates, FX conversion and risk-free rate) and overwrites the parquet files.

```bash
pip install -r requirements-build.txt
```

```bash
python data/build_data.py
```

It takes about 2–3 minutes. A new download can differ slightly from the snapshot because Yahoo revises its
data; run the tests afterwards to see whether the prospectus numbers still hold.

## Repository structure

```
app.py                        Streamlit user interface (no strategy logic)
strategy.py                   strategy and performance functions, copied from the notebook
data/build_data.py            downloads the data snapshot (notebook code)
data/universe_raw.py          the MSCI World universe list from the notebook (URTH holdings, 25 Nov 2026)
data/*.parquet                data snapshot used by the app
tests/test_consistency.py     tests that the app's code reproduces the notebook
notebook/GroupCX_LowVol_Backtest.ipynb   the full backtest behind the prospectus
requirements.txt              packages for the app (pinned)
requirements-build.txt        + yfinance, only for rebuilding the data
.streamlit/config.toml        theme
CLAUDE.md                     project instructions for the AI coding assistant
```

## Consistency with the notebook

`strategy.py` contains the notebook's functions `trailing_vol`, `pick`, `backtest`, `cagr`, `sharpe`,
`max_drawdown` and `against` with unchanged logic. The only differences are that the notebook's global
variables (`MAX_ZERO`, `rf`) are passed as parameters and that an optional equal-weight mode was added; its
default (inverse volatility) runs exactly the notebook's code.

The tests check this:

```bash
pip install pytest
```

```bash
pytest -q
```

| Test | What it checks |
|---|---|
| Reference values | the default run reproduces the prospectus: value of 1 USD (net 3.27, gross 3.45, Min Vol 2.98, MSCI World 4.21), CAGR 9.55 %, avg return 9.82 %, volatility 11.51 %, Sharpe 0.71, max drawdown −16.37 %, beta / alpha / IR against both benchmarks, average turnover 69.45 %, 83 stocks held, 13 selections |
| No look-ahead | a backtest on data cut at 31 Dec 2018 gives the same returns and selections up to that date |
| Weights | weights sum to 1, every portfolio holds exactly N stocks, inverse-volatility formula |
| Buy-and-hold | the gross return equals a recomputation with fixed share counts over each year; the net-return formula |

All 28 tests pass with the committed snapshot.

## Limitations

The app inherits the limitations of the backtest (see the notebook, section 10): survivorship bias from using
today's index members, trading at the December close, unhedged currency exposure, a concentrated portfolio, ETF
benchmarks with fees, and assumed costs and fees.

## AI disclosure

The app, `strategy.py`, `data/build_data.py`, the tests and this README were built with AI coding assistance
(Claude Code), following the instructions in `CLAUDE.md`. The strategy logic and the metric formulas were taken
from our own notebook and not changed by the AI. We checked the outputs with the automated tests above and by
comparing the app's numbers with the notebook and the prospectus.
