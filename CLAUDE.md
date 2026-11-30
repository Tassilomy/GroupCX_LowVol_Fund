# Global Low-Volatility Equity Fund – Streamlit app (Group CX, 2270 Financial Modeling, Nova SBE)

## Purpose
Optional app for the group assignment (worth +2 marks). The user changes meaningful assumptions
and sees the resulting performance vs. benchmarks. **Calculations must stay identical to the
notebook `notebook/GroupCX_LowVol_Backtest.ipynb`.** With default parameters the app must
reproduce the prospectus numbers (see "Reference values").

## Strategy (from the notebook – do not change the logic)
- Universe: iShares MSCI World (URTH) holdings of 25 Nov 2026 (`UNIVERSE_RAW` in the notebook, 1,252 stocks).
- Every December close: annualised vol of monthly USD returns over the last `LOOKBACK` months
  (only stocks with a complete window; stocks with > `MAX_ZERO` share of zero local-currency
  returns are excluded as stale; vol must be > 0).
- Pick the `N_STOCKS` lowest-vol stocks (ties broken by ticker: `sort_index()` then stable sort),
  weight by inverse vol. Hold 12 months, weights drift with prices.
- Turnover at rebalance = sum |w_new − w_drifted|; cost = TC_RATE × turnover.
- Net monthly return = (1 + r)(1 − fee/12)(1 − cost) − 1.
- Backtest: first purchase 2012-12-31, returns Jan 2013 – Dec 2025, USD.
- Benchmarks: MVOL.L (MSCI World Min Vol, main), URTH (MSCI World). Risk-free: ^IRX, lagged one month,
  converted to monthly: (1 + y/100)^(1/12) − 1.

## Metric definitions (same as notebook)
- Avg return = 12 × mean monthly; CAGR = compound; Vol = √12 × std.
- Sharpe = 12 × mean(excess) / (√12 × std(excess)), excess over rf.
- Alpha/beta: OLS of fund excess on benchmark excess; alpha = intercept × 12; beta not annualised.
- IR = 12 × mean(r − rb) / (√12 × std(r − rb)). Max drawdown from cumulative value incl. start value 1.

## Architecture
- `strategy.py` – pure functions copied from the notebook (`trailing_vol`, `pick`, `backtest`,
  `cagr`, `sharpe`, `max_drawdown`, `against`). `MAX_ZERO` and `rf` become parameters, no globals.
- `data/build_data.py` – downloads data from Yahoo with the notebook's code (`yahoo_ticker`,
  `get_prices`, FX conversion) and writes `data/*.parquet` (ret_usd, ret_local, bench_ret, rf_m, universe).
- `app.py` – Streamlit UI only; loads parquet with `st.cache_data`, calls `strategy.py`.
- `tests/test_consistency.py` – default run must match the reference values.

## Reference values (default params: N=20, lookback=60, TC=0.0015, fee=0.003, MAX_ZERO=0.10)
- Value of 1 USD at end: Fund net 3.27, gross 3.45, Min Vol 2.98, MSCI World 4.21
- CAGR net 9.55%, Avg return net 9.82%, Vol net 11.51%, Sharpe net 0.71, Max DD net −16.37%
- vs MSCI World: beta 0.534, alpha 2.608%, IR −0.207; vs Min Vol: beta 0.988, alpha 0.965%, IR 0.149
- Avg turnover 69.45%, 83 different stocks held
(Tolerance ±0.02 because the parquet snapshot may differ slightly from the final notebook run.)

## Conventions
- Python 3.11, pandas, numpy, statsmodels, plotly, streamlit, pyarrow. yfinance only in build_data.py.
- Never use future data in a selection. Keep the look-ahead test from the notebook as a unit test.
- Keep the app fast: no Yahoo downloads at app runtime by default.
