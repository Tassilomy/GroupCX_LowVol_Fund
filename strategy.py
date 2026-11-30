"""Strategy and performance functions of the Global Low-Volatility Equity Fund.

Copied from notebook/GroupCX_LowVol_Backtest.ipynb (sections 4-6). The logic is unchanged.
Differences to the notebook:
  * the notebook globals MAX_ZERO and rf are function parameters here (`max_zero`, `rf`);
  * pick()/backtest() have an optional `weighting` parameter. The default 'inverse_vol' runs exactly
    the notebook code; 'equal' gives every selected stock the same weight (app option only);
  * the analysis code of notebook cells 18-24 (performance table, regressions, holdings, turnover)
    is wrapped in small functions so that the app contains no finance logic.

All return series are simple monthly returns in USD, indexed by month-end dates.
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm

# prospectus settings (notebook configuration cell)
BACKTEST_START = '2012-12-31'   # first portfolio is bought at this close, fund value = 1
BACKTEST_END = '2025-12-31'
N_STOCKS = 20
LOOKBACK = 60        # months of returns used for the volatility
TC_RATE = 0.0015     # trading cost per unit of value traded
MGMT_FEE = 0.0030    # management fee per year, charged monthly
MAX_ZERO = 0.10      # stocks with more zero-return months than this in the window are treated as stale
WEIGHTING = 'inverse_vol'


# ---------------------------------------------------------------------------
# Strategy (notebook section 4)
# ---------------------------------------------------------------------------

def trailing_vol(ret, ret_loc, date, lookback, max_zero=MAX_ZERO):
    """Annualised volatility of monthly USD returns over the `lookback` months up to `date`.

    Only data up to `date` is used (no look-ahead). A stock needs a complete window, and stocks
    whose local-currency price did not move in more than `max_zero` of the months are dropped,
    because stale prices would look like low volatility.
    """
    win = ret.loc[:date].iloc[-lookback:]
    full = win.columns[win.notna().all()]                       # complete history only
    zero_share = (ret_loc.loc[win.index, full] == 0).mean()     # flat prices would look like low volatility
    keep = zero_share[zero_share <= max_zero].index
    vol = win[keep].std() * np.sqrt(12)
    return vol[vol > 0]


def pick(ret, ret_loc, date, n, lookback, max_zero=MAX_ZERO, weighting=WEIGHTING):
    """Select the n lowest-volatility stocks at `date` and return (weights, vols)."""
    vol = trailing_vol(ret, ret_loc, date, lookback, max_zero)
    vol = vol.sort_index().sort_values(kind='stable').head(n)   # ties broken by ticker
    if weighting == 'inverse_vol':
        w = (1 / vol) / (1 / vol).sum()                         # w_i = (1/sigma_i) / sum_j (1/sigma_j)
    elif weighting == 'equal':
        w = pd.Series(1.0 / len(vol), index=vol.index)
    else:
        raise ValueError(f"unknown weighting '{weighting}'")
    return w, vol


def backtest(ret, ret_loc, start, end, n=20, lookback=60, tc=0.0, fee=0.0,
             max_zero=MAX_ZERO, weighting=WEIGHTING):
    """Run the yearly low-volatility strategy from `start` (first purchase) to `end`.

    Returns a dict with monthly 'gross' and 'net' returns, 'turnover' per rebalance date,
    'weights' (one row per selection date) and 'vols' of the selected stocks.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    months = ret.index[(ret.index > start) & (ret.index <= end)]

    w, vol = pick(ret, ret_loc, start, n, lookback, max_zero, weighting)
    weights, vols, turnover = {start: w}, {start: vol}, {start: 1.0}
    gross, net = {}, {}

    for m in months:
        r = ret.loc[m, w.index]
        assert r.notna().all(), f'missing return for a held stock in {m:%Y-%m}'
        rp = (w * r).sum()
        w = w * (1 + r) / (1 + rp)              # weights after this month's price moves

        cost = 0.0
        if m.month == 12 and m < end:           # December close: select and trade with data up to today
            w_new, vol = pick(ret, ret_loc, m, n, lookback, max_zero, weighting)
            turnover[m] = w_new.sub(w, fill_value=0).abs().sum()
            cost = tc * turnover[m]
            w = w_new
            weights[m], vols[m] = w, vol

        gross[m] = rp
        net[m] = (1 + rp) * (1 - fee / 12) * (1 - cost) - 1

    return {'gross': pd.Series(gross), 'net': pd.Series(net), 'turnover': pd.Series(turnover),
            'weights': pd.DataFrame(weights).T.fillna(0), 'vols': pd.DataFrame(vols).T}


# ---------------------------------------------------------------------------
# Performance measures (notebook section 6)
# ---------------------------------------------------------------------------

def cagr(r):
    return (1 + r).prod() ** (12 / len(r)) - 1


def sharpe(r, rf):
    ex = r - rf
    return 12 * ex.mean() / (np.sqrt(12) * ex.std())


def max_drawdown(r):
    v = pd.concat([pd.Series([1.0]), (1 + r).cumprod()])     # includes the start value of 1
    return (v / v.cummax() - 1).min()


def against(r, rb, rf):
    # regression of excess returns on benchmark excess returns, plus tracking error and information ratio
    fit = sm.OLS(r - rf, sm.add_constant(rb - rf)).fit()
    alpha, beta = fit.params.iloc[0], fit.params.iloc[1]
    active = r - rb
    te = np.sqrt(12) * active.std()
    return {'beta': beta, 'alpha (%)': 1200 * alpha, 't(alpha)': fit.tvalues.iloc[0], 'R2': fit.rsquared,
            'tracking error (%)': 100 * te, 'IR': 12 * active.mean() / te,
            'IR regression': 12 * alpha / (np.sqrt(12) * fit.resid.std())}


# ---------------------------------------------------------------------------
# Analysis tables (notebook cells 18-24), used by the app and the tests
# ---------------------------------------------------------------------------

FUNDS = ['Fund (net)', 'Fund (gross)']
BENCHMARKS = ['Min Vol benchmark', 'MSCI World']


def performance(res, bench_ret, rf_m, start=BACKTEST_START):
    """Monthly returns of fund and benchmarks, value of 1 USD and the risk-free rate (cell 22)."""
    perf = pd.DataFrame({'Fund (net)': res['net'], 'Fund (gross)': res['gross'],
                         'Min Vol benchmark': bench_ret['Min Vol benchmark'],
                         'MSCI World': bench_ret['MSCI World']})
    perf = perf.loc[res['net'].index]
    rf = rf_m.loc[perf.index]

    # value of 1 USD, starting at 1 on the day of the first purchase
    wealth = (1 + perf).cumprod()
    wealth.loc[pd.Timestamp(start)] = 1.0
    wealth = wealth.sort_index()
    return perf, wealth, rf


def stats_table(perf, wealth, rf):
    """Avg return, CAGR, volatility, Sharpe, max drawdown and end value per series (cell 23)."""
    return pd.DataFrame({'Avg return (%)': 1200 * perf.mean(),
                         'CAGR (%)': 100 * perf.apply(cagr),
                         'Volatility (%)': 100 * np.sqrt(12) * perf.std(),
                         'Sharpe': perf.apply(sharpe, rf=rf),
                         'Max drawdown (%)': 100 * perf.apply(max_drawdown),
                         'Value of 1 USD': wealth.iloc[-1]}).T


def regression_table(perf, rf):
    """Beta, alpha, t(alpha), R2, tracking error and IR of both fund series vs both benchmarks (cell 23)."""
    return pd.DataFrame({(f, b): against(perf[f], perf[b], rf)
                         for f in FUNDS for b in BENCHMARKS}).T


def calendar_years(perf):
    """Calendar-year returns in % (cell 24)."""
    return 100 * ((1 + perf).groupby(perf.index.year).prod() - 1)


def holdings(res, universe):
    """Long table of all holdings; the portfolio selected in December Y is held during Y+1 (cell 18)."""
    H = res['weights'].stack().rename('weight').reset_index()
    H.columns = ['date', 'stock', 'weight']
    H = H[H['weight'] > 0].join(universe[['name', 'country', 'sector']], on='stock')
    H['held_in'] = H['date'].dt.year + 1
    H['vol'] = [res['vols'].loc[d, s] for d, s in zip(H['date'], H['stock'])]
    return H


def sector_mix(H):
    """Sector weights in % by year held, largest sectors first (cell 19)."""
    mix = H.pivot_table(index='sector', columns='held_in', values='weight', aggfunc='sum', fill_value=0) * 100
    return mix.loc[mix.mean(axis=1).sort_values(ascending=False).index]


def rebalance_table(res, H, tc):
    """New names, turnover and trading cost at each December; first row = initial purchase (cell 20)."""
    rows = []
    prev = set()
    for d in res['weights'].index:
        cur = set(H.loc[H['date'] == d, 'stock'])
        rows.append({'date': d.date(), 'new names': len(cur - prev),
                     'turnover (%)': 100 * res['turnover'][d], 'cost (bp)': 1e4 * tc * res['turnover'][d]})
        prev = cur
    return pd.DataFrame(rows).set_index('date')


def run(data, n=N_STOCKS, lookback=LOOKBACK, tc=TC_RATE, fee=MGMT_FEE,
        max_zero=MAX_ZERO, weighting=WEIGHTING, start=BACKTEST_START, end=BACKTEST_END):
    """Backtest plus every table the app shows.

    `data` is a dict with ret_usd, ret_local, bench_ret, rf_m (Series) and universe (index = Yahoo ticker).
    """
    res = backtest(data['ret_usd'], data['ret_local'], start, end, n, lookback, tc, fee, max_zero, weighting)
    perf, wealth, rf = performance(res, data['bench_ret'], data['rf_m'], start)
    H = holdings(res, data['universe'])
    rebal = rebalance_table(res, H, tc)
    return {'res': res, 'perf': perf, 'wealth': wealth, 'rf': rf,
            'stats': stats_table(perf, wealth, rf), 'reg': regression_table(perf, rf),
            'calendar': calendar_years(perf), 'holdings': H, 'sectors': sector_mix(H),
            'rebalance': rebal,
            'avg_turnover': rebal['turnover (%)'].iloc[1:].mean(),    # first row is the purchase from cash
            'n_stocks_held': H['stock'].nunique()}
