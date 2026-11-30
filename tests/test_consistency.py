"""Consistency tests: the app's strategy code must reproduce the notebook.

Run from the repository root:  pytest -q

(a) default settings reproduce the prospectus reference values (CLAUDE.md)
(b) no look-ahead: a backtest on data cut at 2018-12-31 gives the same returns up to that date
(c) weights sum to 1 and every portfolio holds exactly N stocks
(d) the gross return matches a buy-and-hold recomputation with fixed share counts
(b)-(d) are the checks of notebook section 4 ("Checks").
"""

import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import strategy as S  # noqa: E402

TOL = 0.02          # tolerance for the reference values, see CLAUDE.md
CUT = '2018-12-31'  # look-ahead test date (as in the notebook)


def load_data():
    d = {k: pd.read_parquet(os.path.join(ROOT, 'data', f'{k}.parquet'))
         for k in ['ret_usd', 'ret_local', 'bench_ret', 'rf_m', 'universe']}
    d['rf_m'] = d['rf_m']['rf_m']
    return d


@pytest.fixture(scope='module')
def data():
    return load_data()


@pytest.fixture(scope='module')
def out(data):
    return S.run(data)   # prospectus settings


def run_bt(data, **kw):
    params = dict(n=S.N_STOCKS, lookback=S.LOOKBACK, tc=S.TC_RATE, fee=S.MGMT_FEE)
    params.update(kw)
    return S.backtest(data['ret_usd'], data['ret_local'], S.BACKTEST_START, S.BACKTEST_END, **params)


# ---------------------------------------------------------------------------
# (a) reference values
# ---------------------------------------------------------------------------

STATS_REF = {   # (row, column): value
    ('Value of 1 USD', 'Fund (net)'): 3.27,
    ('Value of 1 USD', 'Fund (gross)'): 3.45,
    ('Value of 1 USD', 'Min Vol benchmark'): 2.98,
    ('Value of 1 USD', 'MSCI World'): 4.21,
    ('CAGR (%)', 'Fund (net)'): 9.55,
    ('Avg return (%)', 'Fund (net)'): 9.82,
    ('Volatility (%)', 'Fund (net)'): 11.51,
    ('Sharpe', 'Fund (net)'): 0.71,
    ('Max drawdown (%)', 'Fund (net)'): -16.37,
}

REG_REF = {     # (benchmark, column): value, for Fund (net)
    ('MSCI World', 'beta'): 0.534,
    ('MSCI World', 'alpha (%)'): 2.608,
    ('MSCI World', 'IR'): -0.207,
    ('Min Vol benchmark', 'beta'): 0.988,
    ('Min Vol benchmark', 'alpha (%)'): 0.965,
    ('Min Vol benchmark', 'IR'): 0.149,
}


@pytest.mark.parametrize('key,ref', STATS_REF.items(), ids=[f'{r}|{c}' for r, c in STATS_REF])
def test_reference_stats(out, key, ref):
    assert out['stats'].loc[key] == pytest.approx(ref, abs=TOL)


@pytest.mark.parametrize('key,ref', REG_REF.items(), ids=[f'{b}|{c}' for b, c in REG_REF])
def test_reference_regression(out, key, ref):
    bench, col = key
    assert out['reg'].loc[('Fund (net)', bench), col] == pytest.approx(ref, abs=TOL)


def test_reference_turnover_and_holdings(out):
    assert out['avg_turnover'] == pytest.approx(69.45, abs=TOL)
    assert out['n_stocks_held'] == 83
    assert len(out['res']['weights']) == 13          # one selection per December 2012-2024
    assert len(out['res']['net']) == 156             # Jan 2013 - Dec 2025


def test_sample_period(out):
    net = out['res']['net']
    assert net.index[0] == pd.Timestamp('2013-01-31')
    assert net.index[-1] == pd.Timestamp('2025-12-31')
    assert out['wealth'].index[0] == pd.Timestamp(S.BACKTEST_START)
    assert (out['wealth'].iloc[0] == 1.0).all()
    assert out['perf'].notna().all().all()


# ---------------------------------------------------------------------------
# (b) no look-ahead
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('kw', [{}, {'n': 5, 'lookback': 24}, {'weighting': 'equal'}],
                         ids=['default', 'N5_lb24', 'equal_weight'])
def test_no_look_ahead(data, kw):
    full = run_bt(data, **kw)
    params = dict(n=S.N_STOCKS, lookback=S.LOOKBACK, tc=S.TC_RATE, fee=S.MGMT_FEE)
    params.update(kw)
    cut = S.backtest(data['ret_usd'].loc[:CUT], data['ret_local'].loc[:CUT], S.BACKTEST_START, CUT, **params)
    # notebook check: gross returns up to the cut date are identical
    assert np.allclose(cut['gross'], full['gross'].loc[:CUT])
    # net returns too, except the cut month itself: a backtest does not trade on its own end date
    # (`m < end`), so the December 2018 trading cost only appears in the full run
    before = full['net'].index < pd.Timestamp(CUT)
    assert np.allclose(cut['net'].iloc[:-1], full['net'][before])
    # the selections made before the cut date are identical as well
    w_full = full['weights'].loc[full['weights'].index < pd.Timestamp(CUT)]
    w_cut = cut['weights'].reindex(index=w_full.index, columns=w_full.columns, fill_value=0)
    assert len(w_full) == len(cut['weights'])
    assert np.allclose(w_cut, w_full)


# ---------------------------------------------------------------------------
# (c) weights
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('n,lookback,weighting',
                         [(20, 60, 'inverse_vol'), (5, 24, 'inverse_vol'), (50, 60, 'inverse_vol'),
                          (20, 36, 'equal')])
def test_weights(data, n, lookback, weighting):
    res = run_bt(data, n=n, lookback=lookback, weighting=weighting)
    w = res['weights']
    assert np.allclose(w.sum(axis=1), 1)
    assert ((w > 0).sum(axis=1) == n).all()
    assert (w >= 0).all().all()


def test_inverse_vol_weights(out):
    # w_i = (1/vol_i) / sum_j (1/vol_j) at every selection date
    res = out['res']
    for d in res['weights'].index:
        vol = res['vols'].loc[d].dropna()
        expected = (1 / vol) / (1 / vol).sum()
        assert np.allclose(res['weights'].loc[d, vol.index], expected)


# ---------------------------------------------------------------------------
# (d) buy-and-hold recomputation of the gross return (notebook check 3)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('weighting', ['inverse_vol', 'equal'])
def test_gross_matches_buy_and_hold(data, weighting):
    res = run_bt(data, weighting=weighting)
    ret_usd = data['ret_usd']
    dates = list(res['weights'].index) + [pd.Timestamp(S.BACKTEST_END)]
    check = []
    for d0, d1 in zip(dates[:-1], dates[1:]):
        w0 = res['weights'].loc[d0]
        w0 = w0[w0 > 0]
        value = (1 + ret_usd.loc[d0:d1, w0.index].iloc[1:]).cumprod().mul(w0, axis=1).sum(axis=1)
        check.append(value / value.shift(1).fillna(1) - 1)
    check = pd.concat(check)
    assert (check - res['gross']).abs().max() < 1e-12


def test_net_return_formula(out):
    # net = (1 + gross)(1 - fee/12)(1 - cost) - 1, with cost = TC x turnover in December
    res = out['res']
    cost = (S.TC_RATE * res['turnover'].iloc[1:]).reindex(res['gross'].index, fill_value=0)
    expected = (1 + res['gross']) * (1 - S.MGMT_FEE / 12) * (1 - cost) - 1
    assert np.allclose(res['net'], expected)
