"""Streamlit app for the Global Low-Volatility Equity Fund (Group CX, 2270 Financial Modeling, Nova SBE).

UI only: all calculations are in strategy.py, which is a copy of the notebook's code.
Data comes from the committed snapshot in data/*.parquet (see data/build_data.py); nothing is downloaded here.

Run:  streamlit run app.py
"""

import os

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import strategy as S

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')

NAVY, MID, LIGHT, GREY = '#14213D', '#7D8FB3', '#C9D2E3', '#A9A9A9'
SERIES_COLORS = {'Fund (net)': NAVY, 'Fund (gross)': MID, 'Min Vol benchmark': '#E07A1F', 'MSCI World': GREY}
SERIES_LABELS = {'Fund (net)': 'Fund (net of costs and fee)', 'Fund (gross)': 'Fund (gross)',
                 'Min Vol benchmark': 'MSCI World Minimum Volatility', 'MSCI World': 'MSCI World'}

MEMBERS = ('Florian Bernleithner, Timea Lopusanová, Jan Miskiewicz, Tassilo von Mylius, '
           'Klaus Oberrauch, Emma Sharifian')

# prospectus settings = widget defaults; the keys are the widget keys in st.session_state
DEFAULTS = {'n': S.N_STOCKS, 'lookback': S.LOOKBACK, 'tc_bp': round(S.TC_RATE * 1e4),
            'fee_pct': S.MGMT_FEE * 100, 'weighting': 'Inverse volatility', 'bench': 'Min Vol benchmark'}
WEIGHTING = {'Inverse volatility': 'inverse_vol', 'Equal weight': 'equal'}
BENCH_LABEL = {'Min Vol benchmark': 'MSCI World Min Vol', 'MSCI World': 'MSCI World'}

st.set_page_config(page_title='Low-Vol Fund Backtest', page_icon='📉', layout='wide')


# ---------------------------------------------------------------------------
# Data and backtest (cached)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False)
def load_data():
    d = {k: pd.read_parquet(os.path.join(DATA_DIR, f'{k}.parquet'))
         for k in ['ret_usd', 'ret_local', 'bench_ret', 'rf_m', 'universe']}
    d['rf_m'] = d['rf_m']['rf_m']
    return d


@st.cache_data(show_spinner=False, max_entries=64)
def run_backtest(n, lookback, tc, fee, weighting):
    return S.run(load_data(), n=n, lookback=lookback, tc=tc, fee=fee, weighting=weighting)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def reset():
    for k, v in DEFAULTS.items():
        st.session_state[k] = v


for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)

with st.sidebar:
    st.header('Assumptions')
    st.slider('Number of stocks', 5, 50, key='n',
              help='The N stocks with the lowest trailing volatility are bought every December.')
    st.select_slider('Volatility window (months)', options=[24, 36, 48, 60], key='lookback',
                     help='Months of past USD returns used to measure each stock\'s volatility.')
    st.slider('Trading cost (bp per unit traded)', 0, 50, step=1, key='tc_bp',
              help='Cost at each rebalance = trading cost × turnover.')
    st.slider('Management fee (% p.a.)', 0.0, 1.0, step=0.05, format='%.2f', key='fee_pct',
              help='Charged monthly as fee / 12.')
    st.radio('Weighting', list(WEIGHTING), key='weighting',
             help='Inverse volatility: weight ∝ 1 / volatility (prospectus). Equal weight: 1 / N each.')
    st.radio('Main benchmark for alpha, beta and IR', list(BENCH_LABEL), key='bench',
             format_func=BENCH_LABEL.get)
    st.button('Reset to prospectus settings', on_click=reset, use_container_width=True)
    st.caption('Data: Yahoo Finance snapshot (monthly, USD). Backtest Jan 2013 – Dec 2025.')

ss = st.session_state
params = dict(n=int(ss.n), lookback=int(ss.lookback), tc=ss.tc_bp / 1e4, fee=round(ss.fee_pct, 4) / 100,
              weighting=WEIGHTING[ss.weighting])
bench = ss.bench
is_prospectus = all(ss[k] == v for k, v in DEFAULTS.items() if k != 'bench') and \
    abs(ss.fee_pct - DEFAULTS['fee_pct']) < 1e-9

with st.spinner('Running backtest…'):
    base = run_backtest(S.N_STOCKS, S.LOOKBACK, S.TC_RATE, S.MGMT_FEE, S.WEIGHTING)
    out = base if is_prospectus else run_backtest(**params)


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------

st.title('Global Low-Volatility Equity Fund')
st.markdown('Every December, buy the **lowest-volatility stocks of the MSCI World**, weight them by inverse '
            'volatility and hold them for a year. Backtest in USD, January 2013 – December 2025.')
st.caption(f'Group CX · 2270 Financial Modeling · Nova SBE  \n{MEMBERS}')

if is_prospectus:
    st.success('✓ Matches prospectus: the numbers below are the ones in our prospectus.')
else:
    changed = [f'{k}' for k in ['n', 'lookback', 'tc_bp', 'fee_pct', 'weighting'] if ss[k] != DEFAULTS[k]]
    names = {'n': 'number of stocks', 'lookback': 'volatility window', 'tc_bp': 'trading cost',
             'fee_pct': 'management fee', 'weighting': 'weighting'}
    st.warning('Modified assumptions (' + ', '.join(names[c] for c in changed) +
               '). The small numbers under each figure show the change vs the prospectus.')


# ---------------------------------------------------------------------------
# KPI tiles
# ---------------------------------------------------------------------------

def tile(col, label, value, base_value, fmt, unit='', inverse=False):
    # delta vs the prospectus run; differences of percentages are in percentage points (pp)
    diff = value - base_value
    delta = None if is_prospectus else f'{diff:+{fmt}}' + (' pp' if unit else '')
    col.metric(label, f'{value:{fmt}}{unit}', delta, delta_color='inverse' if inverse else 'normal')


st.subheader('Fund (net) – key figures')
stats, bstats = out['stats']['Fund (net)'], base['stats']['Fund (net)']
c = st.columns(5)
tile(c[0], 'CAGR', stats['CAGR (%)'], bstats['CAGR (%)'], '.2f', ' %')
tile(c[1], 'Volatility', stats['Volatility (%)'], bstats['Volatility (%)'], '.2f', ' %', inverse=True)
tile(c[2], 'Sharpe ratio', stats['Sharpe'], bstats['Sharpe'], '.2f')
tile(c[3], 'Max drawdown', stats['Max drawdown (%)'], bstats['Max drawdown (%)'], '.2f', ' %')
tile(c[4], 'Value of 1 USD', stats['Value of 1 USD'], bstats['Value of 1 USD'], '.2f')

reg, breg = out['reg'].loc[('Fund (net)', bench)], base['reg'].loc[('Fund (net)', bench)]
st.markdown(f'**vs {BENCH_LABEL[bench]}** (main benchmark)')
c = st.columns(5)
tile(c[0], 'Beta', reg['beta'], breg['beta'], '.3f')
tile(c[1], 'Alpha (p.a.)', reg['alpha (%)'], breg['alpha (%)'], '.3f', ' %')
tile(c[2], 't(alpha)', reg['t(alpha)'], breg['t(alpha)'], '.2f')
tile(c[3], 'Tracking error', reg['tracking error (%)'], breg['tracking error (%)'], '.2f', ' %', inverse=True)
tile(c[4], 'Information ratio', reg['IR'], breg['IR'], '.3f')


# ---------------------------------------------------------------------------
# Cumulative performance
# ---------------------------------------------------------------------------

st.subheader('Value of 1 USD invested on 31 Dec 2012')
wealth = out['wealth']
fig = go.Figure()
for col in ['Fund (net)', 'Fund (gross)', 'Min Vol benchmark', 'MSCI World']:
    fig.add_trace(go.Scatter(x=wealth.index, y=wealth[col], name=SERIES_LABELS[col], mode='lines',
                             line=dict(color=SERIES_COLORS[col], width=2.4 if col == 'Fund (net)' else 1.6,
                                       dash='dot' if col == 'Fund (gross)' else 'solid'),
                             hovertemplate='%{y:.2f}'))
fig.update_layout(height=420, hovermode='x unified', margin=dict(l=10, r=10, t=10, b=10),
                  yaxis_title='Value of 1 USD', legend=dict(orientation='h', y=-0.12),
                  plot_bgcolor='white')
fig.update_yaxes(gridcolor='gainsboro')
st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

st.subheader('Performance')
st.dataframe(out['stats'].rename(columns=SERIES_LABELS).style.format('{:.2f}'), use_container_width=True)
st.caption('Avg return = 12 × mean monthly return; volatility = √12 × std; Sharpe on excess returns over the '
           'T-bill rate; max drawdown from the value of 1 USD including the start value.')

st.subheader('Regression on benchmark excess returns')
order = [bench] + [b for b in S.BENCHMARKS if b != bench]     # main benchmark first
reg_tbl = out['reg'].reindex([(f, b) for f in S.FUNDS for b in order]).reset_index()
reg_tbl.columns = ['Series', 'Benchmark'] + list(out['reg'].columns)
reg_tbl['Benchmark'] = reg_tbl['Benchmark'].map(BENCH_LABEL)
st.dataframe(reg_tbl.style.format({'beta': '{:.3f}', 'alpha (%)': '{:.3f}', 't(alpha)': '{:.3f}', 'R2': '{:.3f}',
                                   'tracking error (%)': '{:.3f}', 'IR': '{:.3f}', 'IR regression': '{:.3f}'}),
             use_container_width=True, hide_index=True)
st.caption('OLS of monthly fund excess returns on benchmark excess returns. Alpha = intercept × 12, beta not '
           'annualised. IR = annualised mean active return / tracking error; IR regression = alpha / '
           'annualised residual volatility.')


# ---------------------------------------------------------------------------
# Calendar years
# ---------------------------------------------------------------------------

st.subheader('Calendar-year returns')
cal = out['calendar']
fig = go.Figure()
for col in ['Fund (net)', 'Min Vol benchmark', 'MSCI World']:
    fig.add_trace(go.Bar(x=cal.index.astype(str), y=cal[col], name=SERIES_LABELS[col],
                         marker_color={'Fund (net)': NAVY, 'Min Vol benchmark': MID, 'MSCI World': LIGHT}[col],
                         marker_line=dict(color=NAVY, width=0.6), hovertemplate='%{y:.2f}%'))
fig.update_layout(barmode='group', height=380, margin=dict(l=10, r=10, t=10, b=10),
                  yaxis_title='Return (%)', legend=dict(orientation='h', y=-0.15), plot_bgcolor='white')
fig.update_yaxes(gridcolor='gainsboro', zerolinecolor='black')
st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Holdings
# ---------------------------------------------------------------------------

st.subheader('Holdings')
H = out['holdings']
years = sorted(H['held_in'].unique())
year = st.selectbox('Portfolio held in', years, index=len(years) - 1,
                    help='The portfolio selected at the December close of the previous year.')
hold = (H[H['held_in'] == year].sort_values('weight', ascending=False)
        .assign(vol=lambda d: 100 * d['vol'], weight=lambda d: 100 * d['weight'])
        [['stock', 'name', 'country', 'sector', 'vol', 'weight']])
st.dataframe(hold, hide_index=True, use_container_width=True, height=min(38 + 35 * len(hold), 460),
             column_config={'stock': 'Ticker', 'name': 'Name', 'country': 'Country', 'sector': 'Sector',
                            'vol': st.column_config.NumberColumn('Vol (%)', format='%.1f',
                                                                 help='Trailing volatility at selection'),
                            'weight': st.column_config.NumberColumn('Weight (%)', format='%.2f',
                                                                    help='Weight at purchase')})
st.caption(f'{len(hold)} stocks, selected at the December {year - 1} close. '
           f'{out["n_stocks_held"]} different stocks held over the whole backtest.')

# same style as prospectus Exhibit 3: the four largest sectors (by average weight) in navy shades,
# the rest grouped; hovering over "Other sectors" lists what it contains
mix = out['sectors']                                   # sorted by average weight, largest first
big, small = mix.index[:4], mix.index[4:]
other = mix.loc[small].sum()
other_text = [', '.join(f'{s} {mix.loc[s, y]:.1f}%' for s in small if mix.loc[s, y] > 0) or '–'
              for y in mix.columns]
years_x = mix.columns.astype(str)
fig = go.Figure()
for sector, color in zip(big, [NAVY, '#4A5D8A', MID, LIGHT]):
    fig.add_trace(go.Bar(x=years_x, y=mix.loc[sector], name=sector, marker_color=color,
                         marker_line=dict(color=NAVY, width=0.5), hovertemplate=sector + ': %{y:.1f}%<extra></extra>'))
fig.add_trace(go.Bar(x=years_x, y=other, name='Other sectors', marker_color='#F2F2F2',
                     marker_line=dict(color=NAVY, width=0.5), customdata=other_text,
                     hovertemplate='Other sectors: %{y:.1f}%<br>%{customdata}<extra></extra>'))
fig.update_layout(barmode='stack', bargap=0.3, height=420, margin=dict(l=10, r=10, t=30, b=10),
                  title=dict(text='Sector mix by year held (%)', font=dict(size=14)),
                  yaxis=dict(range=[0, 100], title='Share of portfolio (%)', gridcolor='gainsboro'),
                  xaxis=dict(type='category'),
                  legend=dict(orientation='h', y=-0.12, traceorder='normal'), plot_bgcolor='white')
st.plotly_chart(fig, use_container_width=True)


# ---------------------------------------------------------------------------
# Turnover and costs
# ---------------------------------------------------------------------------

st.subheader('Turnover and trading cost per rebalance')
rebal = out['rebalance'].copy()
rebal.index = pd.to_datetime(rebal.index)
fig = go.Figure()
fig.add_trace(go.Bar(x=rebal.index.year.astype(str), y=rebal['turnover (%)'], name='Turnover (%)',
                     marker_color=[LIGHT] + [NAVY] * (len(rebal) - 1), hovertemplate='%{y:.1f}%'))
fig.add_trace(go.Scatter(x=rebal.index.year.astype(str), y=rebal['cost (bp)'], name='Trading cost (bp)',
                         yaxis='y2', mode='lines+markers', line=dict(color='#E07A1F'),
                         hovertemplate='%{y:.1f} bp'))
fig.update_layout(height=360, margin=dict(l=10, r=10, t=10, b=10), plot_bgcolor='white',
                  xaxis_title='December close', yaxis=dict(title='Turnover (%)', gridcolor='gainsboro'),
                  yaxis2=dict(title='Cost (bp)', overlaying='y', side='right', rangemode='tozero'),
                  legend=dict(orientation='h', y=-0.25))
st.plotly_chart(fig, use_container_width=True)
annual = rebal.iloc[1:]                                   # first row is the purchase from cash
drag = out['stats'].loc['CAGR (%)', 'Fund (gross)'] - out['stats'].loc['CAGR (%)', 'Fund (net)']
st.caption(f'First bar = initial purchase from cash (100 %). Average per yearly rebalance: '
           f'{annual["new names"].mean():.1f} new names, turnover {annual["turnover (%)"].mean():.2f} %, '
           f'cost {annual["cost (bp)"].mean():.1f} bp. Costs and fee together reduce the CAGR by '
           f'{drag:.2f} percentage points a year.')


# ---------------------------------------------------------------------------
# Methodology
# ---------------------------------------------------------------------------

with st.expander('Methodology & assumptions'):
    st.markdown(r'''
**Universe.** Holdings of the iShares MSCI World ETF (URTH) on 25 November 2026, equity lines only (1,252 stocks,
1,241 with prices on Yahoo Finance).

**Data.** Monthly prices from Yahoo Finance (`auto_adjust=True`, i.e. total return), dated at the month-end and
converted to USD with month-end FX rates. Gaps are never filled. The app uses a snapshot of this data (built with
`data/build_data.py`, the notebook's download code), so it runs fast and gives exactly the prospectus numbers.

**Selection.** At every December close we compute each stock's annualised volatility of monthly USD returns over
the last *L* months, $\sigma_i = \sqrt{12}\cdot \text{std}(r_i)$. A stock needs a complete window, its volatility
must be above zero, and it is excluded as stale if more than 10 % of its months have a zero local-currency return.
Only data up to the selection date is used. The *N* lowest-volatility stocks are bought (ties broken by ticker).

**Weights.** Inverse volatility, $w_i = \dfrac{1/\sigma_i}{\sum_j 1/\sigma_j}$ (or $1/N$ with equal weight).
The portfolio is held for 12 months and the weights drift with prices.

**Costs and fee.** Turnover $= \sum_i |w_i^{new} - w_i^{drifted}|$, trading cost $=$ TC $\times$ turnover.
Net monthly return $= (1+r)(1-\text{fee}/12)(1-\text{cost}) - 1$.

**Benchmarks and risk-free rate.** MSCI World Minimum Volatility (iShares ETF MVOL.L, main benchmark) and MSCI
World (iShares ETF URTH), both after their own fees. Risk-free: 13-week T-bill yield (^IRX), known at the start
of the month, $r_f = (1 + y/100)^{1/12} - 1$.

**Metrics.** Avg return $= 12\cdot\bar r$; CAGR $= \prod(1+r)^{12/T} - 1$; volatility $= \sqrt{12}\cdot\sigma$;
Sharpe $= 12\,\overline{r-r_f} / (\sqrt{12}\,\sigma(r-r_f))$; alpha and beta from an OLS of fund excess returns on
benchmark excess returns (alpha $=$ intercept $\times 12$); IR $= 12\,\overline{r-r_b} / (\sqrt{12}\,\sigma(r-r_b))$;
max drawdown from the value of 1 USD including the start value.

**Limitations.**
- *Survivorship bias:* today's index members are used for the whole period, so the backtest is probably too
  optimistic. A point-in-time constituent list would fix this.
- *Timing:* selection and trade both happen at the December close; in practice the fund would trade a little later.
- *Currency:* month-end FX rates are applied to month-end local closes; the fund is not hedged.
- *Concentration:* 20 stocks, often in a few defensive sectors (utilities, staples, telecoms).
- *Benchmarks:* ETFs with fees and tracking differences; the Min Vol index uses sector and country caps, the fund none.
- *Data and costs:* Yahoo prices contain occasional errors; 15 bp trading cost and the fee are assumptions, market
  impact, custody and taxes are not modelled.
''')


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------

csv = out['perf'].assign(**{'Risk-free': out['rf']}).rename_axis('month').to_csv(float_format='%.8f')
st.download_button('Download monthly returns of this run (CSV)', csv, file_name='lowvol_monthly_returns.csv',
                   mime='text/csv')
st.caption('Source code, notebook and tests: see the GitHub repository. Built with AI coding assistance '
           '(Claude Code); results are verified against the notebook by automated tests.')
