"""Download the data snapshot used by the app.

The code is copied from notebook/GroupCX_LowVol_Backtest.ipynb (sections 2 and 3) without changes to the
logic: same universe, same Yahoo tickers, same monthly prices with auto_adjust=True, same month-end dates,
same FX conversion and the same lagged risk-free rate. The only change is that the results are written to
parquet files instead of staying in memory.

Run from the repository root:
    pip install -r requirements-build.txt
    python data/build_data.py

Output (in data/):
    ret_usd.parquet    monthly USD returns of every stock          (months x Yahoo tickers)
    ret_local.parquet  monthly local-currency returns              (used for the stale-price filter)
    bench_ret.parquet  monthly returns of 'Min Vol benchmark' and 'MSCI World'
    rf_m.parquet       monthly risk-free rate, already lagged one month (column 'rf_m')
    universe.parquet   ticker, name, sector, country, exchange, ccy; index = Yahoo ticker
"""

import logging
import os
import sys

import pandas as pd
import yfinance as yf

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from universe_raw import UNIVERSE_RAW  # noqa: E402

logging.getLogger('yfinance').setLevel(logging.CRITICAL)   # otherwise one line per delisted ticker

# sample (prices start 60 months before the first selection)
DATA_START = '2007-12-01'
DATA_END = '2025-12-31'
BACKTEST_START = '2012-12-31'

# benchmarks and risk-free rate
MINVOL = 'MVOL.L'    # iShares Edge MSCI World Minimum Volatility ETF, USD line (main benchmark)
WORLD = 'URTH'       # iShares MSCI World ETF
RF = '^IRX'          # 13-week US T-bill yield, annualised, in percent


# ---------------------------------------------------------------------------
# Yahoo tickers (notebook section 2)
# ---------------------------------------------------------------------------

# iShares writes the exchange name, Yahoo wants a suffix
SUFFIX = {'NYSE': '', 'NASDAQ': '', 'Cboe BZX': '',
          'Tokyo Stock Exchange': '.T', 'Toronto Stock Exchange': '.TO', 'London Stock Exchange': '.L',
          'Nyse Euronext - Euronext Paris': '.PA', 'Xetra': '.DE', 'Deutsche Boerse Xetra': '.DE',
          'Asx - All Markets': '.AX', 'SIX Swiss Exchange': '.SW', 'Nasdaq Omx Nordic': '.ST',
          'Euronext Amsterdam': '.AS', 'Borsa Italiana': '.MI', 'Hong Kong Exchanges And Clearing Ltd': '.HK',
          'Bolsa De Madrid': '.MC', 'Omx Nordic Exchange Copenhagen A/S': '.CO', 'Nasdaq Omx Helsinki Ltd.': '.HE',
          'Singapore Exchange': '.SI', 'Tel Aviv Stock Exchange': '.TA', 'Nyse Euronext - Euronext Brussels': '.BR',
          'Oslo Bors Asa': '.OL', 'Wiener Boerse Ag': '.VI', 'Irish Stock Exchange - All Market': '.IR',
          'Nyse Euronext - Euronext Lisbon': '.LS', 'New Zealand Exchange Ltd': '.NZ'}

# two Singapore REITs trade under a different code on Yahoo
OTHER_CODE = {'CICT': 'C38U.SI', 'CLAR': 'A17U.SI'}


def yahoo_ticker(ticker, exchange):
    if ticker in OTHER_CODE:
        return OTHER_CODE[ticker]
    if exchange not in SUFFIX or not any(ch.isalnum() for ch in ticker):
        return None
    t = ticker.strip()
    if exchange == 'London Stock Exchange':
        t = t.rstrip('.')                        # 'BP.' -> 'BP'
    if SUFFIX[exchange] == '.HK':
        t = t.zfill(4)                           # '1' -> '0001'
    t = t.replace(' ', '-').replace('.', '-')    # share classes: 'BRK B' -> 'BRK-B'
    return t + SUFFIX[exchange]


# ---------------------------------------------------------------------------
# Prices (notebook section 3)
# ---------------------------------------------------------------------------

def month_end(df):
    # Yahoo dates a monthly bar with the first day of the month; the close is the last close of that month
    df = df.copy()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    df.index = idx.to_period('M').to_timestamp(how='end').normalize()
    return df.groupby(level=0).last()


def get_prices(tickers, batch=100):
    end = (pd.Timestamp(DATA_END) + pd.Timedelta(days=1)).strftime('%Y-%m-%d')   # yfinance excludes the end date
    px = pd.DataFrame()
    todo = list(tickers)
    for attempt in range(2):          # second round only for tickers that came back empty (Yahoo throttling)
        for i in range(0, len(todo), batch):
            raw = yf.download(todo[i:i + batch], start=DATA_START, end=end, interval='1mo',
                              auto_adjust=True, progress=False)
            if len(raw):
                close = raw['Close'].dropna(axis=1, how='all')
                px = pd.concat([px, close], axis=1)
        todo = [t for t in tickers if t not in px.columns]
        if not todo:
            break
    print(len(tickers), 'requested,', len(todo), 'without data:', todo[:15])
    return month_end(px).reindex(columns=tickers)


def main():
    print('pandas', pd.__version__, '| yfinance', yf.__version__)

    universe = pd.DataFrame(UNIVERSE_RAW, columns=['ticker', 'name', 'sector', 'country', 'exchange', 'ccy'])
    universe['yf'] = [yahoo_ticker(t, e) for t, e in zip(universe['ticker'], universe['exchange'])]
    print('not on Yahoo:', list(universe.loc[universe['yf'].isna(), 'name']))
    universe = universe.dropna(subset=['yf']).set_index('yf')
    print(len(universe), 'tickers to download')

    px_local = get_prices(list(universe.index))

    # FX: Yahoo's 'EUR=X' is the number of euros per 1 USD, so USD price = local price / FX
    ccys = sorted(set(universe['ccy']) - {'USD'})
    fx = get_prices([c + '=X' for c in ccys])
    fx.columns = ccys
    fx['USD'] = 1.0

    # London and Tel Aviv quote in pence and agorot. The factor of 100 is constant and drops out of the returns.
    fx_stock = fx[universe['ccy']].set_axis(universe.index, axis=1).reindex(px_local.index)
    px_usd = px_local / fx_stock

    # simple monthly returns, gaps are not filled
    ret_usd = (px_usd / px_usd.shift(1) - 1).iloc[1:]
    ret_local = (px_local / px_local.shift(1) - 1).iloc[1:]
    print(ret_usd.shape[0], 'months,', px_usd.notna().any().sum(), 'stocks with USD prices')

    bench_px = get_prices([MINVOL, WORLD, RF])
    bench_ret = (bench_px[[MINVOL, WORLD]] / bench_px[[MINVOL, WORLD]].shift(1) - 1).iloc[1:]
    bench_ret.columns = ['Min Vol benchmark', 'MSCI World']

    # the T-bill yield known at the start of the month, converted to a monthly rate
    rf_m = ((1 + bench_px[RF].shift(1) / 100) ** (1 / 12) - 1).iloc[1:]

    missing = bench_ret.loc[BACKTEST_START:].isna().sum()
    print('missing benchmark months since', BACKTEST_START, ':', missing.to_dict())   # should be zero

    ret_usd.to_parquet(os.path.join(HERE, 'ret_usd.parquet'))
    ret_local.to_parquet(os.path.join(HERE, 'ret_local.parquet'))
    bench_ret.to_parquet(os.path.join(HERE, 'bench_ret.parquet'))
    rf_m.rename('rf_m').to_frame().to_parquet(os.path.join(HERE, 'rf_m.parquet'))
    universe.to_parquet(os.path.join(HERE, 'universe.parquet'))
    print('written to', HERE)


if __name__ == '__main__':
    main()
