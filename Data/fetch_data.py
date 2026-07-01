"""
Refreshes Data/TestData/*.csv with real, up-to-date monthly adjusted-close
history pulled from Yahoo Finance. Replaces the old synthetic/backfilled
CSVs (which claimed history back to the 1970s-80s for ETFs that didn't
list until the 2000s, and had stale/blank trailing rows).

Run directly: python3 Data/fetch_data.py
"""
import os
import yfinance as yf
import pandas as pd

TICKERS = ['JNK', 'LQD', 'TLT', 'IEF', 'EEM', 'EZU', 'EWJ', 'IWM',
           'SPY', 'QQQ', 'GLD', 'DBC', 'VNQ']

CASH_PROXY_TICKER = 'BIL'  # SPDR Bloomberg 1-3 Month T-Bill ETF
CASH_FALLBACK_START = '1993-01-31'  # flat NAV before BIL's 2007-05 listing

OUT_DIR = os.path.join(os.path.dirname(__file__), 'TestData')


def fetch_monthly(ticker: str) -> pd.Series:
    df = yf.download(ticker, period='max', interval='1mo',
                      auto_adjust=True, progress=False)
    close = df['Close'][ticker].dropna()
    close.index = close.index + pd.offsets.MonthEnd(0)
    close.name = ticker
    # Drop the current, not-yet-complete calendar month (its "close" is
    # just today's intraday/last price, not a real month-end close).
    today = pd.Timestamp.today().normalize()
    if len(close) and close.index[-1] > today:
        close = close.iloc[:-1]
    return close


def build_cash_series(bil: pd.Series) -> pd.Series:
    # Flat NAV of 100 before BIL existed, then chain BIL's real returns
    # onto that NAV from its listing date onward (no fake jump at the splice).
    flat_index = pd.date_range(CASH_FALLBACK_START, bil.index[0],
                                freq='ME', inclusive='left')
    flat = pd.Series(100.0, index=flat_index)
    chained = 100.0 * bil / bil.iloc[0]
    return pd.concat([flat, chained])


def write_csv(ticker: str, series: pd.Series):
    out = series.reset_index()
    out.columns = ['DATETIME', 'Adj Close']
    out['DATETIME'] = out['DATETIME'].dt.strftime('%m/%d/%Y')
    path = os.path.join(OUT_DIR, f'{ticker}.csv')
    out.to_csv(path, index=False)
    print(f'{ticker}: {series.index.min().date()} -> {series.index.max().date()} '
          f'({len(series)} rows) -> {path}')


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)

    bil = None
    for ticker in TICKERS:
        series = fetch_monthly(ticker)
        write_csv(ticker, series)
        if ticker == CASH_PROXY_TICKER:
            bil = series

    if bil is None:
        bil = fetch_monthly(CASH_PROXY_TICKER)

    cash_series = build_cash_series(bil)
    write_csv('CASH', cash_series)
