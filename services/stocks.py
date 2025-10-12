# services/stocks.py
import yfinance as yf
import pandas as pd
from typing import Tuple, List, Dict

def get_stock_history(ticker: str, start_date: str, end_date: str) -> Tuple[List[Dict], str]:
    """
    Returns (stock_data_list, currency_code)
    stock_data_list = [{"date": "YYYY-MM-DD", "close": float}, ...]
    currency_code = e.g. "USD", "INR" or None
    """
    stock = yf.Ticker(ticker)
    # Try to get currency from info; if missing return None
    currency = None
    try:
        info = stock.info
        currency = info.get("currency", None)
    except Exception:
        currency = None

    # Fetch daily history
    hist = stock.history(start=start_date, end=end_date, interval="1d")
    if hist.empty:
        return [], currency

    hist.index = pd.to_datetime(hist.index).tz_localize(None)
    # Convert to list of dicts with date strings
    stock_data = [
        {"date": str(idx.date()), "close": float(row["Close"])}
        for idx, row in hist.iterrows()
    ]
    print(f"Fetched stock history for {ticker} from {start_date} to {end_date} (currency={currency})")
    return stock_data, currency
