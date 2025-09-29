import yfinance as yf
import pandas as pd

def get_stock_history(ticker: str, start_date: str, end_date: str):
    stock = yf.Ticker(ticker)
    hist = stock.history(start=start_date, end=end_date, interval="1d")
    if hist.empty:
        return []

    hist.index = pd.to_datetime(hist.index).tz_localize(None)
    print(f"Fetched stock history for {ticker} from {start_date} to {end_date}")
    return [
        {"date": str(idx.date()), "close": float(row["Close"])}
        for idx, row in hist.iterrows()
    ]
