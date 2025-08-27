import yfinance as yf
import os

def download_stock_data(ticker="AAPL", start="2018-01-01", end="2025-01-01", save_path="data/stock_data.csv"):
    """
    Download stock data from Yahoo Finance and save as CSV.

    Args:
        ticker (str): Stock symbol (e.g., 'AAPL', 'TSLA')
        start (str): Start date (YYYY-MM-DD)
        end (str): End date (YYYY-MM-DD)
        save_path (str): File path to save CSV
    """
    print(f"Downloading {ticker} data from {start} to {end}...")
    df = yf.download(ticker, start=start, end=end)
    df.to_csv(save_path)
    print(f"Data saved to {save_path}")
    return df

if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    download_stock_data()