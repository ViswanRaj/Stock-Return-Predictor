from pathlib import Path
import time
import requests
import pandas as pd

from data_loader import fetch_stock_data


instruments = {
    "stocks": ["AAPL", "MSFT", "NVDA"],
    "crypto": ["BTC/USD", "ETH/USD"],
    "forex": ["EUR/USD", "GBP/USD"],
    "commodities": ["XAU/USD"],
}

DATA_FOLDER = Path("data/raw")
DATA_FOLDER.mkdir(parents=True, exist_ok=True)

for market, symbols in instruments.items():

    for symbol in symbols:

        safe_symbol = symbol.replace("/", "_")
        file_path = DATA_FOLDER / f"{safe_symbol}.csv"

        # Skip instruments already collected successfully
        if file_path.exists():
            print(f"Already collected {symbol}. Skipping.")
            continue

        print(f"\nDownloading {symbol} ({market})...")

        try:
            df = fetch_stock_data(symbol, outputsize=500)

            df["symbol"] = symbol
            df["market"] = market

            df.to_csv(file_path, index=False)

            print(f"Saved {len(df)} rows to {file_path}")

        except requests.HTTPError as error:
            if error.response is not None and error.response.status_code == 429:
                print("API rate limit reached. Stopping collection.")
                print("Wait before trying again.")
                raise SystemExit(1)
            print(f"HTTP error for {symbol}: {error}")

        except (ValueError, requests.RequestException) as error:
            print(f"Could not collect {symbol}: {error}")

        # Pause between API requests
        time.sleep(15)
