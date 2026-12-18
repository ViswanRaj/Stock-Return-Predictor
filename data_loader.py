import os
import pandas as pd
import requests
from dotenv import load_dotenv

# Load variables from .env file
load_dotenv()

# Read the API key securely
API_KEY = os.getenv('TWELVE_DATA_API_KEY')

def fetch_stock_data(ticker, outputsize=500):
    #Check whether the API key exists
    if not API_KEY:
        raise ValueError(
            "API key not found. Check your .env file."
        )

    # Twelve Data API endpoint
    url = "https://api.twelvedata.com/time_series"

    # Parameters for the API request
    params = {
        "symbol": ticker.upper(),
        "interval": "1day",
        "outputsize": outputsize,
        "apikey": API_KEY
    }

    # Send the request
    response = requests.get(
        url, 
        params=params,
        timeout=30
    )

    # Raise an error for HTTP failures
    response.raise_for_status()

    # Convert the response to JSON
    data = response.json()

    # Check for API-level errors
    if "values" not in data:
        message = data.get(
            "message",
            "Unexpected response from Twelve Data."
        )
        raise ValueError(message)

    # Convert the returned observations into a DataFrame
    df = pd.DataFrame(data["values"])

    # Convert columns to appropriate data types
    df["datetime"] = pd.to_datetime(df["datetime"])

    numeric_columns = ["open", "high", "low", "close", "volume"]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors='coerce')

    # Sort from oldest date to newest date
    df = df.sort_values("datetime").reset_index(drop=True)


    # Return the cleaned data
    return df

if __name__ == "__main__":

    ticker = "XAU/USD"  # Example ticker
    try:
        stock_df = fetch_stock_data(ticker)

        print(f"\nStock: {ticker}")
        print(f"Rows retrieved: {len(stock_df)}")
        print("\nFirst five rows:")
        print(stock_df.head())

        print("\nLatest five rows:")
        print(stock_df.tail())

        print("\nData types:")
        print(stock_df.dtypes)

    except (ValueError, requests.RequestException) as error:
        print("Could not retrieve stock data:", error)