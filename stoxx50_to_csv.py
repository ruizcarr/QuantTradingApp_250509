import pandas as pd
import yfinance as yf

df = yf.download("^STOXX50E", start="1996-01-01", auto_adjust=False, progress=False)
if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df["Adj Close"] = df.get("Adj Close", df["Close"])
df["Volume"] = df.get("Volume", 0)
df = df.rename_axis("Date").reset_index()
df = df[["Date", "Open", "High", "Low", "Close", "Adj Close", "Volume"]]
df.to_csv("datasets/^STOXX50E.csv", index=False)
print("Primera fecha:", df["Date"].min(), "| filas:", len(df))