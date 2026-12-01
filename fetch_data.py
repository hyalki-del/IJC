import json
from datetime import datetime, timedelta
import pandas as pd
import yfinance as yf
from tefas import Crawler

def calc_return(series: pd.Series, days: int):
    series = series.dropna()
    if len(series) < 2:
        return 0.0
    target_date = series.index[-1] - timedelta(days=days)
    past = series[series.index <= target_date]
    start_val = past.iloc[-1] if not past.empty else series.iloc[0]
    end_val = series.iloc[-1]
    return round(((end_val - start_val) / start_val) * 100, 2)

def fetch_all():
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=375)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    # 1. TEFAS üzerinden IJC verisi
    tefas = Crawler()
    ijc_raw = tefas.fetch(start=start_str, end=end_str, name="IJC", columns=["date", "price"])
    ijc_raw["date"] = pd.to_datetime(ijc_raw["date"])
    ijc_series = ijc_raw.sort_values("date").set_index("date")["price"]

    # 2. Yahoo Finance üzerinden XSD, XUTEK ve USD/TRY
    tickers = ["XSD", "XUTEK.IS", "TRY=X"]
    yf_data = yf.download(tickers, start=start_str, end=end_str, progress=False)["Close"]
    yf_data.index = pd.to_datetime(yf_data.index).tz_localize(None)

    # Ortak tarih ekseninde birleştirme
    df = pd.DataFrame(index=yf_data.index.union(ijc_series.index)).sort_index()
    df["IJC"] = ijc_series
    df["XSD"] = yf_data["XSD"]
    df["XUTEK"] = yf_data["XUTEK.IS"]
    df["USDTRY"] = yf_data["TRY=X"]
    df = df.ffill().dropna()

    # Son 365 günü filtrele
    cutoff = df.index[-1] - timedelta(days=365)
    df = df[df.index >= cutoff]

    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M UTC"),
        "dates": df.index.strftime("%d.%m.%Y").tolist(),
        "series": {
            "IJC": [round(float(x), 6) for x in df["IJC"]],
            "XSD": [round(float(x), 2) for x in df["XSD"]],
            "XUTEK": [round(float(x), 2) for x in df["XUTEK"]],
            "USDTRY": [round(float(x), 4) for x in df["USDTRY"]],
        },
        "returns": {
            "IJC": {"1M": calc_return(df["IJC"], 30), "3M": calc_return(df["IJC"], 90), "6M": calc_return(df["IJC"], 180), "12M": calc_return(df["IJC"], 365)},
            "XSD": {"1M": calc_return(df["XSD"], 30), "3M": calc_return(df["XSD"], 90), "6M": calc_return(df["XSD"], 180), "12M": calc_return(df["XSD"], 365)},
            "XUTEK": {"1M": calc_return(df["XUTEK"], 30), "3M": calc_return(df["XUTEK"], 90), "6M": calc_return(df["XUTEK"], 180), "12M": calc_return(df["XUTEK"], 365)},
            "USDTRY": {"1M": calc_return(df["USDTRY"], 30), "3M": calc_return(df["USDTRY"], 90), "6M": calc_return(df["USDTRY"], 180), "12M": calc_return(df["USDTRY"], 365)},
        }
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    fetch_all()
