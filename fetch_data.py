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


def download_close(ticker: str, start_str: str, end_str: str) -> pd.Series:
    df = yf.download(ticker, start=start_str, end=end_str, progress=False, auto_adjust=False)
    if df is None or df.empty:
        return pd.Series(dtype="float64")
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.dropna()


def fetch_all():
    end_dt = datetime.now()
    start_dt = end_dt - timedelta(days=375)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")

    # 1. TEFAS IJC
    ijc_series = pd.Series(dtype="float64")
    try:
        tefas = Crawler()
        ijc_raw = tefas.fetch(start=start_str, end=end_str, name="IJC", columns=["date", "price"])
        if ijc_raw is not None and not ijc_raw.empty:
            ijc_raw["date"] = pd.to_datetime(ijc_raw["date"]).dt.tz_localize(None)
            ijc_series = ijc_raw.sort_values("date").set_index("date")["price"].dropna()
    except Exception as exc:
        print(f"TEFAS fetch warning: {exc}")

    # 2. Yahoo Finance series
    xsd_series = download_close("XSD", start_str, end_str)
    usd_series = download_close("TRY=X", start_str, end_str)

    # XUTEK.IS is unavailable on Yahoo Finance; fall back to XU100.IS if empty
    xutek_series = download_close("XUTEK.IS", start_str, end_str)
    bist_label = "XUTEK"
    if xutek_series.empty:
        xutek_series = download_close("XU100.IS", start_str, end_str)
        bist_label = "XU100 (XUTEK fallback)"

    all_indices = [s.index for s in [ijc_series, xsd_series, xutek_series, usd_series] if not s.empty]
    if not all_indices:
        raise RuntimeError("No data returned from any source.")

    union_index = all_indices[0]
    for idx in all_indices[1:]:
        union_index = union_index.union(idx)

    df = pd.DataFrame(index=union_index.sort_values())
    df["IJC"] = ijc_series
    df["XSD"] = xsd_series
    df["XUTEK"] = xutek_series
    df["USDTRY"] = usd_series
    df = df.ffill().bfill()

    # Drop rows only if all series are missing
    df = df.dropna(how="all")
    if df.empty:
        raise RuntimeError("Combined dataframe is empty after alignment.")

    cutoff = df.index[-1] - timedelta(days=365)
    df = df[df.index >= cutoff]

    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M UTC"),
        "bist_series_label": bist_label,
        "dates": df.index.strftime("%d.%m.%Y").tolist(),
        "series": {
            "IJC": [round(float(x), 6) if pd.notna(x) else None for x in df["IJC"]],
            "XSD": [round(float(x), 2) if pd.notna(x) else None for x in df["XSD"]],
            "XUTEK": [round(float(x), 2) if pd.notna(x) else None for x in df["XUTEK"]],
            "USDTRY": [round(float(x), 4) if pd.notna(x) else None for x in df["USDTRY"]],
        },
        "returns": {
            "IJC": {
                "1M": calc_return(df["IJC"], 30),
                "3M": calc_return(df["IJC"], 90),
                "6M": calc_return(df["IJC"], 180),
                "12M": calc_return(df["IJC"], 365),
            },
            "XSD": {
                "1M": calc_return(df["XSD"], 30),
                "3M": calc_return(df["XSD"], 90),
                "6M": calc_return(df["XSD"], 180),
                "12M": calc_return(df["XSD"], 365),
            },
            "XUTEK": {
                "1M": calc_return(df["XUTEK"], 30),
                "3M": calc_return(df["XUTEK"], 90),
                "6M": calc_return(df["XUTEK"], 180),
                "12M": calc_return(df["XUTEK"], 365),
            },
            "USDTRY": {
                "1M": calc_return(df["USDTRY"], 30),
                "3M": calc_return(df["USDTRY"], 90),
                "6M": calc_return(df["USDTRY"], 180),
                "12M": calc_return(df["USDTRY"], 365),
            },
        },
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    fetch_all()
