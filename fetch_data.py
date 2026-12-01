from datetime import datetime, timedelta, timezone
import json
import os
import pandas as pd
import requests
import yfinance as yf
from tefas import Crawler


def calc_period_return(series: pd.Series, days: int):
    s = series.dropna().sort_index()
    if s.empty:
        return None
    latest_date = s.index[-1]
    latest_val = float(s.iloc[-1])
    target_date = latest_date - timedelta(days=days)
    past = s[s.index <= target_date]
    if past.empty:
        past_val = float(s.iloc[0])
    else:
        past_val = float(past.iloc[-1])
    if past_val == 0:
        return None
    return round(((latest_val / past_val) - 1.0) * 100.0, 2)


def normalize_base100(series: pd.Series):
    s = series.dropna().sort_index()
    if s.empty:
        return []
    base = float(s.iloc[0])
    if base == 0:
        return []
    return [round((float(v) / base) * 100.0, 2) for v in s.values]


def fetch_ijc_series(days: int = 365) -> pd.Series:
    end_dt = datetime.now(timezone.utc).date()
    start_dt = end_dt - timedelta(days=days + 15)
    try:
        crawler = Crawler()
        df = crawler.fetch(
            start=start_dt.strftime("%Y-%m-%d"),
            end=end_dt.strftime("%Y-%m-%d"),
            name="IJC",
            columns=["date", "price"],
        )
        if df is None or df.empty:
            return pd.Series(dtype=float)
        df = df.copy()
        df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
        df["price"] = pd.to_numeric(df["price"], errors="coerce")
        df = df.dropna(subset=["date", "price"]).sort_values("date").drop_duplicates("date", keep="last")
        return df.set_index("date")["price"]
    except Exception as exc:
        print(f"[WARN] TEFAS IJC fetch failed: {exc}")
        return pd.Series(dtype=float)


def fetch_yf_close(tickers, start_str: str, end_str: str) -> pd.Series:
    if isinstance(tickers, str):
        tickers = [tickers]
    for t in tickers:
        try:
            df = yf.download(t, start=start_str, end=end_str, progress=False, auto_adjust=True)
            if df is None or df.empty:
                continue
            if isinstance(df.columns, pd.MultiIndex):
                close = df["Close"][t] if t in df["Close"].columns else df["Close"].iloc[:, 0]
            else:
                close = df["Close"]
            s = pd.to_numeric(close.squeeze(), errors="coerce").dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None)
            s = s.sort_index()
            if not s.empty:
                return s
        except Exception as exc:
            print(f"[WARN] yfinance fetch failed for {t}: {exc}")
    return pd.Series(dtype=float)


def fetch_bist_tech_series(start_str: str, end_str: str) -> pd.Series:
    # Once XUTEK.IS dener; veri gelmezse BIST teknoloji hisse sepeti ortalamasina gecer
    direct = fetch_yf_close(["XUTEK.IS"], start_str, end_str)
    if not direct.empty and len(direct) >= 20:
        return direct

    basket = ["ASELS.IS", "LOGO.IS", "ARDYZ.IS", "KFEIN.IS", "MIATK.IS", "DESPC.IS"]
    parts = []
    for sym in basket:
        s = fetch_yf_close([sym], start_str, end_str)
        if not s.empty:
            norm = (s / float(s.iloc[0])) * 100.0
            parts.append(norm)
    if not parts:
        return pd.Series(dtype=float)
    combined = pd.concat(parts, axis=1).ffill().dropna(how="all")
    return combined.mean(axis=1).dropna()


def build_asset_payload(name: str, ticker_label: str, unit: str, series: pd.Series) -> dict:
    s = series.dropna().sort_index()
    if s.empty:
        return {
            "name": name,
            "ticker": ticker_label,
            "unit": unit,
            "latest": None,
            "change_1d_pct": None,
            "returns": {"1M": None, "3M": None, "6M": None, "12M": None},
            "dates": [],
            "prices": [],
            "norm100": [],
        }

    latest = round(float(s.iloc[-1]), 4 if unit == "TRY" else 2)
    change_1d = None
    if len(s) >= 2 and float(s.iloc[-2]) != 0:
        change_1d = round(((float(s.iloc[-1]) / float(s.iloc[-2])) - 1.0) * 100.0, 2)

    return {
        "name": name,
        "ticker": ticker_label,
        "unit": unit,
        "latest": latest,
        "change_1d_pct": change_1d,
        "returns": {
            "1M": calc_period_return(s, 30),
            "3M": calc_period_return(s, 90),
            "6M": calc_period_return(s, 180),
            "12M": calc_period_return(s, 365),
        },
        "dates": [d.strftime("%Y-%m-%d") for d in s.index],
        "prices": [round(float(v), 4 if unit == "TRY" else 2) for v in s.values],
        "norm100": normalize_base100(s),
    }


def build_normalized_overlay(series_map: dict) -> dict:
    valid = {k: v.dropna().sort_index() for k, v in series_map.items() if v is not None and not v.dropna().empty}
    if not valid:
        return {"dates": [], "series": {}}
    df = pd.DataFrame(valid).sort_index().ffill().dropna()
    if df.empty:
        return {"dates": [], "series": {}}

    out_series = {}
    for col in df.columns:
        base = float(df[col].iloc[0])
        if base != 0:
            out_series[col] = [round((float(val) / base) * 100.0, 2) for val in df[col].values]

    return {
        "dates": [d.strftime("%Y-%m-%d") for d in df.index],
        "series": out_series,
    }


def fetch_macro_oil_defense(months: int = 24) -> dict:
    start_date = (datetime.now(timezone.utc) - timedelta(days=months * 32)).strftime("%Y-%m-%d")
    end_date = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%d")

    oil_series = fetch_yf_close(["BZ=F", "CL=F"], start_date, end_date)
    if oil_series.empty:
        return {"labels": [], "oil_norm": [], "defense_norm": [], "oil_raw": [], "defense_raw_bil": []}

    oil_monthly = oil_series.resample("ME").last().dropna()
    oil_monthly.index = oil_monthly.index.strftime("%Y-%m")

    mts_url = (
        "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"
        f"v1/accounting/mts/mts_table_5?filter=record_date:gte:{start_date}&page[size]=1000"
    )
    try:
        resp = requests.get(mts_url, timeout=25)
        resp.raise_for_status()
        records = resp.json().get("data", [])
    except Exception as exc:
        print(f"[WARN] Treasury MTS fetch failed: {exc}")
        return {"labels": [], "oil_norm": [], "defense_norm": [], "oil_raw": [], "defense_raw_bil": []}

    rows = []
    for r in records:
        desc = (r.get("classification_desc") or "").lower()
        if "department of defense" in desc and "military" in desc:
            raw_val = r.get("current_month_net_outly_amt")
            if raw_val in (None, "", "null"):
                raw_val = r.get("current_month_gross_outly_amt")
            if raw_val not in (None, "", "null"):
                try:
                    rows.append({
                        "ym": str(r["record_date"])[:7],
                        "val_mil": float(raw_val),
                    })
                except ValueError:
                    continue

    if not rows:
        return {"labels": [], "oil_norm": [], "defense_norm": [], "oil_raw": [], "defense_raw_bil": []}

    def_df = pd.DataFrame(rows).drop_duplicates(subset=["ym"], keep="last").sort_values("ym")
    def_series = def_df.set_index("ym")["val_mil"]

    common_months = sorted(set(oil_monthly.index).intersection(set(def_series.index)))
    if not common_months:
        return {"labels": [], "oil_norm": [], "defense_norm": [], "oil_raw": [], "defense_raw_bil": []}

    oil_vals = [float(oil_monthly[m]) for m in common_months]
    def_vals = [float(def_series[m]) for m in common_months]

    oil_base = oil_vals[0]
    def_base = def_vals[0]
    if oil_base == 0 or def_base == 0:
        return {"labels": [], "oil_norm": [], "defense_norm": [], "oil_raw": [], "defense_raw_bil": []}

    return {
        "labels": common_months,
        "oil_norm": [round((v / oil_base) * 100.0, 2) for v in oil_vals],
        "defense_norm": [round((v / def_base) * 100.0, 2) for v in def_vals],
        "oil_raw": [round(v, 2) for v in oil_vals],
        "defense_raw_bil": [round(v / 1000.0, 2) for v in def_vals],
    }


def main():
    end_dt = datetime.now(timezone.utc).date()
    start_dt = end_dt - timedelta(days=380)
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")

    ijc = fetch_ijc_series(days=375)
    xsd = fetch_yf_close(["XSD"], start_str, end_str)
    xutek = fetch_bist_tech_series(start_str, end_str)
    usdtry = fetch_yf_close(["TRY=X"], start_str, end_str)

    payload = {
        "updated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "assets": {
            "ijc": build_asset_payload("IJC · Yarı İletken Fonu", "IJC", "TRY", ijc),
            "xsd": build_asset_payload("S&P Semiconductors", "XSD", "USD", xsd),
            "xutek": build_asset_payload("BIST Teknoloji", "XUTEK / Basket", "IDX", xutek),
            "usdtry": build_asset_payload("USD / TRY Kuru", "TRY=X", "TRY", usdtry),
        },
        "overlay_base100": build_normalized_overlay({
            "IJC": ijc,
            "XSD": xsd,
            "XUTEK": xutek,
            "USD/TRY": usdtry,
        }),
        "macro_oil_defense": fetch_macro_oil_defense(months=24),
    }

    os.makedirs("docs", exist_ok=True)
    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    with open("docs/data.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print("Saved data.json successfully.")


if __name__ == "__main__":
    main()
