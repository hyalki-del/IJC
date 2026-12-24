from datetime import datetime, timedelta, timezone
import json
import os
import re
from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests
import yfinance as yf
from tefas import Crawler

ISPORTFOY_IJC_URL = (
    "https://www.isportfoy.com.tr/is-portfoy-yari-iletken-teknolojileri-degisken-fon"
)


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


def load_saved_ijc_series(path: str = "data.json") -> pd.Series:
    for candidate in (path, os.path.join("docs", path)):
        if not os.path.exists(candidate):
            continue
        try:
            with open(candidate, "r", encoding="utf-8") as f:
                saved = json.load(f)
            ijc = (saved.get("assets") or {}).get("ijc") or {}
            dates = ijc.get("dates") or []
            prices = ijc.get("prices") or []
            if dates and prices and len(dates) == len(prices):
                idx = pd.to_datetime(dates).tz_localize(None)
                vals = pd.to_numeric(prices, errors="coerce")
                s = pd.Series(vals, index=idx).dropna().sort_index()
                s = s[~s.index.duplicated(keep="last")]
                if not s.empty:
                    return s
        except Exception as exc:
            print(f"[WARN] Could not load saved IJC from {candidate}: {exc}")
    return pd.Series(dtype=float)


def fetch_ijc_isportfoy_latest() -> pd.Series:
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        resp = requests.get(ISPORTFOY_IJC_URL, headers=headers, timeout=25)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.text, "html.parser")
        text = " ".join(soup.get_text(" ", strip=True).split())

        match = re.search(r"(\d{2}\.\d{2}\.\d{4})\s+(\d+,\d+)", text)
        if not match:
            print("[WARN] İş Portföy IJC price pattern not found.")
            return pd.Series(dtype=float)

        dt = pd.to_datetime(match.group(1), format="%d.%m.%Y").tz_localize(None)
        price = float(match.group(2).replace(",", "."))
        return pd.Series([price], index=pd.DatetimeIndex([dt]), name="price")
    except Exception as exc:
        print(f"[WARN] İş Portföy IJC fetch failed: {exc}")
        return pd.Series(dtype=float)


def fetch_ijc_series(days: int = 365) -> pd.Series:
    end_dt = datetime.now(timezone.utc).date()
    start_dt = end_dt - timedelta(days=days + 15)
    saved = load_saved_ijc_series("data.json")
    tefas_series = pd.Series(dtype=float)

    try:
        crawler = Crawler()
        df = crawler.fetch(
            start=start_dt.strftime("%Y-%m-%d"),
            end=end_dt.strftime("%Y-%m-%d"),
            name="IJC",
            columns=["date", "price"],
        )
        if df is not None and not df.empty:
            df = df.copy()
            df["date"] = pd.to_datetime(df["date"]).dt.tz_localize(None)
            df["price"] = pd.to_numeric(df["price"], errors="coerce")
            df = (
                df.dropna(subset=["date", "price"])
                .sort_values("date")
                .drop_duplicates("date", keep="last")
            )
            tefas_series = df.set_index("date")["price"]
    except Exception as exc:
        print(f"[WARN] TEFAS IJC fetch failed: {exc}")

    merged = saved.copy()
    if not tefas_series.empty:
        merged = pd.concat([merged, tefas_series])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()

    latest_fallback = fetch_ijc_isportfoy_latest()
    if not latest_fallback.empty:
        merged = pd.concat([merged, latest_fallback])
        merged = merged[~merged.index.duplicated(keep="last")].sort_index()

    if merged.empty:
        return pd.Series(dtype=float)

    cutoff = pd.Timestamp(end_dt - timedelta(days=days + 15))
    return merged[merged.index >= cutoff].sort_index()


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
            squeezed = close.squeeze()
            if np.isscalar(squeezed):
                last_idx = pd.to_datetime(df.index[-1]).tz_localize(None)
                s = pd.Series([float(squeezed)], index=[last_idx])
            else:
                s = pd.Series(squeezed, index=df.index)
            s = pd.to_numeric(s, errors="coerce").dropna()
            s.index = pd.to_datetime(s.index).tz_localize(None)
            s = s.sort_index()
            if not s.empty:
                return s
        except Exception as exc:
            print(f"[WARN] yfinance fetch failed for {t}: {exc}")
    return pd.Series(dtype=float)


def fetch_bist_tech_series(start_str: str, end_str: str) -> pd.Series:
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


def _fetch_mts_defense_monthly(start_str: str) -> pd.Series:
    mts_url = (
        "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"
        f"v1/accounting/mts/mts_table_5?filter=record_date:gte:{start_str}"
        "&sort=-record_date&page[size]=1000"
    )
    resp = requests.get(mts_url, timeout=25)
    resp.raise_for_status()
    records = resp.json().get("data", [])

    rows = []
    for r in records:
        desc = (r.get("classification_desc") or "").lower()
        if "department of defense" in desc and ("military" in desc or "dod" in desc):
            for field in (
                "current_month_net_outly_amt",
                "current_month_gross_outly_amt",
                "current_fytd_net_outly_amt",
            ):
                raw_val = r.get(field)
                if raw_val not in (None, "", "null"):
                    try:
                        rows.append({"ym": str(r["record_date"])[:7], "val_mil": float(raw_val)})
                        break
                    except ValueError:
                        continue
    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows).drop_duplicates(subset=["ym"], keep="last").sort_values("ym")
    return df.set_index("ym")["val_mil"]


def _fetch_usaspending_defense_monthly(start_str: str, end_str: str) -> pd.Series:
    url = "https://api.usaspending.gov/api/v2/search/spending_over_time/"
    body = {
        "group": "month",
        "filters": {
            "time_period": [{"start_date": start_str, "end_date": end_str}],
            "agencies": [{"type": "awarding", "tier": "toptier", "name": "Department of Defense"}],
        },
    }
    resp = requests.post(url, json=body, timeout=25)
    resp.raise_for_status()
    results = resp.json().get("results", [])

    rows = []
    for item in results:
        tp = item.get("time_period") or {}
        fy = tp.get("fiscal_year")
        month_num = tp.get("month")
        amt = item.get("aggregated_amount")
        if fy is not None and month_num is not None and amt is not None:
            m_int = int(month_num)
            fy_int = int(fy)
            if 1 <= m_int <= 12:
                cal_year = fy_int - 1 if m_int >= 10 else fy_int
                ym = f"{cal_year:04d}-{m_int:02d}"
                rows.append({"ym": ym, "val_mil": float(amt) / 1e6})

    if not rows:
        return pd.Series(dtype=float)
    df = pd.DataFrame(rows).drop_duplicates(subset=["ym"], keep="last").sort_values("ym")
    return df.set_index("ym")["val_mil"]


def fetch_macro_oil_defense(months: int = 24) -> dict:
    now_utc = datetime.now(timezone.utc)
    start_dt = (now_utc - timedelta(days=months * 32)).date()
    end_dt = now_utc.date()
    start_str = start_dt.strftime("%Y-%m-%d")
    end_str = end_dt.strftime("%Y-%m-%d")
    yf_end_str = (end_dt + timedelta(days=1)).strftime("%Y-%m-%d")

    oil_series = fetch_yf_close(["BZ=F", "CL=F"], start_str, yf_end_str)
    if oil_series.empty:
        print("[WARN] Oil series (BZ=F / CL=F) returned empty.")
        return {"labels": [], "oil_norm": [], "defense_norm": [], "oil_raw": [], "defense_raw_bil": []}

    oil_monthly = oil_series.resample("ME").last().dropna()
    oil_monthly.index = oil_monthly.index.strftime("%Y-%m")

    def_series = pd.Series(dtype=float)
    try:
        def_series = _fetch_mts_defense_monthly(start_str)
    except Exception as exc:
        print(f"[WARN] Treasury MTS fetch failed: {exc}")

    if def_series.empty:
        try:
            def_series = _fetch_usaspending_defense_monthly(start_str, end_str)
        except Exception as exc:
            print(f"[WARN] USAspending DoD fetch failed: {exc}")

    labels = sorted(oil_monthly.index)
    oil_vals = [float(oil_monthly[m]) for m in labels]
    oil_base = oil_vals[0] if oil_vals and oil_vals[0] != 0 else 1.0
    oil_norm = [round((v / oil_base) * 100.0, 2) for v in oil_vals]

    if not def_series.empty:
        common = [m for m in labels if m in def_series.index]
        if common:
            o_sub = [float(oil_monthly[m]) for m in common]
            d_sub = [float(def_series[m]) for m in common]
            o_b = o_sub[0] if o_sub[0] != 0 else 1.0
            d_b = d_sub[0] if d_sub[0] != 0 else 1.0
            return {
                "labels": common,
                "oil_norm": [round((v / o_b) * 100.0, 2) for v in o_sub],
                "defense_norm": [round((v / d_b) * 100.0, 2) for v in d_sub],
                "oil_raw": [round(v, 2) for v in o_sub],
                "defense_raw_bil": [round(v / 1000.0, 2) for v in d_sub],
            }

    return {
        "labels": labels,
        "oil_norm": oil_norm,
        "defense_norm": [],
        "oil_raw": [round(v, 2) for v in oil_vals],
        "defense_raw_bil": [],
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
