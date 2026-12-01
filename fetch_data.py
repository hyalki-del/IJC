import requests
import pandas as pd
import yfinance as yf
from datetime import datetime, timedelta

def fetch_macro_oil_defense(months=24):
    start_date = (datetime.today() - timedelta(days=months * 32)).strftime("%Y-%m-%d")

    # 1. Global Petrol (Brent: BZ=F, yedek WTI: CL=F) -> Aylik son kapanis
    oil_df = yf.download("BZ=F", start=start_date, progress=False)
    if oil_df.empty:
        oil_df = yf.download("CL=F", start=start_date, progress=False)

    close_col = oil_df["Close"].squeeze()
    oil_monthly = close_col.resample("ME").last().dropna()
    oil_monthly.index = oil_monthly.index.strftime("%Y-%m")

    # 2. ABD Hazine Bakanligi Aylik Savunma Harcamalari (MTS Table 5)
    mts_url = (
        "https://api.fiscaldata.treasury.gov/services/api/fiscal_service/"
        "v1/accounting/mts/mts_table_5"
        f"?filter=record_date:gte:{start_date}"
        "&page[size]=1000"
    )
    resp = requests.get(mts_url, timeout=20)
    resp.raise_for_status()
    records = resp.json().get("data", [])

    defense_rows = []
    for r in records:
        desc = (r.get("classification_desc") or "").lower()
        # "Department of Defense--Military Programs" satirini yakala
        if "department of defense" in desc and "military" in desc:
            val = r.get("current_month_net_outly_amt") or r.get("current_month_gross_outly_amt")
            if val not in (None, "null", ""):
                defense_rows.append({
                    "ym": r["record_date"][:7],
                    "defense_usd_mil": float(val)
                })

    def_df = pd.DataFrame(defense_rows).drop_duplicates(subset=["ym"], keep="last")
    if def_df.empty:
        return {"labels": [], "oil_norm": [], "defense_norm": [], "oil_raw": [], "defense_raw": []}

    def_series = def_df.set_index("ym")["defense_usd_mil"].sort_index()

    # Ortak aylari hizala ve Base = 100 normalize et
    common_ym = sorted(set(oil_monthly.index).intersection(set(def_series.index)))
    if not common_ym:
        return {"labels": [], "oil_norm": [], "defense_norm": [], "oil_raw": [], "defense_raw": []}

    oil_aligned = [float(oil_monthly[m]) for m in common_ym]
    def_aligned = [float(def_series[m]) for m in common_ym]

    oil_base = oil_aligned[0]
    def_base = def_aligned[0]

    return {
        "labels": common_ym,
        "oil_norm": [round((v / oil_base) * 100, 2) for v in oil_aligned],
        "defense_norm": [round((v / def_base) * 100, 2) for v in def_aligned],
        "oil_raw": [round(v, 2) for v in oil_aligned],
        "defense_raw_bil": [round(v / 1000.0, 2) for v in def_aligned]  # Milyar USD
    }
