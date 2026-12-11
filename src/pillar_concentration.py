import pandas as pd
import numpy as np
from typing import Tuple, Dict


def build_pareto_debtors(
    gatekeeper_df: pd.DataFrame, top_n: int = 10
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Computes Top N Debtors Pareto ranking and portfolio concentration KPIs
    using Net_Unpaid_Exposure from Pillar A.
    """
    empty_df = pd.DataFrame(
        columns=[
            "Rank",
            "Code client",
            "Nom / R.S Client",
            "Gatekeeper_Status",
            "Net_Unpaid_Exposure",
            "Share_Pct",
            "Cumulative_Pct",
        ]
    )
    empty_kpis = {
        "total_exposure": 0.0,
        "top5_share_pct": 0.0,
        "top10_share_pct": 0.0,
        "clients_for_80pct": 0,
    }

    debtors = gatekeeper_df[gatekeeper_df["Net_Unpaid_Exposure"] > 0].copy()
    if debtors.empty:
        return empty_df, empty_kpis

    debtors = debtors.sort_values(
        "Net_Unpaid_Exposure", ascending=False
    ).reset_index(drop=True)

    total_exposure = float(debtors["Net_Unpaid_Exposure"].sum())
    if total_exposure <= 0:
        return empty_df, empty_kpis

    debtors["Rank"] = np.arange(1, len(debtors) + 1)
    debtors["Share_Pct"] = (debtors["Net_Unpaid_Exposure"] / total_exposure) * 100.0
    debtors["Cumulative_Pct"] = debtors["Share_Pct"].cumsum()

    top5_share = float(debtors.head(5)["Share_Pct"].sum())
    top10_share = float(debtors.head(10)["Share_Pct"].sum())
    clients_80 = int((debtors["Cumulative_Pct"] <= 80.0).sum()) + 1
    clients_80 = min(clients_80, len(debtors))

    kpis = {
        "total_exposure": round(total_exposure, 2),
        "top5_share_pct": round(top5_share, 1),
        "top10_share_pct": round(top10_share, 1),
        "clients_for_80pct": clients_80,
    }

    top_df = debtors[
        [
            "Rank",
            "Code client",
            "Nom / R.S Client",
            "Gatekeeper_Status",
            "Net_Unpaid_Exposure",
            "Share_Pct",
            "Cumulative_Pct",
        ]
    ].head(top_n).copy()

    return top_df, kpis


def build_monthly_dso_trend(
    df_invoices: pd.DataFrame,
    reference_date: str = "2026-12-11",
) -> pd.DataFrame:
    """
    Reconstructs month-end Accounts Receivable balances and computes
    Monthly DSO = (Month-End Receivables / Monthly Net Credit Sales) * Days in Month.
    """
    ref_dt = pd.to_datetime(reference_date)

    required_cols = [
        "Invoice_Date",
        "Payment_Date",
        "Montant Vente",
        "Remise globale",
        "Montant Avoir",
        "Is_Avoir",
    ]
    missing = [c for c in required_cols if c not in df_invoices.columns]
    if missing:
        raise KeyError(
            f"build_monthly_dso_trend: missing expected columns in df_invoices: {missing}"
        )

    valid_inv = df_invoices.dropna(subset=["Invoice_Date"]).copy()

    if valid_inv.empty:
        return pd.DataFrame(
            columns=["Month_Date", "Month", "Net_Credit_Sales", "Ending_AR", "DSO_Days", "Rolling_3M_DSO"]
        )

    min_date = valid_inv["Invoice_Date"].min().to_period("M").to_timestamp()
    max_date = ref_dt.to_period("M").to_timestamp()
    months = pd.date_range(start=min_date, end=max_date, freq="MS")

    sales = valid_inv[~valid_inv["Is_Avoir"]].copy()
    avoirs = valid_inv[valid_inv["Is_Avoir"]].copy()

    sales["Net_Billed"] = np.maximum(
        0.0, sales["Montant Vente"] - sales["Remise globale"]
    )

    records = []
    for m_start in months:
        month_end_full = m_start + pd.offsets.MonthEnd(0)
        m_end = min(month_end_full, ref_dt)
        days_in_month = month_end_full.day

        is_partial = m_end < month_end_full
        elapsed_days = (m_end - m_start).days + 1

        # 1. Net credit sales billed within [m_start, m_end]
        m_sales = sales[(sales["Invoice_Date"] >= m_start) & (sales["Invoice_Date"] <= m_end)][
            "Net_Billed"
        ].sum()
        m_avoirs = avoirs[(avoirs["Invoice_Date"] >= m_start) & (avoirs["Invoice_Date"] <= m_end)][
            "Montant Avoir"
        ].sum()
        net_credit_sales = max(0.0, float(m_sales - m_avoirs))

        # 2. Reconstruct historical Ending AR at m_end
        issued_by_end = sales[sales["Invoice_Date"] <= m_end]
        open_at_end = issued_by_end[
            issued_by_end["Payment_Date"].isna()
            | (issued_by_end["Payment_Date"] > m_end)
        ]
        ending_ar_gross = float(open_at_end["Net_Billed"].sum())

        avoirs_by_end = avoirs[avoirs["Invoice_Date"] <= m_end]["Montant Avoir"].sum()
        ending_ar = max(0.0, ending_ar_gross - float(avoirs_by_end))

        # 3. Monthly DSO
        dso_days_basis = elapsed_days if is_partial else days_in_month
        dso = (
            (ending_ar / net_credit_sales) * dso_days_basis
            if net_credit_sales > 0
            else np.nan
        )

        records.append(
            {
                "Month_Date": m_start,
                "Month": m_start.strftime("%Y-%m"),
                "Net_Credit_Sales": round(net_credit_sales, 2),
                "Ending_AR": round(ending_ar, 2),
                "DSO_Days": round(float(dso), 1) if pd.notna(dso) else np.nan,
            }
        )

    dso_df = pd.DataFrame(records)
    if dso_df.empty:
        return dso_df

    dso_df["Rolling_3M_DSO"] = (
        dso_df["DSO_Days"].rolling(window=3, min_periods=1).mean().round(1)
    )
    return dso_df


def build_sales_rep_exposure(df_invoices: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates billed revenue, open balance, and late payment rate by salesperson ('Créé par').
    """
    required_cols = [
        "Créé par",
        "N° Facture",
        "Montant Vente",
        "Balance_Due",
        "Days_Overdue",
        "Days_Beyond_Terms",
        "Is_Avoir",
        "Is_Late",
    ]
    missing = [c for c in required_cols if c not in df_invoices.columns]
    if missing:
        raise KeyError(
            f"build_sales_rep_exposure: missing expected columns in df_invoices: {missing}"
        )

    sales = df_invoices[~df_invoices["Is_Avoir"]].copy()
    sales["Créé par"] = (
        sales["Créé par"].fillna("Unknown").astype(str).str.strip()
    )
    sales["Overdue_Amount"] = np.where(
        sales["Days_Overdue"] > 0, sales["Balance_Due"], 0.0
    )

    rep_df = (
        sales.groupby("Créé par", as_index=False)
        .agg(
            Invoice_Count=("N° Facture", "count"),
            Total_Billed=("Montant Vente", "sum"),
            Open_Balance=("Balance_Due", "sum"),
            Overdue_Balance=("Overdue_Amount", "sum"),
            Late_Rate_Pct=("Is_Late", lambda s: s.mean() * 100.0),
            Avg_DBT=("Days_Beyond_Terms", "mean"),
        )
        .sort_values("Open_Balance", ascending=False)
        .reset_index(drop=True)
    )

    rep_df["Avg_DBT"] = rep_df["Avg_DBT"].fillna(0.0)
    rep_df["Late_Rate_Pct"] = rep_df["Late_Rate_Pct"].fillna(0.0)
    return rep_df
