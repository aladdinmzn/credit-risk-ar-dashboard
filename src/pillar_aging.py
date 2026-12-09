import pandas as pd
import numpy as np
from typing import Tuple, Dict

AGING_ORDER = [
    "Current (Not Due)",
    "1-30 Days",
    "31-60 Days",
    "61-90 Days",
    "90+ Days",
]

def build_aging_summary(df_invoices: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates open sales receivables across the 5 standard aging buckets.
    """
    open_sales = df_invoices[(~df_invoices["Is_Avoir"]) & (df_invoices["Balance_Due"] > 0)].copy()

    # Ensure all 5 buckets appear even if one currently has 0 DZD
    bucket_df = (
        open_sales.groupby("Aging_Bucket", as_index=False)
        .agg(
            Open_Balance=("Balance_Due", "sum"),
            Invoice_Count=("N° Facture", "count"),
            Client_Count=("Code client", "nunique"),
            Avg_Days_Overdue=("Days_Overdue", "mean"),
        )
    )

    template = pd.DataFrame({"Aging_Bucket": AGING_ORDER})
    aging_summary = template.merge(bucket_df, on="Aging_Bucket", how="left").fillna(
        {"Open_Balance": 0.0, "Invoice_Count": 0, "Client_Count": 0, "Avg_Days_Overdue": 0.0}
    )

    aging_summary["Invoice_Count"] = aging_summary["Invoice_Count"].astype(int)
    aging_summary["Client_Count"] = aging_summary["Client_Count"].astype(int)

    total_open = aging_summary["Open_Balance"].sum()
    aging_summary["Share_Pct"] = np.where(
        total_open > 0,
        (aging_summary["Open_Balance"] / total_open) * 100,
        0.0
    )

    return aging_summary


def build_client_aging_matrix(df_invoices: pd.DataFrame) -> pd.DataFrame:
    """
    Creates a client-by-bucket pivot table showing each debtor's aging distribution.
    """
    open_sales = df_invoices[(~df_invoices["Is_Avoir"]) & (df_invoices["Balance_Due"] > 0)].copy()

    if open_sales.empty:
        return pd.DataFrame(columns=["Code client", "Nom / R.S Client"] + AGING_ORDER + ["Total_Open"])

    pivot = open_sales.pivot_table(
        index=["Code client", "Nom / R.S Client"],
        columns="Aging_Bucket",
        values="Balance_Due",
        aggfunc="sum",
        fill_value=0.0,
    ).reset_index()

    for col in AGING_ORDER:
        if col not in pivot.columns:
            pivot[col] = 0.0

    pivot = pivot[["Code client", "Nom / R.S Client"] + AGING_ORDER]
    pivot["Total_Open"] = pivot[AGING_ORDER].sum(axis=1)
    return pivot.sort_values("Total_Open", ascending=False).reset_index(drop=True)


def compute_cei(
    df_invoices: pd.DataFrame,
    df_unallocated: pd.DataFrame,
    reference_date: str = "2026-12-05",
    lookback_days: int = 90
) -> Dict[str, float]:
    """
    Computes the Collection Effectiveness Index (CEI) over a rolling lookback window.
    """
    ref_dt = pd.to_datetime(reference_date)
    start_dt = ref_dt - pd.Timedelta(days=lookback_days)

    sales = df_invoices[~df_invoices["Is_Avoir"]].copy()
    avoirs = df_invoices[df_invoices["Is_Avoir"]].copy()

    # 1. Beginning Receivables (invoices issued BEFORE start_dt and not yet paid by start_dt)
    prior_sales = sales[sales["Invoice_Date"] < start_dt].copy()
    unpaid_at_start = prior_sales[
        prior_sales["Payment_Date"].isna() | (prior_sales["Payment_Date"] >= start_dt)
    ]
    # Net billed amount on those prior invoices minus any partial payments made before start_dt
    beg_receivables = (
        unpaid_at_start["Montant Vente"] - unpaid_at_start["Remise globale"]
    ).sum()

    # 2. Net Credit Sales added during [start_dt, ref_dt]
    period_sales = sales[
        (sales["Invoice_Date"] >= start_dt) & (sales["Invoice_Date"] <= ref_dt)
    ]
    period_avoirs = avoirs[
        (avoirs["Invoice_Date"] >= start_dt) & (avoirs["Invoice_Date"] <= ref_dt)
    ]
    credit_sales = (
        (period_sales["Montant Vente"] - period_sales["Remise globale"]).sum()
        - period_avoirs["Montant Avoir"].sum()
    )
    credit_sales = max(0.0, credit_sales)

    # 3. Ending Total Receivables & Ending Current (Not Due) Receivables at ref_dt
    open_now = sales[(sales["Invoice_Date"] <= ref_dt) & (sales["Balance_Due"] > 0)]
    end_total_receivables = open_now["Balance_Due"].sum()
    end_current_receivables = open_now[open_now["Days_Overdue"] == 0]["Balance_Due"].sum()

    # 4. CEI Formula
    numerator = beg_receivables + credit_sales - end_total_receivables
    denominator = beg_receivables + credit_sales - end_current_receivables

    cei_pct = (numerator / denominator * 100.0) if denominator > 0 else 100.0
    cei_pct = float(np.clip(cei_pct, 0.0, 100.0))

    return {
        "lookback_days": lookback_days,
        "beginning_receivables": round(beg_receivables, 2),
        "credit_sales": round(credit_sales, 2),
        "ending_total_receivables": round(end_total_receivables, 2),
        "ending_current_receivables": round(end_current_receivables, 2),
        "cei_pct": round(cei_pct, 1),
    }
