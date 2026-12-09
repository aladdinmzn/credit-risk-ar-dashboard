import pandas as pd
import numpy as np
from typing import Tuple, Dict


def _normalize_payment_mode(raw_mode: str, is_unpaid: bool = False) -> str:
    """
    Standardizes raw Djawahir 'Mode de Règlement' labels:
      - Unpaid invoices carry 'Chèque/Virement' (or 'A Terme').
      - Paid invoices resolve to 'Chèque', 'Virement bancaire', 'Espèces', or 'A Terme'.
    """
    s = str(raw_mode).strip().lower()

    # 1. Catch combined unpaid label BEFORE checking 'vir' or 'chq' substrings
    if ("chèque/virement" in s) or ("cheque/virement" in s) or ("chq/vir" in s):
        return "Unpaid (Chèque/Virement)"

    if s in ("", "nan", "none"):
        return "Unpaid / Pending"

    if "terme" in s:
        return "A Terme (Unpaid)" if is_unpaid else "A Terme"

    if "vir" in s:
        return "Virement bancaire"

    if "chq" in s or "chèque" in s or "cheque" in s:
        return "Chèque"

    if "esp" in s:
        return "Espèces"

    return str(raw_mode).strip()


def build_payment_behavior_metrics(
    df_invoices: pd.DataFrame,
) -> Tuple[Dict[str, float], pd.DataFrame, pd.DataFrame]:
    """
    Computes Pillar C metrics:
      1. kpis: Portfolio-wide On-Time Payment Rate, Median/Avg DBT, and Settlement Cycle.
      2. method_friction: Comparison across settled payment methods (Chèque vs Virement vs Espèces vs A Terme).
      3. client_discipline: Client-level payment discipline & preferred settled payment mode.
    """
    sales = df_invoices[~df_invoices["Is_Avoir"]].copy()
    sales["Is_Unpaid_Row"] = sales["Valeur Règlement"] <= 0
    sales["Payment_Method_Clean"] = sales.apply(
        lambda r: _normalize_payment_mode(r["Mode de Règlement"], r["Is_Unpaid_Row"]),
        axis=1,
    )

    # Settled invoices (actual payment recorded)
    settled = sales[
        (sales["Valeur Règlement"] > 0)
        & (~sales["Payment_Method_Clean"].str.startswith("Unpaid"))
    ].copy()
    settled["Settlement_Cycle_Days"] = (
        settled["Payment_Date"] - settled["Invoice_Date"]
    ).dt.days

    # 1. Portfolio-Wide Behavior KPIs
    total_sales_count = len(sales)
    on_time_all_count = int((~sales["Is_Late"]).sum())
    on_time_rate_all = (on_time_all_count / total_sales_count * 100.0) if total_sales_count > 0 else 0.0

    settled_count = len(settled)
    on_time_settled_count = int((settled["Days_Beyond_Terms"] <= 0).sum())
    on_time_rate_settled = (on_time_settled_count / settled_count * 100.0) if settled_count > 0 else 0.0

    median_dbt = float(settled["Days_Beyond_Terms"].median()) if settled_count > 0 else 0.0
    avg_dbt = float(settled["Days_Beyond_Terms"].mean()) if settled_count > 0 else 0.0
    avg_cycle = float(settled["Settlement_Cycle_Days"].mean()) if settled_count > 0 else 0.0

    kpis = {
        "on_time_rate_all": round(on_time_rate_all, 1),
        "on_time_rate_settled": round(on_time_rate_settled, 1),
        "median_dbt": round(median_dbt, 1),
        "avg_dbt": round(avg_dbt, 1),
        "avg_settlement_cycle": round(avg_cycle, 1),
        "settled_count": settled_count,
    }

    # 2. Payment Method Friction Table (Settled: Chèque vs. Virement bancaire vs. Espèces vs. A Terme)
    if settled.empty:
        method_friction = pd.DataFrame(
            columns=[
                "Payment_Method_Clean", "Tx_Count", "Total_Collected",
                "Avg_DBT", "Median_DBT", "On_Time_Rate_Pct", "Bounced_Count"
            ]
        )
    else:
        settled["Is_On_Time"] = settled["Days_Beyond_Terms"] <= 0
        settled["Has_Bounce"] = settled["Mont. Pièce client impayée"] > 0

        method_friction = (
            settled.groupby("Payment_Method_Clean", as_index=False)
            .agg(
                Tx_Count=("N° Facture", "count"),
                Total_Collected=("Valeur Règlement", "sum"),
                Avg_DBT=("Days_Beyond_Terms", "mean"),
                Median_DBT=("Days_Beyond_Terms", "median"),
                On_Time_Rate_Pct=("Is_On_Time", lambda s: s.mean() * 100.0),
                Bounced_Count=("Has_Bounce", "sum"),
            )
            .sort_values("Total_Collected", ascending=False)
            .reset_index(drop=True)
        )

    # 3. Client-Level Payment Discipline Ranking (Preferred mode from settled transactions only)
    sales["Is_On_Time"] = ~sales["Is_Late"]
    client_discipline = (
        sales.groupby(["Code client", "Nom / R.S Client"], as_index=False)
        .agg(
            Total_Invoices=("N° Facture", "count"),
            Settled_Invoices=("Valeur Règlement", lambda s: (s > 0).sum()),
            On_Time_Rate_Pct=("Is_On_Time", lambda s: s.mean() * 100.0),
            Avg_DBT=("Days_Beyond_Terms", "mean"),
            Median_DBT=("Days_Beyond_Terms", "median"),
            Max_DBT=("Days_Beyond_Terms", "max"),
            Primary_Payment_Mode=(
                "Payment_Method_Clean",
                lambda s: s[~s.str.startswith("Unpaid")].mode().iloc[0]
                if not s[~s.str.startswith("Unpaid")].empty
                else "Unpaid (Chèque/Virement)",
            ),
        )
        .sort_values(["On_Time_Rate_Pct", "Avg_DBT"], ascending=[True, False])
        .reset_index(drop=True)
    )

    return kpis, method_friction, client_discipline
