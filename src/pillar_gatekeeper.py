import pandas as pd
import numpy as np


def build_gatekeeper_table(
    df_invoices: pd.DataFrame,
    df_unallocated: pd.DataFrame
) -> pd.DataFrame:
    """
    Aggregates client exposure and computes Pillar A 'Go / No-Go' Traffic-Light status.
    """
    # Filter sales invoices vs. credit notes
    sales = df_invoices[~df_invoices["Is_Avoir"]].copy()
    avoirs = df_invoices[df_invoices["Is_Avoir"]].copy()

    # 1. Invoice-level client aggregation
    client_summary = sales.groupby(["Code client", "Nom / R.S Client"], as_index=False).agg(
        Total_Invoiced=("Montant Vente", "sum"),
        Gross_Unpaid_Invoices=("Balance_Due", "sum"),
        Overdue_Balance=("Balance_Due", lambda s: s[sales.loc[s.index, "Days_Overdue"] > 0].sum()),
        Overdue_60Plus_Balance=("Balance_Due", lambda s: s[sales.loc[s.index, "Days_Overdue"] > 60].sum()),
        Max_Days_Overdue=("Days_Overdue", "max"),
        Bounced_Check_Amount=("Mont. Pièce client impayée", "sum"),
        Bounced_Check_Count=("Mont. Pièce client impayée", lambda s: (s > 0).sum()),
        Avg_DBT=("Days_Beyond_Terms", "mean"),
        Late_Payment_Rate=("Is_Late", "mean"),
        Invoice_Count=("N° Facture", "count"),
        Missing_Date_Logs=("Missing_Payment_Date_Flag", "sum"),
    )

    # 2. Deduct Credit Notes (Avoirs) & Unallocated Lump-Sum Payments
    avoir_agg = avoirs.groupby("Code client", as_index=False)["Montant Avoir"].sum().rename(
        columns={"Montant Avoir": "Total_Avoirs"}
    )
    unalloc_agg = df_unallocated.groupby("Code client", as_index=False)["Valeur Règlement"].sum().rename(
        columns={"Valeur Règlement": "Unallocated_Payments"}
    )

    gatekeeper = (
        client_summary
        .merge(avoir_agg, on="Code client", how="left")
        .merge(unalloc_agg, on="Code client", how="left")
    )
    gatekeeper["Total_Avoirs"] = gatekeeper["Total_Avoirs"].fillna(0.0)
    gatekeeper["Unallocated_Payments"] = gatekeeper["Unallocated_Payments"].fillna(0.0)

    # Net Exposure = Gross Unpaid Invoices - Credit Notes - Unallocated Advances (floored at 0)
    gatekeeper["Net_Unpaid_Exposure"] = np.maximum(
        0.0,
        gatekeeper["Gross_Unpaid_Invoices"]
        - gatekeeper["Total_Avoirs"]
        - gatekeeper["Unallocated_Payments"]
    ).round(2)

    # 3. Evaluate Traffic-Light Status & Actionable Reason
    def evaluate_client(row):
        reasons = []

        # Check RED triggers
        if row["Overdue_60Plus_Balance"] > 0:
            reasons.append(f"Overdue >60d ({row['Overdue_60Plus_Balance']:,.0f} DZD)")
        if row["Bounced_Check_Amount"] > 0:
            reasons.append(f"Bounced check ({row['Bounced_Check_Amount']:,.0f} DZD)")

        if reasons:
            return pd.Series(["RED", "Credit Hold — Settle overdue/blockers first", " | ".join(reasons)])

        # Check AMBER triggers
        if row["Overdue_Balance"] > 0:
            reasons.append(f"Overdue 1-60d ({row['Overdue_Balance']:,.0f} DZD)")
        if row["Late_Payment_Rate"] > 0.40:
            reasons.append(f"High late rate ({row['Late_Payment_Rate']:.0%})")
        if row["Avg_DBT"] > 15:
            reasons.append(f"Slow payer (Avg DBT: {row['Avg_DBT']:.0f}d)")

        if reasons:
            return pd.Series(["AMBER", "Require 50%-100% Advance Deposit", " | ".join(reasons)])

        return pd.Series(["GREEN", "Auto-Approve Proforma & Dispatch", "Clean payment record"])

    gatekeeper[["Gatekeeper_Status", "Sales_Action", "Trigger_Reasons"]] = gatekeeper.apply(
        evaluate_client, axis=1
    )

    # Sort by risk severity (RED -> AMBER -> GREEN) then Net Exposure
    severity_order = {"RED": 0, "AMBER": 1, "GREEN": 2}
    gatekeeper["_severity"] = gatekeeper["Gatekeeper_Status"].map(severity_order)
    gatekeeper = gatekeeper.sort_values(["_severity", "Net_Unpaid_Exposure"], ascending=[True, False]).drop(columns="_severity")

    return gatekeeper.reset_index(drop=True)
