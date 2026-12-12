import pandas as pd
import numpy as np
import re
from typing import Tuple

DEFAULT_PAYMENT_TERMS = 30  # Standard Net-30 B2B terms

# Custom contractual payment terms (by Code client or exact Nom / R.S Client)
CLIENT_CUSTOM_TERMS = {
    "CLD0002": 120,  # GE VERNOVA GLOBAL SERVICES GMBH
}

def _read_djawahir_csv(source) -> pd.DataFrame:
    """
    Reads a Djawahir CSV export from a file path or Streamlit UploadedFile
    across UTF-8 and Windows ANSI (CP1252/Latin-1), auto-detecting ';' vs ','.
    """
    for enc in ["utf-8-sig", "cp1252", "latin1"]:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
                first_line = source.readline().decode(enc)
                source.seek(0)
            else:
                with open(source, "r", encoding=enc) as f:
                    first_line = f.readline()

            sep = ";" if first_line.count(";") >= first_line.count(",") else ","
            df = pd.read_csv(source, sep=sep, encoding=enc)

            clean_cols = []
            for col in df.columns:
                c = str(col).replace("\n", " ").replace("\ufffd", "°").strip()
                c = re.sub(r"\s+", " ", c)
                clean_cols.append(c)
            df.columns = clean_cols
            return df
        except UnicodeDecodeError:
            continue
    raise ValueError("Could not decode the uploaded CSV file.")


def _parse_djawahir_number(series: pd.Series) -> pd.Series:
    """
    Handles both '142,800.00' (comma thousands, dot decimal) and '142 800,00' (French format).
    """
    def clean_val(val):
        if pd.isna(val):
            return 0.0
        s = str(val).replace("\xa0", "").replace(" ", "").strip()
        if s in ("", "nan", "None", "-"):
            return 0.0
        # Case 1: '142,800.00' -> remove comma thousands separator
        if "," in s and "." in s:
            if s.rfind(",") < s.rfind("."):
                s = s.replace(",", "")
            else:
                s = s.replace(".", "").replace(",", ".")
        # Case 2: Only comma present (e.g., '142800,00' vs '142,800')
        elif "," in s:
            parts = s.split(",")
            if len(parts[-1]) == 2:  # Decimal comma
                s = s.replace(",", ".")
            else:  # Thousands comma
                s = s.replace(",", "")
        try:
            return float(s)
        except ValueError:
            return 0.0

    return series.apply(clean_val)

def load_and_clean_djawahir(
    t1_path: str, t2_path: str, reference_date: str = "2026-12-05"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cleans raw Djawahir Table 1 (Ledger) & Table 2 (Invoice Headers).
    """
    ref_dt = pd.to_datetime(reference_date)

    # 1. Load CSVs & normalize headers
    df1 = _read_djawahir_csv(t1_path)
    df2 = _read_djawahir_csv(t2_path)

    # Drop bottom 'Total' summary rows and empty trailing rows
    df1 = df1[df1["N° Facture"].astype(str).str.strip().str.lower() != "total"].copy()
    df2 = df2[df2["N° Facture"].astype(str).str.strip().str.lower() != "total"].copy()
    df1 = df1.dropna(subset=["Code client"]).copy()

    # Standardize key columns
    df1["Code client"] = df1["Code client"].astype(str).str.strip()
    df1["N° Facture"] = df1["N° Facture"].fillna("").astype(str).str.strip()
    df2["N° Facture"] = df2["N° Facture"].fillna("").astype(str).str.strip()

    # Parse dates flexibly (handles '5/1/2025' and '05/01/2025')
    df1["Invoice_Date"] = pd.to_datetime(df1["Date"], dayfirst=True, errors="coerce")

    # Point-in-Time Filter: Exclude any ledger rows recorded AFTER reference_date
    df1 = df1[df1["Invoice_Date"].isna() | (df1["Invoice_Date"] <= ref_dt)].copy()

    # Parse all numeric columns safely
    num_cols = [
        "Montant Vente", "Montant Avoir", "Valeur Règlement",
        "Mont. Pièce client impayée", "Remise globale",
        "Frais Pièce (sur client)", "Solde Mouvement", "Solde Facture"
    ]
    for col in num_cols:
        if col in df1.columns:
            df1[col] = _parse_djawahir_number(df1[col])
        else:
            df1[col] = 0.0

    # 2. Separate Unallocated Lump-Sum Payments (blank N° Facture)
    unallocated_mask = (df1["N° Facture"] == "") | (df1["N° Facture"].str.lower() == "nan")
    df_unallocated = df1[unallocated_mask].copy()
    df_tx = df1[~unallocated_mask].copy()

    # 3. Identify Credit Notes (Avoirs: N° Facture starts with '4')
    df_tx["Is_Avoir"] = df_tx["N° Facture"].str.startswith("4")

    # 4. Extract Payment_Date from 'N° Pièce' via Regex (\d{1,2}/\d{1,2}/\d{4})
    extracted_dates = df_tx["N° Pièce"].fillna("").astype(str).str.extract(r"(\d{1,2}/\d{1,2}/\d{4})")[0]
    df_tx["Payment_Date"] = pd.to_datetime(extracted_dates, dayfirst=True, errors="coerce")
        # Point-in-Time Payment Check: If paid AFTER reference_date, treat as still unpaid on reference_date
    paid_after_ref = df_tx["Payment_Date"].notna() & (df_tx["Payment_Date"] > ref_dt)
    df_tx.loc[paid_after_ref, "Payment_Date"] = pd.NaT
    df_tx.loc[paid_after_ref, "Valeur Règlement"] = 0.0
    df_tx.loc[paid_after_ref, "Solde Facture"] = np.maximum(
        0.0,
        df_tx.loc[paid_after_ref, "Montant Vente"] - df_tx.loc[paid_after_ref, "Remise globale"],
    )


    # Flag settled/partially paid rows where Payment_Date failed regex parsing
    has_payment = df_tx["Valeur Règlement"] > 0
    df_tx["Missing_Payment_Date_Flag"] = has_payment & df_tx["Payment_Date"].isna()

    # 5. Coalesce PO columns in Table 2 & Left Join onto Table 1
    po_col1 = df2["N° Commande Client"].replace(["", "nan", "None"], np.nan)
    po_col2 = df2["Commande n° :"].replace(["", "nan", "None"], np.nan)
    df2["PO_Number"] = po_col1.combine_first(po_col2)
    df2["PO_Date"] = pd.to_datetime(df2["Date commande :"], dayfirst=True, errors="coerce")

    t2_clean = df2[["N° Facture", "Dépôt", "PO_Number", "PO_Date", "Drapeau", "Créé par"]].drop_duplicates("N° Facture")
    df_invoices = df_tx.merge(t2_clean, on="N° Facture", how="left")

    # 6. Engineer Client-Specific Payment Terms & Due_Date
    df_invoices["Payment_Terms_Days"] = (
        df_invoices["Code client"]
        .map(CLIENT_CUSTOM_TERMS)
        .fillna(DEFAULT_PAYMENT_TERMS)
        .astype(int)
    )
    df_invoices["Due_Date"] = df_invoices["Invoice_Date"] + pd.to_timedelta(
        df_invoices["Payment_Terms_Days"], unit="D"
    )

    # Calculate true open balance: use Solde Facture if populated, else fallback to net unpaid math
    computed_unpaid = np.maximum(
        0.0,
        df_invoices["Montant Vente"] - df_invoices["Remise globale"] - df_invoices["Valeur Règlement"]
    )
    raw_open = np.where(df_invoices["Solde Facture"] > 0, df_invoices["Solde Facture"], computed_unpaid)

    df_invoices["Balance_Due"] = np.where(
        df_invoices["Is_Avoir"],
        -df_invoices["Montant Avoir"],
        raw_open
    )

    # Effective settlement/evaluation date: Payment_Date if paid, else ref_dt if unpaid
    effective_date = df_invoices["Payment_Date"].fillna(ref_dt)
    df_invoices["Days_Beyond_Terms"] = (effective_date - df_invoices["Due_Date"]).dt.days

    # Only standard sales invoices (not Avoirs) can be overdue
    df_invoices["Days_Overdue"] = np.where(
        (~df_invoices["Is_Avoir"]) & (df_invoices["Balance_Due"] > 0),
        np.maximum(0, (ref_dt - df_invoices["Due_Date"]).dt.days),
        0
    )

    df_invoices["Is_Late"] = (~df_invoices["Is_Avoir"]) & (df_invoices["Days_Beyond_Terms"] > 0)

    def assign_aging_bucket(row):
        if row["Is_Avoir"] or row["Balance_Due"] <= 0:
            return "Settled / Credit"
        d = row["Days_Overdue"]
        if d == 0:
            return "Current (Not Due)"
        elif d <= 30:
            return "1-30 Days"
        elif d <= 60:
            return "31-60 Days"
        elif d <= 90:
            return "61-90 Days"
        else:
            return "90+ Days"

    df_invoices["Aging_Bucket"] = df_invoices.apply(assign_aging_bucket, axis=1)

    return df_invoices, df_unallocated

