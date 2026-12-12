import pandas as pd
import numpy as np
from typing import Tuple, Dict, Any
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import roc_auc_score, accuracy_score, mean_absolute_error

def run_rfm_kmeans_segmentation(
    df_invoices: pd.DataFrame,
    reference_date: str = "2026-12-12",
    n_clusters: int = 3,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Segments B2B clients using RFM + Payment Discipline features and K-Means clustering.
    Returns:
        client_clusters: Client-level RFM features + assigned cluster persona.
        cluster_summary: Aggregated profile of each behavioral segment.
    """
    ref_dt = pd.to_datetime(reference_date)
    sales = df_invoices[~df_invoices["Is_Avoir"]].copy()

    if sales.empty:
        return pd.DataFrame(), pd.DataFrame()

    rfm = (
        sales.groupby(["Code client", "Nom / R.S Client"], as_index=False)
        .agg(
            Last_Invoice_Date=("Invoice_Date", "max"),
            Frequency=("N° Facture", "count"),
            Monetary=("Montant Vente", "sum"),
            Avg_DBT=("Days_Beyond_Terms", "mean"),
            Late_Rate_Pct=("Is_Late", lambda s: s.mean() * 100.0),
            Open_Exposure=("Balance_Due", "sum"),
        )
    )
    rfm["Recency_Days"] = np.maximum(0, (ref_dt - rfm["Last_Invoice_Date"]).dt.days)

    feature_cols = ["Recency_Days", "Frequency", "Monetary", "Avg_DBT", "Late_Rate_Pct"]
    X = rfm[feature_cols].fillna(0.0).copy()
    # Log-transform skewed Monetary & Frequency before scaling
    X["Monetary"] = np.log1p(np.maximum(0.0, X["Monetary"]))
    X["Frequency"] = np.log1p(np.maximum(0.0, X["Frequency"]))

    k = min(n_clusters, len(rfm))
    if k < 2:
        rfm["Cluster_ID"] = 0
        rfm["Persona"] = "Single Segment"
        return rfm, rfm.groupby("Persona", as_index=False)[feature_cols].mean()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    rfm["Cluster_ID"] = kmeans.fit_predict(X_scaled)

    # Dynamically assign human-readable business personas based on cluster centroids
    centroids = (
        rfm.groupby("Cluster_ID", as_index=False)
        .agg(
            Avg_Monetary=("Monetary", "mean"),
            Avg_DBT=("Avg_DBT", "mean"),
            Avg_Late_Rate=("Late_Rate_Pct", "mean"),
            Client_Count=("Code client", "count"),
        )
    )

    med_monetary = centroids["Avg_Monetary"].median()

    def label_persona(row):
        is_high_value = row["Avg_Monetary"] >= med_monetary
        is_slow_or_risky = (row["Avg_DBT"] > 15) or (row["Avg_Late_Rate"] > 50)
        if is_high_value and not is_slow_or_risky:
            return "🌟 Reliable High-Value VIPs"
        elif is_high_value and is_slow_or_risky:
            return "🐘 Slow-Paying Giants"
        elif not is_high_value and is_slow_or_risky:
            return "⚠️ High-Risk Chronic Delayers"
        else:
            return "🔹 Standard / Low-Exposure Accounts"

    centroids["Persona"] = centroids.apply(label_persona, axis=1)
    # Disambiguate if two clusters land on identical label
    seen = {}
    unique_personas = []
    for p in centroids["Persona"]:
        seen[p] = seen.get(p, 0) + 1
        unique_personas.append(p if seen[p] == 1 else f"{p} (#{seen[p]})")
    centroids["Persona"] = unique_personas

    persona_map = dict(zip(centroids["Cluster_ID"], centroids["Persona"]))
    rfm["Persona"] = rfm["Cluster_ID"].map(persona_map)

    cluster_summary = (
        rfm.groupby("Persona", as_index=False)
        .agg(
            Clients=("Code client", "count"),
            Avg_Recency_Days=("Recency_Days", "mean"),
            Avg_Invoices=("Frequency", "mean"),
            Avg_Total_Billed=("Monetary", "mean"),
            Avg_DBT=("Avg_DBT", "mean"),
            Avg_Late_Rate_Pct=("Late_Rate_Pct", "mean"),
            Total_Open_Exposure=("Open_Exposure", "sum"),
        )
        .sort_values("Avg_Total_Billed", ascending=False)
        .reset_index(drop=True)
    )

    return rfm.sort_values("Monetary", ascending=False).reset_index(drop=True), cluster_summary

def train_late_payment_models(df_invoices: pd.DataFrame) -> Dict[str, Any]:
    """
    Engineers leak-free historical expanding features per client and trains:
      1. Supervised Classifier: Predicts probability that a new invoice will be paid late (DBT > 0).
      2. Supervised Regressor: Predicts expected Days Beyond Terms (DBT).
    Uses chronological 80/20 split (train on older invoices, test on newest 20%).
    """
    sales = df_invoices[~df_invoices["Is_Avoir"]].dropna(subset=["Invoice_Date"]).copy()
    sales = sales.sort_values(["Invoice_Date", "N° Facture"]).reset_index(drop=True)

    if len(sales) < 25:
        return {"status": "insufficient_data", "message": "Need at least 25 invoices to train ML models."}

    # 1. Leak-Free Expanding Historical Features (strictly prior invoices per client)
    sales["Net_Billed"] = np.maximum(0.0, sales["Montant Vente"] - sales["Remise globale"])
    sales["Log_Net_Billed"] = np.log1p(sales["Net_Billed"])
    sales["Has_PO"] = sales["PO_Number"].notna().astype(int)
    sales["Is_A_Terme"] = sales["Mode de Règlement"].astype(str).str.lower().str.contains("terme").astype(int)
    sales["Invoice_Month"] = sales["Invoice_Date"].dt.month
    sales["Has_Bounce"] = (sales["Mont. Pièce client impayée"] > 0).astype(int)

    # Shift(1) ensures current invoice outcome is NEVER leaked into its own features
    grouped = sales.groupby("Code client", group_keys=False)
    sales["Prior_Invoice_Count"] = grouped.cumcount()
    sales["Prior_Late_Rate"] = (
        grouped["Is_Late"]
        .apply(lambda s: s.shift(1).expanding().mean())
        .fillna(0.5)
    )
    sales["Prior_Avg_DBT"] = (
        grouped["Days_Beyond_Terms"]
        .apply(lambda s: s.shift(1).expanding().mean())
        .fillna(0.0)
    )
    sales["Prior_Bounce_Count"] = (
        grouped["Has_Bounce"]
        .apply(lambda s: s.shift(1).expanding().sum())
        .fillna(0.0)
    )
    sales["Prior_Avg_Amount"] = (
        grouped["Net_Billed"]
        .apply(lambda s: s.shift(1).expanding().mean())
        .fillna(sales["Net_Billed"].median())
    )
    sales["Amount_vs_Client_Avg"] = np.where(
        sales["Prior_Avg_Amount"] > 0,
        sales["Net_Billed"] / sales["Prior_Avg_Amount"],
        1.0,
    )

    feature_cols = [
        "Log_Net_Billed",
        "Payment_Terms_Days",
        "Has_PO",
        "Is_A_Terme",
        "Invoice_Month",
        "Prior_Invoice_Count",
        "Prior_Late_Rate",
        "Prior_Avg_DBT",
        "Prior_Bounce_Count",
        "Amount_vs_Client_Avg",
    ]

    X = sales[feature_cols].fillna(0.0)
    y_cls = sales["Is_Late"].astype(int)
    y_reg = sales["Days_Beyond_Terms"].clip(lower=-30, upper=365)

    # 2. Chronological Train / Test Split (80% Past -> 20% Most Recent)
    split_idx = int(len(sales) * 0.80)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_cls_train, y_cls_test = y_cls.iloc[:split_idx], y_cls.iloc[split_idx:]
    y_reg_train, y_reg_test = y_reg.iloc[:split_idx], y_reg.iloc[split_idx:]

    # 3. Fit Classifier & Regressor
    clf = GradientBoostingClassifier(
        n_estimators=120, learning_rate=0.05, max_depth=3, random_state=42
    )
    reg = GradientBoostingRegressor(
        n_estimators=120, learning_rate=0.05, max_depth=3, random_state=42
    )

    # Guard against single-class target in small datasets
    if y_cls_train.nunique() < 2:
        return {
            "status": "single_class",
            "message": "Training split contains only one outcome class (all late or all on-time).",
        }

    clf.fit(X_train, y_cls_train)
    reg.fit(X_train, y_reg_train)

    y_prob = clf.predict_proba(X_test)[:, 1]
    y_pred = clf.predict(X_test)
    y_reg_pred = reg.predict(X_test)

    auc = roc_auc_score(y_cls_test, y_prob) if y_cls_test.nunique() > 1 else np.nan
    acc = accuracy_score(y_cls_test, y_pred)
    mae = mean_absolute_error(y_reg_test, y_reg_pred)

    # Feature importance ranking
    fi_df = (
        pd.DataFrame({
            "Feature": feature_cols,
            "Importance_Pct": clf.feature_importances_ * 100.0,
        })
        .sort_values("Importance_Pct", ascending=False)
        .reset_index(drop=True)
    )

    # Latest client state snapshot for the Interactive Proforma Simulator
    latest_client_state = (
        sales.groupby(["Code client", "Nom / R.S Client"], as_index=False)
        .agg(
            Prior_Invoice_Count=("N° Facture", "count"),
            Prior_Late_Rate=("Is_Late", "mean"),
            Prior_Avg_DBT=("Days_Beyond_Terms", "mean"),
            Prior_Bounce_Count=("Has_Bounce", "sum"),
            Prior_Avg_Amount=("Net_Billed", "mean"),
            Default_Terms=("Payment_Terms_Days", "max"),
        )
    )

    return {
        "status": "ok",
        "train_size": len(X_train),
        "test_size": len(X_test),
        "roc_auc": round(float(auc), 3) if pd.notna(auc) else None,
        "accuracy_pct": round(float(acc) * 100.0, 1),
        "mae_days": round(float(mae), 1),
        "feature_importance": fi_df,
        "classifier": clf,
        "regressor": reg,
        "feature_cols": feature_cols,
        "client_profiles": latest_client_state,
    }
