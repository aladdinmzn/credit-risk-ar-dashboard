import io
from datetime import date

import numpy as np
import streamlit as st
import pandas as pd
import plotly.express as px
from plotly.subplots import make_subplots
import plotly.graph_objects as go

from src.preprocessing import load_and_clean_djawahir
from src.pillar_gatekeeper import build_gatekeeper_table
from src.pillar_aging import build_aging_summary, build_client_aging_matrix, compute_cei
from src.pillar_behavior import build_payment_behavior_metrics
from src.pillar_concentration import (
    build_pareto_debtors,
    build_monthly_dso_trend,
    build_sales_rep_exposure,
)
from src.ml_engine import run_rfm_kmeans_segmentation, train_late_payment_models

st.set_page_config(page_title="AR & Credit Risk Intelligence", layout="wide")

PRIMARY_COLOR = "#11254e"    # Deep Industrial Navy
SECONDARY_COLOR = "#8ad6fb"  # Electric Sky Cyan
CANVAS_BG = "#a5d9f5"        # Soft Low-Glare Industrial Slate-Ice
CARD_BG = "#fdfbfb"          # Muted Off-White Card Surface
TEXT_BLACK = "#000000"

def apply_navy_theme(fig):
    """Forces all text, axes, ticks, legends, and data labels inside a Plotly chart to #11254e."""
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=PRIMARY_COLOR, family="Space Grotesk, sans-serif", size=13),
        title_font=dict(color=PRIMARY_COLOR, size=16),
        legend=dict(font=dict(color=PRIMARY_COLOR, size=12)),
    )
    fig.update_xaxes(
        tickfont=dict(color=PRIMARY_COLOR),
        title_font=dict(color=PRIMARY_COLOR),
        linecolor=PRIMARY_COLOR,
    )
    fig.update_yaxes(
        tickfont=dict(color=PRIMARY_COLOR),
        title_font=dict(color=PRIMARY_COLOR),
        linecolor=PRIMARY_COLOR,
        gridcolor="rgba(17, 37, 78, 0.12)",
    )
    # Forces text labels above/inside bars to #11254e
    fig.update_traces(textfont_color=PRIMARY_COLOR, selector=dict(type="bar"))
    # Forces any reference line annotations (like 'Due Date (0d)' or 'Target Net-30') to #11254e
    fig.update_annotations(font=dict(color=PRIMARY_COLOR, size=12))
    return fig


st.markdown(
    f"""
    <style>
        /* Import Industrial & Technical Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;700&family=JetBrains+Mono:wght@400;700&display=swap');

        /* Low-Glare Industrial Canvas & Font */
        html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {{
            background-color: {CANVAS_BG} !important;
            color: {TEXT_BLACK} !important;
            font-family: 'Space Grotesk', sans-serif !important;
        }}

        header[data-testid="stHeader"] {{
            background-color: {CANVAS_BG} !important;
        }}

        /* Main Page Headings in Primary Color (#11254e) */
        h1, h2, h3, h4, .stSubheader, [data-testid="stMarkdownContainer"] h2, [data-testid="stMarkdownContainer"] h3 {{
            color: {PRIMARY_COLOR} !important;
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 700 !important;
            letter-spacing: -0.01em;
        }}

        /* Top Branded Banner */
        .main-header {{
            background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, #1b3b7a 100%);
            padding: 1.5rem 2rem;
            border-radius: 12px;
            border-bottom: 4px solid {SECONDARY_COLOR};
            color: #ffffff;
            margin-bottom: 1.5rem;
            box-shadow: 0 6px 18px rgba(17, 37, 78, 0.16);
        }}
        .main-header h1 {{
            color: #ffffff !important;
            margin: 0;
            font-size: 1.85rem;
        }}
        .main-header p {{
            color: {SECONDARY_COLOR} !important;
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
            font-family: 'JetBrains Mono', monospace !important;
        }}

        /* Original Deep Navy Sidebar (#11254e) + White Text */
        section[data-testid="stSidebar"], section[data-testid="stSidebar"] > div {{
            background-color: {PRIMARY_COLOR} !important;
        }}
        section[data-testid="stSidebar"] * {{
            color: #ffffff !important;
        }}
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] div[data-baseweb="select"] * {{
            color: {CARD_BG} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {{
            background-color: rgba(138, 214, 251, 0.14) !important;
            border: 1.5px dashed {SECONDARY_COLOR} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {{
            color: {PRIMARY_COLOR} !important;
            background-color: {SECONDARY_COLOR} !important;
            font-weight: 700 !important;
        }}

        /* Replace Predefined Red Accents with #8ad6fb & #11254e */
        span[data-baseweb="tag"] {{
            background-color: {SECONDARY_COLOR} !important;
            color: {PRIMARY_COLOR} !important;
            border: 1px solid {PRIMARY_COLOR} !important;
            font-weight: 700 !important;
        }}
        span[data-baseweb="tag"] svg {{
            fill: {PRIMARY_COLOR} !important;
        }}
        div[data-baseweb="input"]:focus-within,
        div[data-baseweb="select"] > div:focus-within {{
            border-color: {SECONDARY_COLOR} !important;
            box-shadow: 0 0 0 2px {SECONDARY_COLOR} !important;
        }}

        /* Emphasized Industrial KPI Metric Cards */
        div[data-testid="stMetric"] {{
            background: linear-gradient(180deg, {CARD_BG} 0%, #e4eff9 100%) !important;
            border-left: 6px solid {PRIMARY_COLOR};
            border-top: 1px solid #cbd5e1;
            border-right: 1px solid #cbd5e1;
            border-bottom: 4px solid {SECONDARY_COLOR};
            padding: 18px 22px;
            border-radius: 10px;
            box-shadow: 0 5px 14px rgba(17, 37, 78, 0.10);
        }}
        div[data-testid="stMetric"] label {{
            color: {PRIMARY_COLOR} !important;
            font-weight: 700 !important;
            font-size: 0.83rem !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
            color: {PRIMARY_COLOR} !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 1.8rem !important;
            font-weight: 800 !important;
        }}

        /* Tabs Styling */
        div[data-baseweb="tab-highlight"] {{
            background-color: {PRIMARY_COLOR} !important;
            height: 4px !important;
        }}
        button[data-baseweb="tab"] {{
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 700 !important;
            color: {PRIMARY_COLOR} !important;
            font-size: 1rem !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            background-color: rgba(253, 251, 251, 0.55) !important;
        }}

        /* Dataframes & Tables: Off-White Surface + Crisp Black Content (#000000) */
        [data-testid="stDataFrame"], [data-testid="stTable"], table {{
            background-color: {CARD_BG} !important;
            color: {TEXT_BLACK} !important;
            font-family: 'JetBrains Mono', monospace !important;
            font-size: 0.85rem !important;
            border: 1.5px solid {PRIMARY_COLOR} !important;
            border-radius: 6px;
        }}
        th {{
            background-color: {PRIMARY_COLOR} !important;
            color: #ffffff !important;
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 700 !important;
        }}
        td {{
            color: {TEXT_BLACK} !important;
            background-color: {CARD_BG} !important;
        }}
        div[data-testid="stSpinner"] > div {{
            color: #11254e !important;
            font-family: 'Space Grotesk', sans-serif !important;
            font-weight: 700 !important;
            font-size: 1rem !important;
        }}
    </style>
    """,
    unsafe_allow_html=True,
)

# Top Branded Banner
st.markdown(
    """
    <div class="main-header">
        <h1>🛡️ Credit Risk & Accounts Receivable Intelligence</h1>
        <p>Djawahir ERP Operational Gatekeeper & Collections Analytics</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# 1. Sidebar Logo, Direct File Upload & Controls
st.sidebar.image("assets/logo.png", use_container_width=True)
st.sidebar.divider()
# 1. Sidebar Direct File Upload & Controls
st.sidebar.header("📂 Upload Djawahir Exports")
uploaded_t1 = st.sidebar.file_uploader(
    "1. Sales & Settlements Ledger (CSV)",
    type=["csv"],
    help="Export 'État des ventes / règlements' from Djawahir",
)
uploaded_t2 = st.sidebar.file_uploader(
    "2. Invoice Headers Export (CSV)",
    type=["csv"],
    help="Export 'Liste des factures' from Djawahir",
)

st.sidebar.divider()
st.sidebar.header("⚙️ Evaluation Settings")
ref_date = st.sidebar.date_input("Reference Evaluation Date", value=date.today())
cei_window = st.sidebar.selectbox(
    "CEI Lookback Period (Days)", options=[30, 90, 180, 365], index=1
)


# 2. Load & Process Data (Point-in-time dynamic across all 5 pillars)
@st.cache_data(show_spinner=False)
def get_all_data(t1_bytes, t2_bytes, r_date, window_days):
    t1_buf = io.BytesIO(t1_bytes)
    t2_buf = io.BytesIO(t2_bytes)
    df_inv, df_unalloc = load_and_clean_djawahir(
        t1_buf, t2_buf, reference_date=str(r_date)
    )
    gk = build_gatekeeper_table(df_inv, df_unalloc)
    aging_sum = build_aging_summary(df_inv)
    client_aging = build_client_aging_matrix(df_inv)
    cei_metrics = compute_cei(
        df_inv, df_unalloc, reference_date=str(r_date), lookback_days=window_days
    )
    beh_kpis, method_friction_df, client_discipline_df = build_payment_behavior_metrics(
        df_inv
    )
    pareto_df, conc_kpis = build_pareto_debtors(gk, top_n=10)
    dso_trend_df = build_monthly_dso_trend(df_inv, reference_date=str(r_date))
    rep_exposure_df = build_sales_rep_exposure(df_inv)
    rfm_df, cluster_summary_df = run_rfm_kmeans_segmentation(
        df_inv, reference_date=str(r_date), n_clusters=3
    )
    ml_artifacts = train_late_payment_models(df_inv)

    return (
        df_inv,
        df_unalloc,
        gk,
        aging_sum,
        client_aging,
        cei_metrics,
        beh_kpis,
        method_friction_df,
        client_discipline_df,
        pareto_df,
        conc_kpis,
        dso_trend_df,
        rep_exposure_df,
        rfm_df,
        cluster_summary_df,
        ml_artifacts,
    )


if uploaded_t1 is None or uploaded_t2 is None:
    st.info(
        "👈 **Upload both Djawahir CSV files in the left sidebar** "
        "(`État des ventes / règlements` and `Liste des factures`) "
        "to launch the dashboard."
    )
    st.stop()

try:
    with st.spinner("⚙️ Processing Djawahir ledger, aging metrics & training ML risk models..."):
        (
            df_invoices,
            df_unallocated,
            gatekeeper_df,
            aging_summary,
            client_aging_df,
            cei,
            beh_kpis,
            method_friction_df,
            client_discipline_df,
            pareto_df,
            conc_kpis,
            dso_trend_df,
            rep_exposure_df,
            rfm_df,
            cluster_summary_df,
            ml_artifacts,
        ) = get_all_data(
            uploaded_t1.getvalue(),
            uploaded_t2.getvalue(),
            ref_date,
            cei_window,
        )


    tab_a, tab_b, tab_c, tab_d, tab_ml = st.tabs(
        [
            "🚦 Go / No-Go Gatekeeper",
            "⏳ Aging Receivables & CEI",
            "💳 Payment Behavior & Friction",
            "📈 Concentration & DSO Trends",
            "🤖 ML Risk Scoring & Segmentation",
        ]
    )

    # =========================================================================
    # TAB 1: PILLAR A — GO / NO-GO GATEKEEPER
    # =========================================================================
    with tab_a:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Net Unpaid Exposure",
            f"{gatekeeper_df['Net_Unpaid_Exposure'].sum():,.0f} DZD",
        )
        c2.metric(
            "Overdue (>60 Days)",
            f"{gatekeeper_df['Overdue_60Plus_Balance'].sum():,.0f} DZD",
        )
        c3.metric(
            "🔴 Credit Hold (RED)",
            int((gatekeeper_df["Gatekeeper_Status"] == "RED").sum()),
        )
        c4.metric(
            "🟠 Advance Deposit (AMBER)",
            int((gatekeeper_df["Gatekeeper_Status"] == "AMBER").sum()),
        )

        st.markdown("<br>", unsafe_allow_html=True)

        col_f1, col_f2 = st.columns([1, 2])
        with col_f1:
            status_filter = st.multiselect(
                "Filter Gatekeeper Status",
                options=["RED", "AMBER", "GREEN"],
                default=["RED", "AMBER", "GREEN"],
            )
        with col_f2:
            search_query = st.text_input("Search Client Name or Code", "")

        filtered_gk = gatekeeper_df[
            gatekeeper_df["Gatekeeper_Status"].isin(status_filter)
        ].copy()

        if search_query:
            mask = (
                filtered_gk["Nom / R.S Client"].str.contains(
                    search_query, case=False, na=False
                )
                | filtered_gk["Code client"].astype(str).str.contains(
                    search_query, case=False, na=False
                )
            )
            filtered_gk = filtered_gk[mask]

        st.subheader("📋 Client 'Go / No-Go' Decision Matrix")

        def highlight_status(val):
            colors = {
                "RED": "background-color: #ffcccc; color: #900000; font-weight: bold;",
                "AMBER": "background-color: #fff0cc; color: #8a5300; font-weight: bold;",
                "GREEN": "background-color: #d4edda; color: #155724; font-weight: bold;",
            }
            return colors.get(val, "")

        display_cols = [
            "Gatekeeper_Status",
            "Code client",
            "Nom / R.S Client",
            "Net_Unpaid_Exposure",
            "Overdue_Balance",
            "Max_Days_Overdue",
            "Bounced_Check_Count",
            "Avg_DBT",
            "Sales_Action",
            "Trigger_Reasons",
        ]

        styled_gk = (
            filtered_gk[display_cols]
            .style.map(highlight_status, subset=["Gatekeeper_Status"])
            .format(
                {
                    "Net_Unpaid_Exposure": "{:,.0f} DZD",
                    "Overdue_Balance": "{:,.0f} DZD",
                    "Avg_DBT": "{:.0f} d",
                }
            )
        )
        st.dataframe(styled_gk, use_container_width=True, height=420)

        st.subheader("🔍 Client Invoice Drill-Down")
        if not filtered_gk.empty:
            label_df = filtered_gk.dropna(subset=["Code client"]).copy()
            label_df["__label__"] = (
                label_df["Code client"].astype(str)
                + " — "
                + label_df["Nom / R.S Client"].fillna("(unknown)").astype(str)
            )
            if not label_df.empty:
                selected_client = st.selectbox(
                    "Select a client to inspect individual invoices:",
                    options=label_df["__label__"].tolist(),
                )
                if selected_client:
                    client_code = selected_client.split(" — ")[0]
                    client_inv = df_invoices[
                        df_invoices["Code client"].astype(str) == str(client_code)
                    ][
                        [
                            "Date",
                            "N° Facture",
                            "Montant Vente",
                            "Valeur Règlement",
                            "Balance_Due",
                            "Due_Date",
                            "Payment_Date",
                            "Days_Beyond_Terms",
                            "Aging_Bucket",
                            "Créé par",
                        ]
                    ]
                    st.dataframe(client_inv, use_container_width=True)

    # =========================================================================
    # TAB 2: PILLAR B — AGING RECEIVABLES & CEI
    # =========================================================================
    with tab_b:
        total_ar = aging_summary["Open_Balance"].sum()
        overdue_ar = aging_summary[
            aging_summary["Aging_Bucket"] != "Current (Not Due)"
        ]["Open_Balance"].sum()
        severe_ar = aging_summary[
            aging_summary["Aging_Bucket"].isin(["61-90 Days", "90+ Days"])
        ]["Open_Balance"].sum()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric(
            f"Collection Effectiveness (CEI {cei_window}d)",
            f"{cei['cei_pct']:.1f}%",
        )
        k2.metric("Total Open Receivables", f"{total_ar:,.0f} DZD")
        k3.metric("Total Overdue (>0 Days)", f"{overdue_ar:,.0f} DZD")
        k4.metric("Severe Overdue (61+ Days)", f"{severe_ar:,.0f} DZD")

        st.markdown("<br>", unsafe_allow_html=True)

        col_chart, col_tbl = st.columns([1.3, 1])

        with col_chart:
            st.subheader("📊 Open Receivables by Aging Bucket")
            bucket_colors = {
                "Current (Not Due)": SECONDARY_COLOR,
                "1-30 Days": "#4da6ff",
                "31-60 Days": "#1e56a0",
                "61-90 Days": PRIMARY_COLOR,
                "90+ Days": "#09152e",
            }
            fig_aging = px.bar(
                aging_summary,
                x="Aging_Bucket",
                y="Open_Balance",
                text=aging_summary["Share_Pct"].apply(lambda x: f"{x:.1f}%"),
                color="Aging_Bucket",
                color_discrete_map=bucket_colors,
                labels={
                    "Aging_Bucket": "Aging Bucket",
                    "Open_Balance": "Open Balance (DZD)",
                },
            )
            fig_aging.update_traces(textposition="outside")
            fig_aging.update_layout(
                showlegend=False,
                yaxis_title="Balance Due (DZD)",
                xaxis_title="",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color=PRIMARY_COLOR),
            )
            fig_aging = apply_navy_theme(fig_aging)
            st.plotly_chart(fig_aging, use_container_width=True)

        with col_tbl:
            st.subheader("📑 Aging Bucket Summary & CEI Inputs")
            st.dataframe(
                aging_summary.style.format(
                    {
                        "Open_Balance": "{:,.0f} DZD",
                        "Share_Pct": "{:.1f}%",
                        "Avg_Days_Overdue": "{:.0f} d",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("ℹ️ View CEI Formula Components"):
            st.write(
                f"Beginning Receivables (before {cei_window}d window): "
                f"{cei['beginning_receivables']:,.0f} DZD"
            )
            st.write(
                f"Net Credit Sales (in period): {cei['credit_sales']:,.0f} DZD"
            )
            st.write(
                f"Ending Total Receivables: {cei['ending_total_receivables']:,.0f} DZD"
            )
            st.write(
                "Ending Current (Not Due) Receivables: "
                f"{cei['ending_current_receivables']:,.0f} DZD"
            )

        st.divider()
        st.subheader("🏢 Debtor Aging Matrix (Client Breakdown)")
        bucket_cols = [
            "Current (Not Due)",
            "1-30 Days",
            "31-60 Days",
            "61-90 Days",
            "90+ Days",
            "Total_Open",
        ]
        st.dataframe(
            client_aging_df.style.format({c: "{:,.0f}" for c in bucket_cols}),
            use_container_width=True,
            height=400,
        )

    # =========================================================================
    # TAB 3: PILLAR C — PAYMENT BEHAVIOR & DUE-DATE DISCIPLINE
    # =========================================================================
    with tab_c:
        p1, p2, p3, p4 = st.columns(4)
        p1.metric(
            "On-Time Rate (Settled)",
            f"{beh_kpis['on_time_rate_settled']:.1f}%",
        )
        p2.metric(
            "On-Time Rate (All Invoices)",
            f"{beh_kpis['on_time_rate_all']:.1f}%",
        )
        p3.metric(
            "Median Days Beyond Terms",
            f"{beh_kpis['median_dbt']:.0f} d",
        )
        p4.metric(
            "Avg Settlement Cycle",
            f"{beh_kpis['avg_settlement_cycle']:.0f} d",
        )

        st.markdown("<br>", unsafe_allow_html=True)

        col_m1, col_m2 = st.columns([1.2, 1])

        with col_m1:
            st.subheader("⚖️ Payment Method Friction (Avg Delay Beyond Terms)")
            if not method_friction_df.empty:
                fig_friction = px.bar(
                    method_friction_df,
                    x="Payment_Method_Clean",
                    y="Avg_DBT",
                    text=method_friction_df["Avg_DBT"].apply(
                        lambda x: f"{x:.1f} d"
                    ),
                    color="Payment_Method_Clean",
                    color_discrete_sequence=[
                        PRIMARY_COLOR,
                        SECONDARY_COLOR,
                        "#2b5c8f",
                        "#64748b",
                    ],
                    labels={
                        "Payment_Method_Clean": "Payment Method",
                        "Avg_DBT": "Average Days Beyond Terms (DBT)",
                    },
                )
                fig_friction.add_hline(
                    y=0,
                    line_dash="dash",
                    line_color="#16a34a",
                    annotation_text="Due Date (0d)",
                )
                fig_friction.update_traces(textposition="outside")
                fig_friction.update_layout(
                    showlegend=False,
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=PRIMARY_COLOR),
                )
                fig_friction = apply_navy_theme(fig_friction)
                st.plotly_chart(fig_friction, use_container_width=True)
            else:
                st.info("No settled payments found in the dataset.")

        with col_m2:
            st.subheader("📑 Payment Mode Performance")
            if not method_friction_df.empty:
                st.dataframe(
                    method_friction_df.style.format(
                        {
                            "Total_Collected": "{:,.0f} DZD",
                            "Avg_DBT": "{:.1f} d",
                            "Median_DBT": "{:.0f} d",
                            "On_Time_Rate_Pct": "{:.1f}%",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No settled payments to summarize.")

        st.divider()
        st.subheader("📉 Client Due-Date Discipline & Preferred Payment Mode")
        st.dataframe(
            client_discipline_df.style.format(
                {
                    "On_Time_Rate_Pct": "{:.1f}%",
                    "Avg_DBT": "{:.1f} d",
                    "Median_DBT": "{:.0f} d",
                    "Max_DBT": "{:.0f} d",
                }
            ),
            use_container_width=True,
            height=420,
        )

    # =========================================================================
    # TAB 4: PILLAR D — PORTFOLIO CONCENTRATION & DSO TRENDS
    # =========================================================================
    with tab_d:
        rolling = (
            dso_trend_df["Rolling_3M_DSO"].dropna()
            if "Rolling_3M_DSO" in dso_trend_df.columns
            else pd.Series(dtype=float)
        )
        latest_dso = rolling.iloc[-1] if not rolling.empty else 0.0

        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Top 5 Debtors Share", f"{conc_kpis['top5_share_pct']:.1f}%")
        d2.metric("Top 10 Debtors Share", f"{conc_kpis['top10_share_pct']:.1f}%")
        d3.metric("Clients Holding 80% of AR", f"{conc_kpis['clients_for_80pct']}")
        d4.metric("3-Month Rolling DSO", f"{latest_dso:.0f} Days")

        st.markdown("<br>", unsafe_allow_html=True)

        col_p1, col_p2 = st.columns([1.3, 1])

        with col_p1:
            st.subheader("📊 Top 10 Debtors — Pareto Concentration (80/20)")
            if not pareto_df.empty:
                fig_pareto = make_subplots(specs=[[{"secondary_y": True}]])
                fig_pareto.add_trace(
                    go.Bar(
                        x=pareto_df["Nom / R.S Client"],
                        y=pareto_df["Net_Unpaid_Exposure"],
                        name="Net Exposure (DZD)",
                        marker_color=PRIMARY_COLOR,
                    ),
                    secondary_y=False,
                )
                fig_pareto.add_trace(
                    go.Scatter(
                        x=pareto_df["Nom / R.S Client"],
                        y=pareto_df["Cumulative_Pct"],
                        name="Cumulative Share (%)",
                        mode="lines+markers",
                        line=dict(color=SECONDARY_COLOR, width=3),
                        marker=dict(
                            size=8,
                            color=PRIMARY_COLOR,
                            line=dict(width=2, color=SECONDARY_COLOR),
                        ),
                    ),
                    secondary_y=True,
                )
                fig_pareto.add_hline(
                    y=80, line_dash="dash", line_color=PRIMARY_COLOR, secondary_y=True
                )
                fig_pareto.update_layout(
                    yaxis_title="Net Exposure (DZD)",
                    yaxis2_title="Cumulative Share (%)",
                    yaxis2=dict(range=[0, 105]),
                    xaxis_tickangle=-30,
                    legend=dict(orientation="h", y=1.12),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                fig_pareto = apply_navy_theme(fig_pareto)
                st.plotly_chart(fig_pareto, use_container_width=True)
            else:
                st.info("No open debtor exposure to rank.")

        with col_p2:
            st.subheader("📑 Top 10 Debtors Breakdown")
            if not pareto_df.empty:
                st.dataframe(
                    pareto_df.style.format(
                        {
                            "Net_Unpaid_Exposure": "{:,.0f} DZD",
                            "Share_Pct": "{:.1f}%",
                            "Cumulative_Pct": "{:.1f}%",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No open debtor exposure to summarize.")

        st.divider()

        col_dso, col_rep = st.columns([1.3, 1])

        with col_dso:
            st.subheader("📉 Monthly & 3-Month Rolling DSO Trend")
            if not dso_trend_df.empty:
                fig_dso = go.Figure()
                fig_dso.add_trace(
                    go.Bar(
                        x=dso_trend_df["Month"],
                        y=dso_trend_df["DSO_Days"],
                        name="Monthly DSO (Days)",
                        marker_color=SECONDARY_COLOR,
                        opacity=0.85,
                    )
                )
                fig_dso.add_trace(
                    go.Scatter(
                        x=dso_trend_df["Month"],
                        y=dso_trend_df["Rolling_3M_DSO"],
                        name="3-Month Rolling DSO",
                        mode="lines+markers",
                        line=dict(color=PRIMARY_COLOR, width=3),
                    )
                )
                fig_dso.add_hline(
                    y=30,
                    line_dash="dash",
                    line_color="#16a34a",
                    annotation_text="Target Net-30",
                )
                fig_dso.update_layout(
                    yaxis_title="Days Sales Outstanding (DSO)",
                    xaxis_title="",
                    legend=dict(orientation="h", y=1.12),
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                )
                fig_dso = apply_navy_theme(fig_dso)
                st.plotly_chart(fig_dso, use_container_width=True)
            else:
                st.info("Not enough data to compute DSO trend.")

        with col_rep:
            st.subheader("🧑‍💼 Open Exposure by Sales Rep (Créé par)")
            if not rep_exposure_df.empty:
                st.dataframe(
                    rep_exposure_df.style.format(
                        {
                            "Total_Billed": "{:,.0f} DZD",
                            "Open_Balance": "{:,.0f} DZD",
                            "Overdue_Balance": "{:,.0f} DZD",
                            "Late_Rate_Pct": "{:.1f}%",
                            "Avg_DBT": "{:.0f} d",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No sales-rep exposure data available.")

    # =========================================================================
    # TAB 5: DATA SCIENCE LAYER — K-MEANS SEGMENTATION & LATE-PAYMENT PREDICTION
    # =========================================================================
    with tab_ml:
        st.subheader(
            "🧬 Part 1: Unsupervised RFM + Payment Discipline Clustering (K-Means)"
        )
        col_c1, col_c2 = st.columns([1.2, 1])

        with col_c1:
            if not rfm_df.empty:
                fig_cluster = px.scatter(
                    rfm_df,
                    x="Avg_DBT",
                    y="Monetary",
                    size="Frequency",
                    color="Persona",
                    hover_name="Nom / R.S Client",
                    hover_data={
                        "Code client": True,
                        "Late_Rate_Pct": ":.1f",
                        "Recency_Days": True,
                    },
                    color_discrete_sequence=[
                        PRIMARY_COLOR,
                        SECONDARY_COLOR,
                        "#2563eb",
                        "#64748b",
                    ],
                    labels={
                        "Avg_DBT": "Average Days Beyond Terms (Delay Discipline)",
                        "Monetary": "Total Billed Volume (DZD)",
                    },
                )
                fig_cluster.add_vline(x=0, line_dash="dash", line_color="#16a34a")
                fig_cluster.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=PRIMARY_COLOR),
                )
                fig_cluster = apply_navy_theme(fig_cluster)
                st.plotly_chart(fig_cluster, use_container_width=True)
            else:
                st.info("Not enough data to build behavioral clusters.")

        with col_c2:
            st.markdown("Behavioral Segment Profiles")
            if not cluster_summary_df.empty:
                st.dataframe(
                    cluster_summary_df.style.format(
                        {
                            "Avg_Recency_Days": "{:.0f} d",
                            "Avg_Invoices": "{:.1f}",
                            "Avg_Total_Billed": "{:,.0f} DZD",
                            "Avg_DBT": "{:.1f} d",
                            "Avg_Late_Rate_Pct": "{:.1f}%",
                            "Total_Open_Exposure": "{:,.0f} DZD",
                        }
                    ),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("No cluster profiles available.")

        with st.expander("📋 View Full Client Cluster Assignments"):
            if not rfm_df.empty:
                st.dataframe(
                    rfm_df[
                        [
                            "Code client",
                            "Nom / R.S Client",
                            "Persona",
                            "Recency_Days",
                            "Frequency",
                            "Monetary",
                            "Avg_DBT",
                            "Late_Rate_Pct",
                            "Open_Exposure",
                        ]
                    ].style.format(
                        {
                            "Monetary": "{:,.0f} DZD",
                            "Avg_DBT": "{:.1f} d",
                            "Late_Rate_Pct": "{:.1f}%",
                            "Open_Exposure": "{:,.0f} DZD",
                        }
                    ),
                    use_container_width=True,
                )
            else:
                st.info("No client cluster assignments to display.")

        st.divider()
        st.subheader(
            "🎯 Part 2: Supervised Late-Payment Risk Model (Chronological Validation)"
        )

        if ml_artifacts["status"] != "ok":
            st.warning(ml_artifacts["message"])
        else:
            m1, m2, m3, m4 = st.columns(4)
            auc_display = (
                f"{ml_artifacts['roc_auc']:.3f}"
                if ml_artifacts["roc_auc"] is not None
                else "N/A"
            )
            m1.metric("Out-of-Time ROC-AUC", auc_display)
            m2.metric("Test Accuracy", f"{ml_artifacts['accuracy_pct']:.1f}%")
            m3.metric("Delay Prediction MAE", f"± {ml_artifacts['mae_days']:.1f} Days")
            m4.metric(
                "Train / Test Invoices",
                f"{ml_artifacts['train_size']} / {ml_artifacts['test_size']}",
            )

            st.markdown("<br>", unsafe_allow_html=True)

            col_fi, col_sim = st.columns([1, 1.2])

            with col_fi:
                st.markdown("🔍 Top Predictive Risk Drivers (Feature Importance)")
                fi_df = ml_artifacts["feature_importance"]
                fi_sorted = fi_df.sort_values("Importance_Pct", ascending=True)
                fig_fi = px.bar(
                    fi_sorted,
                    x="Importance_Pct",
                    y="Feature",
                    orientation="h",
                    text=fi_sorted["Importance_Pct"].apply(lambda x: f"{x:.1f}%"),
                    color_discrete_sequence=[PRIMARY_COLOR],
                    labels={
                        "Importance_Pct": "Relative Importance (%)",
                        "Feature": "",
                    },
                )
                fig_fi.update_traces(textposition="outside")
                fig_fi.update_layout(
                    plot_bgcolor="rgba(0,0,0,0)",
                    paper_bgcolor="rgba(0,0,0,0)",
                    font=dict(color=PRIMARY_COLOR),
                )
                fig_fi = apply_navy_theme(fig_fi)
                st.plotly_chart(fig_fi, use_container_width=True)

            with col_sim:
                st.markdown("🧪 Interactive New Proforma / Intervention Risk Simulator")
                profiles = ml_artifacts["client_profiles"]

                if profiles.empty:
                    st.info("No client profiles available for simulation.")
                else:
                    # Defensive label construction (NaN-safe, dtype-safe)
                    profile_labels = (
                        profiles["Code client"].astype(str)
                        + " — "
                        + profiles["Nom / R.S Client"]
                        .fillna("(unknown)")
                        .astype(str)
                    )

                    sim_client = st.selectbox(
                        "Select Client Account:",
                        options=profile_labels.tolist(),
                    )
                    c_code = sim_client.split(" — ")[0]
                    c_rows = profiles[
                        profiles["Code client"].astype(str) == str(c_code)
                    ]
                    if c_rows.empty:
                        st.warning(
                            "Client not found in profiles — selection may have gone stale."
                        )
                    else:
                        c_row = c_rows.iloc[0]

                        prior_avg = c_row["Prior_Avg_Amount"]
                        prior_avg = (
                            float(prior_avg) if pd.notna(prior_avg) else 100000.0
                        )

                        default_terms_val = c_row["Default_Terms"]
                        try:
                            default_terms = (
                                int(default_terms_val)
                                if pd.notna(default_terms_val)
                                else 30
                            )
                        except (ValueError, TypeError):
                            default_terms = 30
                        terms_options = [15, 30, 45, 60, 90, 120]
                        default_idx = (
                            terms_options.index(default_terms)
                            if default_terms in terms_options
                            else 1
                        )

                        sim_col1, sim_col2 = st.columns(2)

                        with sim_col1:
                            sim_amount = st.number_input(
                                "Proposed Proforma Amount (DZD)",
                                min_value=10000.0,
                                value=float(
                                    max(100000.0, round(prior_avg, -3))
                                ),
                                step=50000.0,
                            )
                            sim_terms = st.selectbox(
                                "Agreed Payment Terms (Days)",
                                options=terms_options,
                                index=default_idx,
                            )

                        with sim_col2:
                            sim_has_po = st.checkbox(
                                "Official Purchase Order (BC) Received", value=True
                            )
                            sim_a_terme = st.checkbox(
                                "Contractual 'A Terme' Mode", value=False
                            )
                            sim_month = st.slider(
                                "Expected Billing Month",
                                1,
                                12,
                                int(ref_date.month),
                            )

                        ratio = (
                            sim_amount / prior_avg
                            if prior_avg > 0
                            else 1.0
                        )

                        X_sim = pd.DataFrame(
                            [
                                {
                                    "Log_Net_Billed": np.log1p(sim_amount),
                                    "Payment_Terms_Days": sim_terms,
                                    "Has_PO": int(sim_has_po),
                                    "Is_A_Terme": int(sim_a_terme),
                                    "Invoice_Month": sim_month,
                                    "Prior_Invoice_Count": c_row[
                                        "Prior_Invoice_Count"
                                    ],
                                    "Prior_Late_Rate": c_row["Prior_Late_Rate"],
                                    "Prior_Avg_DBT": c_row["Prior_Avg_DBT"],
                                    "Prior_Bounce_Count": c_row[
                                        "Prior_Bounce_Count"
                                    ],
                                    "Amount_vs_Client_Avg": ratio,
                                }
                            ]
                        )[ml_artifacts["feature_cols"]]

                        late_prob = (
                            float(ml_artifacts["classifier"].predict_proba(X_sim)[0, 1])
                            * 100.0
                        )
                        pred_dbt = float(
                            ml_artifacts["regressor"].predict(X_sim)[0]
                        )

                        res1, res2 = st.columns(2)
                        res1.metric("Predicted Late Risk", f"{late_prob:.1f}%")
                        res2.metric("Expected Delay (DBT)", f"{pred_dbt:+.0f} Days")

                        if late_prob >= 70 or pred_dbt > 30:
                            st.warning(
                                "🛡️ ML Recommendation: High delay probability — "
                                "require 50%–100% advance deposit before dispatching."
                            )
                        elif late_prob >= 40 or pred_dbt > 10:
                            st.info(
                                "📋 ML Recommendation: Moderate delay risk — "
                                "confirm signed PO & bank transfer terms."
                            )
                        else:
                            st.success(
                                "✅ ML Recommendation: Low delay risk — "
                                "safe to proceed under standard terms."
                            )

except Exception as e:
    st.error(f"Error processing uploaded files: {e}")