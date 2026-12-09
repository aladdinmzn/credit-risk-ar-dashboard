import io
from datetime import date

import streamlit as st
import pandas as pd
import plotly.express as px

from src.preprocessing import load_and_clean_djawahir
from src.pillar_gatekeeper import build_gatekeeper_table
from src.pillar_aging import build_aging_summary, build_client_aging_matrix, compute_cei
from src.pillar_behavior import build_payment_behavior_metrics

st.set_page_config(page_title="AR & Credit Risk Intelligence", layout="wide")

PRIMARY_COLOR = "#11254e"
SECONDARY_COLOR = "#8ad6fb"

# Custom CSS for #11254e (Primary), #8ad6fb (Secondary), and Emphasized KPI Cards
st.markdown(
    f"""
    <style>
        /* Header Banner */
        .main-header {{
            background: linear-gradient(135deg, {PRIMARY_COLOR} 0%, #1b3b7a 100%);
            padding: 1.5rem 2rem;
            border-radius: 12px;
            border-bottom: 4px solid {SECONDARY_COLOR};
            color: white;
            margin-bottom: 1.5rem;
        }}
        .main-header h1 {{
            color: white;
            margin: 0;
            font-size: 1.85rem;
        }}
        .main-header p {{
            color: {SECONDARY_COLOR};
            margin: 0.35rem 0 0 0;
            font-size: 0.95rem;
        }}

        /* Sidebar Styling */
        section[data-testid="stSidebar"] {{
            background-color: {PRIMARY_COLOR};
        }}
        section[data-testid="stSidebar"] * {{
            color: #ffffff !important;
        }}
        section[data-testid="stSidebar"] input,
        section[data-testid="stSidebar"] div[data-baseweb="select"] * {{
            color: {PRIMARY_COLOR} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] section {{
            background-color: rgba(138, 214, 251, 0.14);
            border: 1px dashed {SECONDARY_COLOR};
        }}
        section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {{
            color: {PRIMARY_COLOR} !important;
            background-color: {SECONDARY_COLOR} !important;
            font-weight: 700 !important;
        }}

        /* Emphasized KPI Metric Cards */
        div[data-testid="stMetric"] {{
            background: linear-gradient(180deg, #ffffff 0%, #f4faff 100%);
            border-left: 6px solid {PRIMARY_COLOR};
            border-top: 1px solid #d0e7f9;
            border-right: 1px solid #d0e7f9;
            border-bottom: 3px solid {SECONDARY_COLOR};
            padding: 18px 22px;
            border-radius: 10px;
            box-shadow: 0 6px 14px rgba(17, 37, 78, 0.09);
        }}
        div[data-testid="stMetric"] label {{
            color: #334155 !important;
            font-weight: 700 !important;
            font-size: 0.85rem !important;
            text-transform: uppercase;
            letter-spacing: 0.05em;
        }}
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {{
            color: {PRIMARY_COLOR} !important;
            font-size: 1.85rem !important;
            font-weight: 800 !important;
        }}

        /* Tabs Styling */
        button[data-baseweb="tab"] {{
            font-weight: 700 !important;
            color: {PRIMARY_COLOR} !important;
            font-size: 1rem !important;
        }}
        button[data-baseweb="tab"][aria-selected="true"] {{
            border-bottom: 3px solid {SECONDARY_COLOR} !important;
            background-color: rgba(138, 214, 251, 0.22) !important;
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
ref_date = st.sidebar.date_input("Reference Evaluation Date", value=date(2026, 12, 6))
cei_window = st.sidebar.selectbox(
    "CEI Lookback Period (Days)", options=[30, 90, 180, 365], index=1
)


# 2. Load & Process Data (cached by uploaded file bytes)
@st.cache_data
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
    )


if uploaded_t1 is None or uploaded_t2 is None:
    st.info(
        "👈 **Upload both Djawahir CSV files in the left sidebar** "
        "(`État des ventes / règlements` and `Liste des factures`) "
        "to launch the dashboard."
    )
    st.stop()

try:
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
    ) = get_all_data(
        uploaded_t1.getvalue(),
        uploaded_t2.getvalue(),
        ref_date,
        cei_window,
    )

    tab_a, tab_b, tab_c = st.tabs(
        [
            "🚦 Pillar A: Go / No-Go Gatekeeper",
            "⏳ Pillar B: Aging Receivables & CEI",
            "💳 Pillar C: Payment Behavior & Friction",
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
                    "Net_Unpaid_Exposure": "{:,.2f} DZD",
                    "Overdue_Balance": "{:,.2f} DZD",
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
                "90+ Days": "#b91c1c",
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
            st.plotly_chart(fig_aging, use_container_width=True)

        with col_tbl:
            st.subheader("📑 Aging Bucket Summary & CEI Inputs")
            st.dataframe(
                aging_summary.style.format(
                    {
                        "Open_Balance": "{:,.2f} DZD",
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
                f"{cei['beginning_receivables']:,.2f} DZD"
            )
            st.write(
                f"Net Credit Sales (in period): {cei['credit_sales']:,.2f} DZD"
            )
            st.write(
                f"Ending Total Receivables: {cei['ending_total_receivables']:,.2f} DZD"
            )
            st.write(
                "Ending Current (Not Due) Receivables: "
                f"{cei['ending_current_receivables']:,.2f} DZD"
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
            client_aging_df.style.format({c: "{:,.2f}" for c in bucket_cols}),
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

except Exception as e:
    st.error(f"Error processing uploaded files: {e}")