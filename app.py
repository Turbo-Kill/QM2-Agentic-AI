"""E-Commerce Profitability & Management Decision-Support Web Application."""

from __future__ import annotations

import hashlib
import html
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    REQUIRED_COLUMNS,
    ScenarioParams,
    DatasetValidationError,
    compute_kpis,
    compute_reconciliation_table,
    compute_segment_summary,
    generate_management_insights,
    simulate_scenario,
    solve_goal_seek,
    validate_and_clean_orders,
)

st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 60%, #2563EB 100%);
        color: #FFFFFF;
        padding: 1.5rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0.45rem 0 0 0;
        font-size: 0.98rem;
        color: #DBEAFE;
    }
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #2563EB;
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    }
    .insight-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2563EB;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.75rem;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.03);
    }
    .insight-card h4 {
        margin: 0 0 0.35rem 0;
        font-size: 1.02rem;
        color: #0F172A;
    }
    .insight-card p {
        margin: 0;
        font-size: 0.93rem;
        color: #334155;
        line-height: 1.5;
    }
    button[data-baseweb="tab"] {
        font-weight: 600;
        padding: 0.55rem 1rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _clear_session_data() -> None:
    """Clear uploaded dataset and derived state from the current user session."""
    for key in ("dataset_sig", "orders_df", "quality_report", "goal_seek_result"):
        st.session_state.pop(key, None)


def _format_inr(val: float) -> str:
    return f"INR {val:,.0f}"


def main() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>E-Commerce Profitability & Decision-Support Dashboard</h1>
            <p>Interactive diagnostic analytics, financial reconciliation, what-if simulation, and goal-seeking for management decision support.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "**Privacy Notice:** This is a public classroom application. Please do **not** upload "
        "confidential, proprietary, or personal customer data. Uploaded files are processed in "
        "server memory for your current session only and are never saved to disk or shared."
    )

    with st.sidebar:
        st.header("1. Upload Dataset")
        uploaded_file = st.file_uploader(
            "Upload an e-commerce orders CSV file",
            type=["csv"],
            help="Any compatible CSV with the required order columns, regardless of filename.",
        )

    if uploaded_file is None:
        _clear_session_data()
        st.warning(
            "**No dataset uploaded yet.** Please upload a compatible e-commerce orders CSV file "
            "using the sidebar uploader to begin analysis."
        )
        with st.expander("Required CSV Columns"):
            st.write(", ".join(f"`{col}`" for col in REQUIRED_COLUMNS))
        return

    file_bytes = uploaded_file.getvalue()
    file_sig = f"{uploaded_file.name}:{len(file_bytes)}:{hashlib.sha256(file_bytes).hexdigest()}"

    if st.session_state.get("dataset_sig") != file_sig:
        _clear_session_data()
        try:
            clean_df, quality_report = validate_and_clean_orders(file_bytes)
        except DatasetValidationError as exc:
            st.error(f"**Invalid dataset:** {exc}")
            return
        st.session_state["dataset_sig"] = file_sig
        st.session_state["orders_df"] = clean_df
        st.session_state["quality_report"] = quality_report

    df: pd.DataFrame = st.session_state["orders_df"]
    q_report = st.session_state["quality_report"]

    # Sidebar filters
    with st.sidebar:
        st.header("2. Segment Filters")
        min_date = df["Order_Date"].min().date()
        max_date = df["Order_Date"].max().date()
        date_range = st.date_input(
            "Order Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
        )

        cities = sorted(df["City"].unique().tolist())
        sel_cities = st.multiselect("City", cities, default=cities)

        categories = sorted(df["Category"].unique().tolist())
        sel_categories = st.multiselect("Category", categories, default=categories)

        channels = sorted(df["Sales_Channel"].unique().tolist())
        sel_channels = st.multiselect("Sales Channel", channels, default=channels)

        campaigns = sorted(df["Campaign"].unique().tolist())
        sel_campaigns = st.multiselect("Campaign", campaigns, default=campaigns)

        products = sorted(df["Product"].unique().tolist())
        sel_products = st.multiselect("Product", products, default=products)

        ret_filter = st.radio("Return Status", ["All", "Non-Returned Only", "Returned Only"], index=0)

    # Apply filters
    if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
        start_d, end_d = pd.Timestamp(date_range[0]), pd.Timestamp(date_range[1])
    else:
        start_d = pd.Timestamp(date_range[0] if isinstance(date_range, (tuple, list)) else date_range)
        end_d = start_d

    mask = (
        (df["Order_Date"] >= start_d)
        & (df["Order_Date"] <= end_d)
        & df["City"].isin(sel_cities)
        & df["Category"].isin(sel_categories)
        & df["Sales_Channel"].isin(sel_channels)
        & df["Campaign"].isin(sel_campaigns)
        & df["Product"].isin(sel_products)
    )
    if ret_filter == "Non-Returned Only":
        mask &= ~df["Is_Returned"]
    elif ret_filter == "Returned Only":
        mask &= df["Is_Returned"]

    filtered_df = df.loc[mask].copy()

    if filtered_df.empty:
        st.warning("No orders match the current filter selection. Please broaden your filters in the sidebar.")
        return

    kpis = compute_kpis(filtered_df)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Executive Overview & Reconciliation",
            "Profitability Drivers & Diagnostics",
            "Management Insights & Priorities",
            "What-If, Sensitivity & Goal Seeking",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: EXECUTIVE OVERVIEW & FINANCIAL RECONCILIATION
    # ------------------------------------------------------------------
    with tab1:
        st.subheader("Key Performance Indicators (Actual Historical Data)")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Orders", f"{int(kpis['orders']):,}", f"{int(kpis['units']):,} units")
        c2.metric("Gross Sales", _format_inr(kpis["gross_sales"]), f"Avg disc {kpis['avg_discount_pct']:.1f}%")
        c3.metric("Net Sales (Pre-Return)", _format_inr(kpis["net_sales"]), f"-{_format_inr(kpis['refunded_sales'])} refunded")
        c4.metric("Realized Revenue (Post-Return)", _format_inr(kpis["realized_revenue"]))

        c5, c6, c7, c8 = st.columns(4)
        c5.metric(
            "Contribution Profit",
            _format_inr(kpis["contribution_profit"]),
            f"{kpis['profit_margin_realized_pct']:.2f}% of Realized Rev",
        )
        c6.metric(
            "Profit Margin (Realized Rev)",
            f"{kpis['profit_margin_realized_pct']:.2f}%",
            f"{kpis['profit_margin_net_pct']:.2f}% on Net Sales",
        )
        c7.metric("Return Rate", f"{kpis['return_rate_pct']:.2f}%", f"Handling: {_format_inr(kpis['return_handling_cost'])}")
        rating_str = f"{kpis['avg_rating']:.2f} / 5.0" if pd.notna(kpis["avg_rating"]) else "N/A"
        c8.metric(
            "Late Delivery & Rating",
            f"{kpis['late_delivery_rate_pct']:.1f}% late",
            f"Avg rating: {rating_str}",
        )

        with st.expander("Financial Definitions & Reconciliation Logic", expanded=False):
            st.markdown(
                """
                - **Gross Sales** = `Units * List_Price_INR`
                - **Net Sales (Pre-Return)** = `Gross Sales` after order discounts (`Discount_Pct`)
                - **Realized Revenue (Post-Return)** = `Net Sales` on non-returned orders (`0` on returned orders, since net sales are refunded)
                - **Product Cost (COGS)** = `Units * Unit_Cost_INR` (incurred on all orders; not recovered on returns in this dataset)
                - **Contribution Profit** = `Realized Revenue - Product Cost - Delivery Cost - Return Handling Cost`
                - **Primary Profit Margin Denominator**: **Realized Revenue (Post-Return)** (`Contribution Profit / Realized Revenue`). Margin on Pre-Return Net Sales is also shown for reference.
                """
            )

        col_w, col_t = st.columns([3, 2])
        with col_w:
            wf_labels = [
                "Gross Sales",
                "Discounts",
                "Net Sales",
                "Refunded (Returns)",
                "Realized Revenue",
                "Product Cost",
                "Delivery Cost",
                "Return Handling",
                "Contribution Profit",
            ]
            wf_measures = [
                "absolute",
                "relative",
                "total",
                "relative",
                "total",
                "relative",
                "relative",
                "relative",
                "total",
            ]
            wf_values = [
                kpis["gross_sales"],
                -kpis["discount_amount"],
                kpis["net_sales"],
                -kpis["refunded_sales"],
                kpis["realized_revenue"],
                -kpis["product_cost"],
                -kpis["delivery_cost"],
                -kpis["return_handling_cost"],
                kpis["contribution_profit"],
            ]
            fig_wf = go.Figure(
                go.Waterfall(
                    orientation="v",
                    measure=wf_measures,
                    x=wf_labels,
                    y=wf_values,
                    connector={"line": {"color": "rgb(120, 120, 120)"}},
                )
            )
            fig_wf.update_layout(
                title="Revenue-to-Profit Waterfall (INR)",
                template="plotly_white",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=420,
                margin=dict(t=50, b=20, l=20, r=20),
            )
            st.plotly_chart(fig_wf, use_container_width=True)

        with col_t:
            st.markdown("**Financial Reconciliation Table**")
            rec_df = compute_reconciliation_table(kpis)
            st.dataframe(
                rec_df.style.format({"Amount (INR)": "{:,.2f}", "% of Realized Revenue": "{:.2f}%"}),
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("Data Quality & Cleaning Summary", expanded=False):
            st.write(
                f"- **Rows loaded:** {q_report.raw_rows:,} | **Clean rows:** {q_report.clean_rows:,} | "
                f"**Dropped (missing/invalid required fields):** {q_report.dropped_rows:,}"
            )
            st.write(f"- **Date coverage:** {q_report.date_min} to {q_report.date_max}")
            st.write(f"- **City aliases standardized (e.g., Bangalore -> Bengaluru):** {q_report.city_aliases_standardized:,} rows")
            st.write(f"- **Missing Customer_Rating values:** {q_report.missing_ratings:,} ({q_report.missing_ratings_pct:.1f}%) — excluded from rating averages")
            st.write(f"- **Duplicate Order_IDs:** {q_report.duplicate_order_ids:,}")
            if q_report.max_profit_reconciliation_diff is not None:
                st.write(
                    f"- **Profit formula reconciliation max diff vs CSV `Contribution_Profit_INR`:** "
                    f"INR {q_report.max_profit_reconciliation_diff:.6f}"
                )

    # ------------------------------------------------------------------
    # TAB 2: PROFITABILITY DRIVERS & DIAGNOSTICS
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Segment Profitability Breakdown")
        dim = st.selectbox(
            "Select business dimension to inspect",
            ["Campaign", "Category", "Sales_Channel", "City", "Product"],
            index=0,
        )
        seg_df = compute_segment_summary(filtered_df, dim)

        ch1, ch2 = st.columns(2)
        with ch1:
            fig_prof = px.bar(
                seg_df,
                x=dim,
                y="Contribution_Profit_INR",
                color="Profit_Margin_Pct",
                color_continuous_scale="RdYlGn",
                title=f"Contribution Profit & Margin (%) by {dim}",
                hover_data=["Orders", "Realized_Revenue_INR", "Return_Rate_Pct", "Avg_Discount_Pct"],
            )
            fig_prof.update_layout(
                template="plotly_white",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=400,
            )
            st.plotly_chart(fig_prof, use_container_width=True)

        with ch2:
            fig_scatter = px.scatter(
                seg_df,
                x="Avg_Discount_Pct",
                y="Profit_Margin_Pct",
                size="Realized_Revenue_INR",
                color="Return_Rate_Pct",
                text=dim,
                color_continuous_scale="Reds",
                title=f"Discount % vs Profit Margin % by {dim} (bubble = Realized Revenue)",
            )
            fig_scatter.update_traces(textposition="top center")
            fig_scatter.update_layout(
                template="plotly_white",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=400,
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        st.dataframe(
            seg_df.style.format(
                {
                    "Orders": "{:,}",
                    "Net_Sales_INR": "{:,.0f}",
                    "Realized_Revenue_INR": "{:,.0f}",
                    "Contribution_Profit_INR": "{:,.0f}",
                    "Avg_Discount_Pct": "{:.1f}%",
                    "Return_Rate_Pct": "{:.1f}%",
                    "Late_Delivery_Pct": "{:.1f}%",
                    "Avg_Rating": "{:.2f}",
                    "Profit_Margin_Pct": "{:.2f}%",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.subheader("Returns, Delivery Performance & Daily Trend")
        d1, d2 = st.columns(2)
        with d1:
            ret_only = filtered_df[filtered_df["Is_Returned"]]
            if not ret_only.empty:
                rr_df = (
                    ret_only.groupby("Return_Reason", dropna=False)
                    .agg(Returns=("Order_ID", "count"), Profit_Impact=("Contribution_Profit_INR", "sum"))
                    .reset_index()
                    .sort_values("Returns", ascending=False)
                )
                fig_rr = px.bar(
                    rr_df,
                    x="Return_Reason",
                    y="Returns",
                    color="Profit_Impact",
                    color_continuous_scale="Reds_r",
                    title="Return Volume & Profit Loss by Return Reason",
                )
                fig_rr.update_layout(
                    template="plotly_white",
                    paper_bgcolor="rgba(0,0,0,0)",
                    plot_bgcolor="rgba(0,0,0,0)",
                    height=360,
                )
                st.plotly_chart(fig_rr, use_container_width=True)
            else:
                st.info("No returned orders in the current filter selection.")

        with d2:
            daily_df = (
                filtered_df.groupby("Order_Date")
                .agg(
                    Realized_Revenue_INR=("Realized_Revenue_INR", "sum"),
                    Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
                )
                .reset_index()
            )
            fig_trend = px.line(
                daily_df,
                x="Order_Date",
                y=["Realized_Revenue_INR", "Contribution_Profit_INR"],
                title="Daily Realized Revenue vs Contribution Profit",
            )
            fig_trend.update_layout(
                template="plotly_white",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                height=360,
                legend_title_text="Metric",
            )
            st.plotly_chart(fig_trend, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 3: MANAGEMENT INSIGHTS & PRIORITIES
    # ------------------------------------------------------------------
    with tab3:
        st.header("Management Insights")
        st.caption("All findings below are dynamically computed from the current filtered dataset.")

        insights = generate_management_insights(filtered_df)
        for item in insights:
            st.markdown(
                f"""
                <div class="insight-card">
                    <h4>{html.escape(item['title'])}</h4>
                    <p>{html.escape(item['detail'])}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.subheader("Prioritized Intervention Candidates")
        st.caption(
            "Segments ranked by negative or low margin combined with revenue scale — highlighting where "
            "management attention could have the largest financial leverage."
        )
        priority_rows = []
        for dim_name in ("Campaign", "Category", "Sales_Channel", "Product"):
            s_df = compute_segment_summary(filtered_df, dim_name)
            for _, row in s_df.iterrows():
                if row["Profit_Margin_Pct"] < kpis["profit_margin_realized_pct"]:
                    gap_pct = kpis["profit_margin_realized_pct"] - row["Profit_Margin_Pct"]
                    est_gap_inr = row["Realized_Revenue_INR"] * (gap_pct / 100.0)
                    priority_rows.append(
                        {
                            "Dimension": dim_name,
                            "Segment": row[dim_name],
                            "Orders": int(row["Orders"]),
                            "Realized Revenue (INR)": row["Realized_Revenue_INR"],
                            "Contribution Profit (INR)": row["Contribution_Profit_INR"],
                            "Margin (%)": row["Profit_Margin_Pct"],
                            "Avg Discount (%)": row["Avg_Discount_Pct"],
                            "Return Rate (%)": row["Return_Rate_Pct"],
                            "Profit Gap vs Avg (INR)": est_gap_inr,
                        }
                    )
        if priority_rows:
            prio_df = pd.DataFrame(priority_rows).sort_values("Profit Gap vs Avg (INR)", ascending=False).head(12)
            st.dataframe(
                prio_df.style.format(
                    {
                        "Orders": "{:,}",
                        "Realized Revenue (INR)": "{:,.0f}",
                        "Contribution Profit (INR)": "{:,.0f}",
                        "Margin (%)": "{:.2f}%",
                        "Avg Discount (%)": "{:.1f}%",
                        "Return Rate (%)": "{:.1f}%",
                        "Profit Gap vs Avg (INR)": "{:,.0f}",
                    }
                ),
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No segments fall below the overall average margin in the current selection.")

    # ------------------------------------------------------------------
    # TAB 4: WHAT-IF, SENSITIVITY & GOAL SEEKING
    # ------------------------------------------------------------------
    with tab4:
        st.subheader("What-If Scenario Simulator (Hypothetical Estimates)")
        st.info(
            "**Model Assumptions & Limitations:** Scenario outputs are deterministic estimates based on "
            "historical unit economics, not guaranteed outcomes. Interactions between discount cuts, return "
            "reductions, and cost reductions are modeled jointly without double-counting. Historical "
            "associations (such as late deliveries co-occurring with returns) are not assumed to be causal."
        )

        scope_col1, scope_col2 = st.columns(2)
        with scope_col1:
            scope_dim = st.selectbox(
                "Intervention Scope Dimension",
                ["All Filtered Orders", "Campaign", "Category", "Sales_Channel", "Product", "City"],
            )
        scope_mask = None
        if scope_dim != "All Filtered Orders":
            scope_vals = sorted(filtered_df[scope_dim].unique().tolist())
            with scope_col2:
                sel_scope_vals = st.multiselect(f"Target {scope_dim}(s)", scope_vals, default=[scope_vals[0]])
            scope_mask = filtered_df[scope_dim].isin(sel_scope_vals)

        s_c1, s_c2, s_c3 = st.columns(3)
        with s_c1:
            disc_delta = st.slider("Discount Adjustment (percentage points)", -25.0, 10.0, 0.0, 0.5)
            disc_cap = st.slider("Max Discount Cap (%)", 5.0, 100.0, 100.0, 1.0)
        with s_c2:
            ret_red = st.slider("Return Rate Reduction (% relative)", 0.0, 80.0, 0.0, 1.0)
            deliv_red = st.slider("Delivery Cost Reduction (%)", 0.0, 50.0, 0.0, 1.0)
        with s_c3:
            unit_red = st.slider("Unit Product Cost Reduction (%)", 0.0, 30.0, 0.0, 0.5)
            ret_h_red = st.slider("Return Handling Cost Reduction (%)", 0.0, 50.0, 0.0, 1.0)

        vol_elast = st.slider(
            "Assumed Volume Loss per 10pp Discount Cut (%) [0% = no demand loss]",
            0.0,
            30.0,
            0.0,
            1.0,
        )

        params = ScenarioParams(
            discount_delta_pp=disc_delta,
            discount_cap_pct=disc_cap,
            return_reduction_pct=ret_red,
            delivery_cost_reduction_pct=deliv_red,
            unit_cost_reduction_pct=unit_red,
            return_handling_reduction_pct=ret_h_red,
            volume_elasticity_pct_per_10pp=vol_elast,
        )
        sim_res = simulate_scenario(filtered_df, params, scope_mask)
        base = sim_res["baseline"]
        scen = sim_res["scenario"]
        delt = sim_res["deltas"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Scenario Realized Revenue",
            _format_inr(scen["realized_revenue"]),
            f"{delt['realized_revenue']:+,.0f} INR vs baseline",
        )
        m2.metric(
            "Scenario Contribution Profit",
            _format_inr(scen["contribution_profit"]),
            f"{delt['contribution_profit']:+,.0f} INR vs baseline",
        )
        m3.metric(
            "Scenario Profit Margin",
            f"{scen['profit_margin_realized_pct']:.2f}%",
            f"{delt['profit_margin_realized_pct']:+.2f} pp vs baseline",
        )
        m4.metric(
            "Scenario Return Rate",
            f"{scen['return_rate_pct']:.2f}%",
            f"{delt['return_rate_pct']:+.2f} pp vs baseline",
        )

        comp_rows = [
            ("Realized Revenue (INR)", base["realized_revenue"], scen["realized_revenue"], delt["realized_revenue"]),
            ("Net Sales Pre-Return (INR)", base["net_sales"], scen["net_sales"], delt["net_sales"]),
            ("Product Cost / COGS (INR)", base["product_cost"], scen["product_cost"], delt["product_cost"]),
            ("Delivery Cost (INR)", base["delivery_cost"], scen["delivery_cost"], delt["delivery_cost"]),
            ("Return Handling Cost (INR)", base["return_handling_cost"], scen["return_handling_cost"], delt["return_handling_cost"]),
            ("Contribution Profit (INR)", base["contribution_profit"], scen["contribution_profit"], delt["contribution_profit"]),
            ("Profit Margin on Realized Rev (%)", base["profit_margin_realized_pct"], scen["profit_margin_realized_pct"], delt["profit_margin_realized_pct"]),
            ("Return Rate (%)", base["return_rate_pct"], scen["return_rate_pct"], delt["return_rate_pct"]),
        ]
        comp_df = pd.DataFrame(comp_rows, columns=["Metric", "Historical Baseline", "Hypothetical Scenario", "Change"])
        st.dataframe(
            comp_df.style.format({"Historical Baseline": "{:,.2f}", "Hypothetical Scenario": "{:,.2f}", "Change": "{:+,.2f}"}),
            use_container_width=True,
            hide_index=True,
        )

        # Single-lever sensitivity chart
        st.subheader("Single-Lever Profit Sensitivity (Independent +10% / -5pp Steps)")
        sens_items = [
            ("Discount -5 pp", ScenarioParams(discount_delta_pp=-5.0, volume_elasticity_pct_per_10pp=vol_elast)),
            ("Return Rate -20%", ScenarioParams(return_reduction_pct=20.0)),
            ("Unit Cost -5%", ScenarioParams(unit_cost_reduction_pct=5.0)),
            ("Delivery Cost -15%", ScenarioParams(delivery_cost_reduction_pct=15.0)),
            ("Return Handling -25%", ScenarioParams(return_handling_reduction_pct=25.0)),
        ]
        sens_df = pd.DataFrame(
            [
                {
                    "Intervention": label,
                    "Estimated Profit Change (INR)": simulate_scenario(filtered_df, p, scope_mask)["deltas"]["contribution_profit"],
                }
                for label, p in sens_items
            ]
        ).sort_values("Estimated Profit Change (INR)", ascending=True)
        fig_sens = px.bar(
            sens_df,
            x="Estimated Profit Change (INR)",
            y="Intervention",
            orientation="h",
            title="Estimated Contribution Profit Impact by Individual Lever",
        )
        fig_sens.update_layout(
            template="plotly_white",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
        )
        st.plotly_chart(fig_sens, use_container_width=True)

        # Goal Seeking
        st.subheader("Goal-Seeking Analysis")
        st.caption(
            "Specify a target profit or profit margin and intervention limits. The solver searches for a "
            "balanced, minimal-effort combination and distinguishes proven unattainable targets from "
            "targets not reached by the search."
        )
        g1, g2 = st.columns(2)
        with g1:
            target_metric = st.selectbox(
                "Target Metric",
                ["Contribution Profit (INR)", "Profit Margin on Realized Revenue (%)"],
            )
            default_target = (
                round(base["contribution_profit"] * 1.25, -3)
                if target_metric == "Contribution Profit (INR)"
                else round(base["profit_margin_realized_pct"] + 5.0, 1)
            )
            target_val = st.number_input("Target Value", value=float(default_target), step=1.0)
        with g2:
            lim_disc = st.number_input("Max Discount Cut (pp)", min_value=0.0, max_value=50.0, value=15.0, step=1.0)
            lim_ret = st.number_input("Max Return Rate Reduction (%)", min_value=0.0, max_value=90.0, value=40.0, step=5.0)
            lim_deliv = st.number_input("Max Delivery Cost Reduction (%)", min_value=0.0, max_value=80.0, value=25.0, step=5.0)
            lim_unit = st.number_input("Max Unit Cost Reduction (%)", min_value=0.0, max_value=50.0, value=15.0, step=1.0)

        if st.button("Run Goal Seek", type="primary"):
            gs_res = solve_goal_seek(
                filtered_df,
                target_metric=target_metric,
                target_value=target_val,
                max_disc_cut_pp=lim_disc,
                max_return_red_pct=lim_ret,
                max_delivery_red_pct=lim_deliv,
                max_unit_cost_red_pct=lim_unit,
                volume_elasticity_pct_per_10pp=vol_elast,
                scope_mask=scope_mask,
            )
            st.session_state["goal_seek_result"] = gs_res

        if "goal_seek_result" in st.session_state:
            gs = st.session_state["goal_seek_result"]
            status = gs["status"]
            if status in ("found", "achieved_already"):
                st.success(gs["message"])
                p = gs["params"]
                st.write(
                    f"**Recommended Lever Mix:** Discount change `{p.discount_delta_pp:+.2f} pp` | "
                    f"Return reduction `{p.return_reduction_pct:.1f}%` | "
                    f"Delivery cost reduction `{p.delivery_cost_reduction_pct:.1f}%` | "
                    f"Unit cost reduction `{p.unit_cost_reduction_pct:.1f}%`"
                )
            elif status == "proven_unattainable":
                st.error(gs["message"])
            else:
                st.warning(gs["message"])


if __name__ == "__main__":
    main()
