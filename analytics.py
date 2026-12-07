"""Core data validation, financial reconciliation, analytics, and scenario modeling."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Order_ID",
    "Order_Date",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
)

OPTIONAL_COLUMNS: tuple[str, ...] = (
    "Order_Hour",
    "Delivery_Distance_km",
    "Return_Reason",
    "Customer_Rating",
    "Contribution_Profit_INR",
)

NUMERIC_REQUIRED_COLUMNS: tuple[str, ...] = (
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
)

CITY_ALIASES: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bengaluru": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
}


class DatasetValidationError(ValueError):
    """Raised when an uploaded CSV fails schema or content validation."""


@dataclass(frozen=True)
class DataQualityReport:
    raw_rows: int
    clean_rows: int
    dropped_rows: int
    city_aliases_standardized: int
    missing_ratings: int
    missing_ratings_pct: float
    duplicate_order_ids: int
    max_profit_reconciliation_diff: float | None
    date_min: str
    date_max: str


def _normalize_city(series: pd.Series) -> tuple[pd.Series, int]:
    stripped = series.astype(str).str.strip()
    mapped = stripped.str.lower().map(CITY_ALIASES)
    changed = int((mapped.notna() & (mapped != stripped)).sum())
    cleaned = mapped.fillna(stripped)
    return cleaned, changed


def _normalize_returned(series: pd.Series) -> pd.Series:
    norm = series.astype(str).str.strip().str.lower()
    mapping = {
        "yes": "Yes",
        "y": "Yes",
        "true": "Yes",
        "1": "Yes",
        "no": "No",
        "n": "No",
        "false": "No",
        "0": "No",
    }
    result = norm.map(mapping)
    if result.isna().any():
        bad_vals = series[result.isna()].unique()[:5].tolist()
        raise DatasetValidationError(
            f"Column 'Returned' contains unrecognized values: {bad_vals}. Expected 'Yes' or 'No'."
        )
    return result


def validate_and_clean_orders(file_bytes: bytes) -> tuple[pd.DataFrame, DataQualityReport]:
    """Parse, validate, and clean an uploaded e-commerce orders CSV in memory."""
    if not file_bytes or not file_bytes.strip():
        raise DatasetValidationError("The uploaded file is empty.")

    try:
        raw_df = pd.read_csv(io.BytesIO(file_bytes))
    except Exception as exc:
        raise DatasetValidationError(f"Could not parse CSV file: {exc}") from exc

    if raw_df.empty:
        raise DatasetValidationError("The uploaded CSV contains headers but no data rows.")

    raw_df.columns = [str(c).strip() for c in raw_df.columns]
    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw_df.columns]
    if missing_cols:
        raise DatasetValidationError(
            "Missing required column(s): " + ", ".join(missing_cols)
        )

    df = raw_df.copy()
    raw_rows = len(df)

    # Parse dates
    df["Order_Date"] = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_dates = int(df["Order_Date"].isna().sum())
    if invalid_dates == raw_rows:
        raise DatasetValidationError("Column 'Order_Date' has no valid dates.")

    # Parse required numeric columns
    for col in NUMERIC_REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ("Order_Hour", "Delivery_Distance_km", "Customer_Rating", "Contribution_Profit_INR"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with missing critical numeric or date fields
    critical_cols = ["Order_Date", *NUMERIC_REQUIRED_COLUMNS]
    valid_mask = df[critical_cols].notna().all(axis=1)
    dropped_rows = int((~valid_mask).sum())
    df = df.loc[valid_mask].copy()

    if df.empty:
        raise DatasetValidationError(
            "No valid rows remain after removing rows with missing dates or non-numeric required values."
        )

    # Standardize categorical text columns
    for col in ("Category", "Product", "Sales_Channel", "Campaign"):
        df[col] = df[col].astype("object").fillna("Unknown").astype(str).str.strip()
        df.loc[df[col] == "", col] = "Unknown"

    df["City"], city_aliases_standardized = _normalize_city(df["City"].astype("object").fillna("Unknown"))
    df["Returned"] = _normalize_returned(df["Returned"])
    df["Is_Returned"] = df["Returned"] == "Yes"

    if "Return_Reason" in df.columns:
        df["Return_Reason"] = df["Return_Reason"].astype(object)
        df.loc[~df["Is_Returned"], "Return_Reason"] = np.nan
        df.loc[df["Is_Returned"] & df["Return_Reason"].isna(), "Return_Reason"] = "Unspecified"
    else:
        df["Return_Reason"] = np.where(df["Is_Returned"], "Unspecified", np.nan)

    if "Customer_Rating" not in df.columns:
        df["Customer_Rating"] = np.nan

    duplicate_order_ids = int(df["Order_ID"].duplicated().sum())

    # Derived financial & operational columns (reconciled)
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["Product_Cost_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Realized_Revenue_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["Refunded_Sales_INR"] = np.where(df["Is_Returned"], df["Net_Sales_INR"], 0.0)
    df["Computed_Profit_INR"] = (
        df["Realized_Revenue_INR"]
        - df["Product_Cost_INR"]
        - df["Delivery_Cost_INR"]
        - df["Return_Handling_Cost_INR"]
    )

    max_diff: float | None = None
    if "Contribution_Profit_INR" in df.columns and df["Contribution_Profit_INR"].notna().all():
        max_diff = float((df["Contribution_Profit_INR"] - df["Computed_Profit_INR"]).abs().max())
        # Use Computed_Profit_INR if CSV differs negligibly, or preserve exact consistency
        df["Contribution_Profit_INR"] = df["Computed_Profit_INR"]
    else:
        df["Contribution_Profit_INR"] = df["Computed_Profit_INR"]

    df["Is_Late"] = df["Actual_Delivery_Hours"] > df["Promised_Delivery_Hours"]
    df["Delay_Hours"] = np.maximum(0.0, df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"])

    missing_ratings = int(df["Customer_Rating"].isna().sum())
    missing_ratings_pct = float(missing_ratings / len(df) * 100.0) if len(df) else 0.0

    report = DataQualityReport(
        raw_rows=raw_rows,
        clean_rows=len(df),
        dropped_rows=dropped_rows,
        city_aliases_standardized=city_aliases_standardized,
        missing_ratings=missing_ratings,
        missing_ratings_pct=missing_ratings_pct,
        duplicate_order_ids=duplicate_order_ids,
        max_profit_reconciliation_diff=max_diff,
        date_min=df["Order_Date"].min().strftime("%Y-%m-%d"),
        date_max=df["Order_Date"].max().strftime("%Y-%m-%d"),
    )
    return df, report


def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Compute reconciled financial and operational KPIs for a DataFrame."""
    n = len(df)
    if n == 0:
        return {
            "orders": 0.0,
            "units": 0.0,
            "gross_sales": 0.0,
            "discount_amount": 0.0,
            "avg_discount_pct": 0.0,
            "net_sales": 0.0,
            "refunded_sales": 0.0,
            "realized_revenue": 0.0,
            "product_cost": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "contribution_profit": 0.0,
            "profit_margin_realized_pct": 0.0,
            "profit_margin_net_pct": 0.0,
            "return_rate_pct": 0.0,
            "late_delivery_rate_pct": 0.0,
            "avg_rating": float("nan"),
            "rating_coverage_pct": 0.0,
        }

    gross_sales = float(df["Gross_Sales_INR"].sum())
    net_sales = float(df["Net_Sales_INR"].sum())
    discount_amount = float(df["Discount_Amount_INR"].sum())
    refunded_sales = float(df["Refunded_Sales_INR"].sum())
    realized_revenue = float(df["Realized_Revenue_INR"].sum())
    product_cost = float(df["Product_Cost_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    profit = float(df["Contribution_Profit_INR"].sum())

    margin_realized = (profit / realized_revenue * 100.0) if realized_revenue > 0 else 0.0
    margin_net = (profit / net_sales * 100.0) if net_sales > 0 else 0.0

    return {
        "orders": float(n),
        "units": float(df["Units"].sum()),
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "avg_discount_pct": float(df["Discount_Pct"].mean()),
        "net_sales": net_sales,
        "refunded_sales": refunded_sales,
        "realized_revenue": realized_revenue,
        "product_cost": product_cost,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "contribution_profit": profit,
        "profit_margin_realized_pct": margin_realized,
        "profit_margin_net_pct": margin_net,
        "return_rate_pct": float(df["Is_Returned"].mean() * 100.0),
        "late_delivery_rate_pct": float(df["Is_Late"].mean() * 100.0),
        "avg_rating": float(df["Customer_Rating"].mean()) if df["Customer_Rating"].notna().any() else float("nan"),
        "rating_coverage_pct": float(df["Customer_Rating"].notna().mean() * 100.0),
    }


def compute_reconciliation_table(kpis: dict[str, float]) -> pd.DataFrame:
    """Return a step-by-step financial reconciliation table from Gross Sales to Contribution Profit."""
    rows = [
        ("Gross Sales (Units x List Price)", kpis["gross_sales"]),
        ("(-) Discounts Given", -kpis["discount_amount"]),
        ("(=) Net Sales (Pre-Return)", kpis["net_sales"]),
        ("(-) Refunded Sales (Returned Orders)", -kpis["refunded_sales"]),
        ("(=) Realized Revenue (Post-Return)", kpis["realized_revenue"]),
        ("(-) Product Cost / COGS (Units x Unit Cost)", -kpis["product_cost"]),
        ("(-) Delivery Cost", -kpis["delivery_cost"]),
        ("(-) Return Handling Cost", -kpis["return_handling_cost"]),
        ("(=) Contribution Profit", kpis["contribution_profit"]),
    ]
    rev = kpis["realized_revenue"]
    df_rec = pd.DataFrame(rows, columns=["Line Item", "Amount (INR)"])
    df_rec["% of Realized Revenue"] = np.where(rev > 0, df_rec["Amount (INR)"] / rev * 100.0, 0.0)
    return df_rec


def compute_segment_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate financial and operational metrics by a categorical dimension."""
    if df.empty:
        return pd.DataFrame()
    g = (
        df.groupby(group_col, dropna=False)
        .agg(
            Orders=("Order_ID", "count"),
            Net_Sales_INR=("Net_Sales_INR", "sum"),
            Realized_Revenue_INR=("Realized_Revenue_INR", "sum"),
            Contribution_Profit_INR=("Contribution_Profit_INR", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Return_Rate_Pct=("Is_Returned", lambda s: float(s.mean() * 100.0)),
            Late_Delivery_Pct=("Is_Late", lambda s: float(s.mean() * 100.0)),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )
    g["Profit_Margin_Pct"] = np.where(
        g["Realized_Revenue_INR"] > 0,
        g["Contribution_Profit_INR"] / g["Realized_Revenue_INR"] * 100.0,
        0.0,
    )
    return g.sort_values("Contribution_Profit_INR", ascending=False).reset_index(drop=True)


def generate_management_insights(df: pd.DataFrame) -> list[dict[str, str]]:
    """Compute data-driven managerial insights without hard-coding any entities or values."""
    if df.empty:
        return [{"title": "No Data", "detail": "No orders match the current filter selection."}]

    kpis = compute_kpis(df)
    insights: list[dict[str, str]] = []

    # 1. Return drag on profitability
    ret_df = df[df["Is_Returned"]]
    non_ret_df = df[~df["Is_Returned"]]
    if not ret_df.empty:
        ret_loss = float(ret_df["Contribution_Profit_INR"].sum())
        non_ret_profit = float(non_ret_df["Contribution_Profit_INR"].sum())
        avg_ret_loss = float(ret_df["Contribution_Profit_INR"].mean())
        top_reason = ret_df["Return_Reason"].value_counts().idxmax()
        top_reason_pct = float(ret_df["Return_Reason"].value_counts().iloc[0] / len(ret_df) * 100.0)
        insights.append(
            {
                "title": "Return Losses Are a Major Profit Drag",
                "detail": (
                    f"{len(ret_df):,} returned orders ({kpis['return_rate_pct']:.1f}% of orders) generated "
                    f"INR {ret_loss:,.0f} in contribution profit (avg INR {avg_ret_loss:,.0f}/order), "
                    f"compared to INR {non_ret_profit:,.0f} from non-returned orders. "
                    f"The most frequent return reason is '{top_reason}' ({top_reason_pct:.1f}% of returns)."
                ),
            }
        )

    # 2. Campaign profitability & discounting
    camp_df = compute_segment_summary(df, "Campaign")
    if len(camp_df) > 1:
        worst_camp = camp_df.iloc[-1]
        best_camp = camp_df.iloc[0]
        loss_camps = camp_df[camp_df["Contribution_Profit_INR"] < 0]
        if not loss_camps.empty:
            names = ", ".join(loss_camps["Campaign"].tolist())
            insights.append(
                {
                    "title": "Loss-Making Promotional Campaigns",
                    "detail": (
                        f"Campaign(s) with negative contribution profit: {names}. "
                        f"Lowest performer is '{worst_camp['Campaign']}' with INR {worst_camp['Contribution_Profit_INR']:,.0f} "
                        f"profit ({worst_camp['Profit_Margin_Pct']:.1f}% margin, {worst_camp['Avg_Discount_Pct']:.1f}% avg discount, "
                        f"{worst_camp['Return_Rate_Pct']:.1f}% return rate), versus '{best_camp['Campaign']}' at "
                        f"INR {best_camp['Contribution_Profit_INR']:,.0f} ({best_camp['Profit_Margin_Pct']:.1f}% margin)."
                    ),
                }
            )
        else:
            insights.append(
                {
                    "title": "Campaign Margin Spread",
                    "detail": (
                        f"'{best_camp['Campaign']}' leads at INR {best_camp['Contribution_Profit_INR']:,.0f} "
                        f"({best_camp['Profit_Margin_Pct']:.1f}% margin), while '{worst_camp['Campaign']}' trails at "
                        f"INR {worst_camp['Contribution_Profit_INR']:,.0f} ({worst_camp['Profit_Margin_Pct']:.1f}% margin, "
                        f"{worst_camp['Avg_Discount_Pct']:.1f}% avg discount)."
                    ),
                }
            )

    # 3. Category & product extremes
    cat_df = compute_segment_summary(df, "Category")
    if len(cat_df) > 1:
        high_ret_cat = cat_df.sort_values("Return_Rate_Pct", ascending=False).iloc[0]
        best_margin_cat = cat_df.sort_values("Profit_Margin_Pct", ascending=False).iloc[0]
        insights.append(
            {
                "title": "Category Margin & Return Divergence",
                "detail": (
                    f"'{high_ret_cat['Category']}' has the highest return rate at {high_ret_cat['Return_Rate_Pct']:.1f}% "
                    f"(margin {high_ret_cat['Profit_Margin_Pct']:.1f}%), whereas '{best_margin_cat['Category']}' achieves "
                    f"a {best_margin_cat['Profit_Margin_Pct']:.1f}% margin with {best_margin_cat['Return_Rate_Pct']:.1f}% returns."
                ),
            }
        )

    # 4. Channel performance
    chan_df = compute_segment_summary(df, "Sales_Channel")
    if len(chan_df) > 1:
        low_chan = chan_df.sort_values("Profit_Margin_Pct", ascending=True).iloc[0]
        high_chan = chan_df.sort_values("Profit_Margin_Pct", ascending=False).iloc[0]
        insights.append(
            {
                "title": "Sales Channel Margin Gap",
                "detail": (
                    f"'{low_chan['Sales_Channel']}' has the lowest profit margin ({low_chan['Profit_Margin_Pct']:.1f}%, "
                    f"return rate {low_chan['Return_Rate_Pct']:.1f}%) compared to '{high_chan['Sales_Channel']}' "
                    f"({high_chan['Profit_Margin_Pct']:.1f}% margin, {high_chan['Return_Rate_Pct']:.1f}% return rate)."
                ),
            }
        )

    # 5. Delivery performance association (explicitly non-causal)
    late_df = df[df["Is_Late"]]
    ontime_df = df[~df["Is_Late"]]
    if not late_df.empty and not ontime_df.empty:
        late_ret = float(late_df["Is_Returned"].mean() * 100.0)
        ontime_ret = float(ontime_df["Is_Returned"].mean() * 100.0)
        late_rat = float(late_df["Customer_Rating"].mean()) if late_df["Customer_Rating"].notna().any() else float("nan")
        ontime_rat = float(ontime_df["Customer_Rating"].mean()) if ontime_df["Customer_Rating"].notna().any() else float("nan")
        rating_note = (
            f" and lower average customer rating ({late_rat:.2f} vs {ontime_rat:.2f})"
            if not (np.isnan(late_rat) or np.isnan(ontime_rat))
            else ""
        )
        insights.append(
            {
                "title": "Late Deliveries Co-occur With Higher Returns",
                "detail": (
                    f"{kpis['late_delivery_rate_pct']:.1f}% of orders arrived after promised delivery hours. "
                    f"Observed late orders show a {late_ret:.1f}% return rate vs {ontime_ret:.1f}% for on-time orders"
                    f"{rating_note} (observed association, not proven causation)."
                ),
            }
        )

    return insights


@dataclass(frozen=True)
class ScenarioParams:
    discount_delta_pp: float = 0.0
    discount_cap_pct: float = 100.0
    return_reduction_pct: float = 0.0
    delivery_cost_reduction_pct: float = 0.0
    unit_cost_reduction_pct: float = 0.0
    return_handling_reduction_pct: float = 0.0
    volume_elasticity_pct_per_10pp: float = 0.0


def simulate_scenario(
    df: pd.DataFrame,
    params: ScenarioParams,
    scope_mask: pd.Series | None = None,
) -> dict[str, Any]:
    """
    Simulate what-if operational and pricing interventions without double-counting.

    When all parameters are at their neutral defaults (0 changes, cap=100%),
    this reproduces the exact baseline KPIs.
    """
    if df.empty:
        base = compute_kpis(df)
        return {"baseline": base, "scenario": base, "deltas": {k: 0.0 for k in base}}

    baseline = compute_kpis(df)

    if scope_mask is None:
        in_scope = np.ones(len(df), dtype=bool)
    else:
        in_scope = scope_mask.to_numpy(dtype=bool)

    old_disc = df["Discount_Pct"].to_numpy(dtype=float)
    old_net = df["Net_Sales_INR"].to_numpy(dtype=float)
    gross = df["Gross_Sales_INR"].to_numpy(dtype=float)
    prod_cost = df["Product_Cost_INR"].to_numpy(dtype=float)
    deliv_cost = df["Delivery_Cost_INR"].to_numpy(dtype=float)
    ret_handle = df["Return_Handling_Cost_INR"].to_numpy(dtype=float)
    is_ret = df["Is_Returned"].to_numpy(dtype=bool)

    # 1. Discount adjustment + cap (clamped to [0, 100])
    target_disc = np.clip(old_disc + params.discount_delta_pp, 0.0, 100.0)
    target_disc = np.minimum(target_disc, params.discount_cap_pct)
    new_disc = np.where(in_scope, target_disc, old_disc)

    # Preserve exact Net_Sales_INR when discount is unchanged
    unchanged_disc = np.isclose(new_disc, old_disc, atol=1e-12)
    denom = 1.0 - old_disc / 100.0
    safe_ratio = np.where(denom > 1e-9, (1.0 - new_disc / 100.0) / denom, 0.0)
    scaled_net = np.where(denom > 1e-9, old_net * safe_ratio, gross * (1.0 - new_disc / 100.0))
    new_net = np.where(unchanged_disc, old_net, scaled_net)

    # 2. Optional demand/volume multiplier if discounts are reduced
    # e.g. if discount drops by 10pp and elasticity is 5%, volume drops by 5% -> 0.95
    disc_reduction_pp = np.maximum(0.0, old_disc - new_disc)
    vol_factor = np.where(
        in_scope & (params.volume_elasticity_pct_per_10pp > 0),
        np.maximum(0.0, 1.0 - (disc_reduction_pp / 10.0) * (params.volume_elasticity_pct_per_10pp / 100.0)),
        1.0,
    )

    # 3. Return rate reduction (expected-value conversion of returned -> kept)
    r = np.where(in_scope, params.return_reduction_pct / 100.0, 0.0)
    effective_ret_prob = np.where(is_ret, 1.0 - r, 0.0)
    effective_kept_prob = 1.0 - effective_ret_prob

    # 4. Cost reductions
    c_red = np.where(in_scope, params.unit_cost_reduction_pct / 100.0, 0.0)
    d_red = np.where(in_scope, params.delivery_cost_reduction_pct / 100.0, 0.0)
    h_red = np.where(in_scope, params.return_handling_reduction_pct / 100.0, 0.0)

    new_prod_cost = prod_cost * (1.0 - c_red) * vol_factor
    new_deliv_cost = deliv_cost * (1.0 - d_red) * vol_factor
    # Interaction: return handling only applies to remaining returns (1 - r)
    new_ret_handle = ret_handle * (1.0 - r) * (1.0 - h_red) * vol_factor

    new_realized_rev = new_net * effective_kept_prob * vol_factor
    new_net_sales = new_net * vol_factor
    new_refunded_sales = new_net * effective_ret_prob * vol_factor
    new_gross_sales = gross * vol_factor
    new_profit = new_realized_rev - new_prod_cost - new_deliv_cost - new_ret_handle

    s_orders = float(vol_factor.sum())
    s_units = float((df["Units"].to_numpy(dtype=float) * vol_factor).sum())
    s_gross = float(new_gross_sales.sum())
    s_net = float(new_net_sales.sum())
    s_realized = float(new_realized_rev.sum())
    s_refunded = float(new_refunded_sales.sum())
    s_disc_amt = s_gross - s_net
    s_prod = float(new_prod_cost.sum())
    s_deliv = float(new_deliv_cost.sum())
    s_ret_h = float(new_ret_handle.sum())
    s_profit = float(new_profit.sum())

    s_margin_realized = (s_profit / s_realized * 100.0) if s_realized > 0 else 0.0
    s_margin_net = (s_profit / s_net * 100.0) if s_net > 0 else 0.0
    s_ret_rate = float((effective_ret_prob * vol_factor).sum() / s_orders * 100.0) if s_orders > 0 else 0.0
    s_avg_disc = float((new_disc * vol_factor).sum() / s_orders) if s_orders > 0 else 0.0

    scenario = {
        "orders": s_orders,
        "units": s_units,
        "gross_sales": s_gross,
        "discount_amount": s_disc_amt,
        "avg_discount_pct": s_avg_disc,
        "net_sales": s_net,
        "refunded_sales": s_refunded,
        "realized_revenue": s_realized,
        "product_cost": s_prod,
        "delivery_cost": s_deliv,
        "return_handling_cost": s_ret_h,
        "contribution_profit": s_profit,
        "profit_margin_realized_pct": s_margin_realized,
        "profit_margin_net_pct": s_margin_net,
        "return_rate_pct": s_ret_rate,
        "late_delivery_rate_pct": baseline["late_delivery_rate_pct"],
        "avg_rating": baseline["avg_rating"],
        "rating_coverage_pct": baseline["rating_coverage_pct"],
    }

    deltas = {
        k: (scenario[k] - baseline[k]) if not (np.isnan(scenario[k]) or np.isnan(baseline[k])) else float("nan")
        for k in baseline
    }
    return {"baseline": baseline, "scenario": scenario, "deltas": deltas}


def solve_goal_seek(
    df: pd.DataFrame,
    target_metric: str,
    target_value: float,
    max_disc_cut_pp: float = 20.0,
    max_return_red_pct: float = 50.0,
    max_delivery_red_pct: float = 30.0,
    max_unit_cost_red_pct: float = 20.0,
    volume_elasticity_pct_per_10pp: float = 0.0,
    scope_mask: pd.Series | None = None,
) -> dict[str, Any]:
    """
    Find a minimal-effort feasible intervention within the specified bounds.

    Distinguishes:
    - 'achieved_already': baseline already meets or exceeds target
    - 'found': feasible solution found
    - 'proven_unattainable': mathematically impossible within bounds (when monotonic)
    - 'not_found': search did not find a solution (e.g. non-monotonic elasticity case)
    """
    if df.empty:
        return {"status": "not_found", "message": "No rows in current selection.", "params": None, "result": None}

    metric_key = "contribution_profit" if target_metric == "Contribution Profit (INR)" else "profit_margin_realized_pct"
    base_res = simulate_scenario(df, ScenarioParams(volume_elasticity_pct_per_10pp=volume_elasticity_pct_per_10pp), scope_mask)
    base_val = base_res["baseline"][metric_key]

    if base_val >= target_value - 1e-9:
        return {
            "status": "achieved_already",
            "message": f"Current baseline ({base_val:,.2f}) already meets the target ({target_value:,.2f}).",
            "params": ScenarioParams(volume_elasticity_pct_per_10pp=volume_elasticity_pct_per_10pp),
            "result": base_res,
        }

    # Check upper-bound corner
    upper_params = ScenarioParams(
        discount_delta_pp=-max_disc_cut_pp,
        return_reduction_pct=max_return_red_pct,
        delivery_cost_reduction_pct=max_delivery_red_pct,
        unit_cost_reduction_pct=max_unit_cost_red_pct,
        volume_elasticity_pct_per_10pp=volume_elasticity_pct_per_10pp,
    )
    upper_res = simulate_scenario(df, upper_params, scope_mask)
    upper_val = upper_res["scenario"][metric_key]

    if volume_elasticity_pct_per_10pp == 0.0 and upper_val < target_value - 1e-6:
        # With zero volume elasticity, profit is strictly non-decreasing in all 4 levers.
        # For margin, check max_profit / min_realized_revenue (at 0% return cut & 0 disc cut) as strict upper bound.
        if metric_key == "contribution_profit":
            return {
                "status": "proven_unattainable",
                "message": (
                    f"Proven unattainable within limits: maximum possible {target_metric} is "
                    f"INR {upper_val:,.0f}, below target INR {target_value:,.0f}."
                ),
                "params": upper_params,
                "result": upper_res,
            }
        else:
            # Strict upper bound for margin: max_profit / min_realized_revenue
            min_rev = base_res["baseline"]["realized_revenue"]
            max_prof = upper_res["scenario"]["contribution_profit"]
            strict_upper_margin = (max_prof / min_rev * 100.0) if min_rev > 0 else 0.0
            if strict_upper_margin < target_value - 1e-6:
                return {
                    "status": "proven_unattainable",
                    "message": (
                        f"Proven unattainable within limits: even combining maximum profit (INR {max_prof:,.0f}) "
                        f"with minimum revenue (INR {min_rev:,.0f}) yields at most {strict_upper_margin:.2f}%, "
                        f"below target {target_value:.2f}%."
                    ),
                    "params": upper_params,
                    "result": upper_res,
                }
            return {
                "status": "not_found",
                "message": (
                    f"Search did not find a solution reaching {target_value:.2f}% "
                    f"(maximum-effort corner achieved {upper_val:.2f}%)."
                ),
                "params": upper_params,
                "result": upper_res,
            }

    # If upper corner reaches target, bisect along the proportional ray t in [0, 1]
    # and then refine each lever via coordinate descent to minimize normalized effort.
    if upper_val >= target_value - 1e-6:
        lo, hi = 0.0, 1.0
        for _ in range(28):
            mid = 0.5 * (lo + hi)
            p_mid = ScenarioParams(
                discount_delta_pp=-mid * max_disc_cut_pp,
                return_reduction_pct=mid * max_return_red_pct,
                delivery_cost_reduction_pct=mid * max_delivery_red_pct,
                unit_cost_reduction_pct=mid * max_unit_cost_red_pct,
                volume_elasticity_pct_per_10pp=volume_elasticity_pct_per_10pp,
            )
            if simulate_scenario(df, p_mid, scope_mask)["scenario"][metric_key] >= target_value:
                hi = mid
            else:
                lo = mid

        best_vec = np.array([hi, hi, hi, hi], dtype=float)
        # Coordinate refinement to reduce unnecessary levers
        for step in (0.1, 0.03, 0.01):
            for idx in range(4):
                while best_vec[idx] - step >= 0.0:
                    cand = best_vec.copy()
                    cand[idx] -= step
                    p_cand = ScenarioParams(
                        discount_delta_pp=-cand[0] * max_disc_cut_pp,
                        return_reduction_pct=cand[1] * max_return_red_pct,
                        delivery_cost_reduction_pct=cand[2] * max_delivery_red_pct,
                        unit_cost_reduction_pct=cand[3] * max_unit_cost_red_pct,
                        volume_elasticity_pct_per_10pp=volume_elasticity_pct_per_10pp,
                    )
                    if simulate_scenario(df, p_cand, scope_mask)["scenario"][metric_key] >= target_value:
                        best_vec = cand
                    else:
                        break

        def _ceil2(x: float, limit: float) -> float:
            return min(limit, float(np.ceil(x * 100.0) / 100.0))

        final_params = ScenarioParams(
            discount_delta_pp=-_ceil2(float(best_vec[0] * max_disc_cut_pp), max_disc_cut_pp),
            return_reduction_pct=_ceil2(float(best_vec[1] * max_return_red_pct), max_return_red_pct),
            delivery_cost_reduction_pct=_ceil2(float(best_vec[2] * max_delivery_red_pct), max_delivery_red_pct),
            unit_cost_reduction_pct=_ceil2(float(best_vec[3] * max_unit_cost_red_pct), max_unit_cost_red_pct),
            volume_elasticity_pct_per_10pp=volume_elasticity_pct_per_10pp,
        )
        final_res = simulate_scenario(df, final_params, scope_mask)
        return {
            "status": "found",
            "message": f"Feasible balanced intervention found reaching {final_res['scenario'][metric_key]:,.2f}.",
            "params": final_params,
            "result": final_res,
        }

    # If volume elasticity > 0 and upper corner didn't reach target, search a coarse grid
    best_found: tuple[float, ScenarioParams, dict[str, Any]] | None = None
    grid_vals = (0.0, 0.25, 0.5, 0.75, 1.0)
    for d_f in grid_vals:
        for r_f in grid_vals:
            for dl_f in (0.0, 0.5, 1.0):
                for c_f in (0.0, 0.5, 1.0):
                    p = ScenarioParams(
                        discount_delta_pp=-d_f * max_disc_cut_pp,
                        return_reduction_pct=r_f * max_return_red_pct,
                        delivery_cost_reduction_pct=dl_f * max_delivery_red_pct,
                        unit_cost_reduction_pct=c_f * max_unit_cost_red_pct,
                        volume_elasticity_pct_per_10pp=volume_elasticity_pct_per_10pp,
                    )
                    res = simulate_scenario(df, p, scope_mask)
                    if res["scenario"][metric_key] >= target_value:
                        effort = d_f**2 + r_f**2 + dl_f**2 + c_f**2
                        if best_found is None or effort < best_found[0]:
                            best_found = (effort, p, res)

    if best_found is not None:
        return {
            "status": "found",
            "message": f"Feasible intervention found reaching {best_found[2]['scenario'][metric_key]:,.2f}.",
            "params": best_found[1],
            "result": best_found[2],
        }

    return {
        "status": "not_found",
        "message": (
            f"The search did not find a solution reaching {target_value:,.2f} within the current "
            f"intervention limits and volume-elasticity assumption (max observed in search: {upper_val:,.2f})."
        ),
        "params": upper_params,
        "result": upper_res,
    }
