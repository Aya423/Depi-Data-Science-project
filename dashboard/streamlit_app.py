from pathlib import Path
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

pio.templates.default = "plotly_white"

st.set_page_config(
    page_title="Rossmann Retail Sales Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Force Light Executive Theme matching dashboard/assets/style.css
st.markdown(
    """
    <style>
    * { box-sizing: border-box; }
    .stApp {
        font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, sans-serif;
        background-color: #f4f6f9 !important;
        color: #1e293b !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        height: 2.5rem !important;
    }
    .block-container {
        max-width: 1440px;
        padding-top: 3rem !important;
        padding-bottom: 2rem;
    }
    /* Header matching .header-bar */
    .header-bar {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        color: #ffffff;
        padding: 24px 32px;
        border-radius: 12px;
        margin-top: 8px;
        margin-bottom: 20px;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.12);
    }
    .header-title {
        font-size: 1.75rem;
        font-weight: 700;
        margin-bottom: 4px;
        color: #ffffff;
    }
    .header-subtitle {
        font-size: 0.95rem;
        color: #cbd5e1;
        margin: 0;
    }
    /* White Card Containers matching .card and .filter-bar */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #ffffff !important;
        border-radius: 10px !important;
        border: 1px solid #e2e8f0 !important;
        padding: 16px 20px !important;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05) !important;
        margin-bottom: 16px;
    }
    /* KPI Cards matching .kpi-card */
    div[data-testid="stMetric"] {
        background-color: #ffffff !important;
        padding: 20px 24px;
        border-radius: 10px;
        border-left: 4px solid #1e3a8a;
        box-shadow: 0 2px 6px rgba(0, 0, 0, 0.05);
    }
    div[data-testid="stMetric"] label {
        font-size: 0.85rem !important;
        color: #64748b !important;
        font-weight: 600 !important;
        text-transform: uppercase;
    }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        font-size: 1.65rem !important;
        color: #0f172a !important;
        font-weight: 700 !important;
    }
    /* Filter Labels */
    .stDateInput label, .stMultiSelect label, .stSelectbox label {
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        color: #475569 !important;
        text-transform: uppercase;
        letter-spacing: 0.03em;
    }
    /* Tabs matching .custom-tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 6px;
        margin-bottom: 16px;
        border-bottom: 1px solid #cbd5e1;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #e2e8f0 !important;
        color: #334155 !important;
        border-radius: 8px 8px 0 0 !important;
        padding: 12px 20px !important;
        font-weight: 600 !important;
    }
    .stTabs [data-baseweb="tab"] p {
        color: #334155 !important;
        font-weight: 600 !important;
    }
    .stTabs [aria-selected="true"] {
        background-color: #ffffff !important;
        border-top: 3px solid #1e3a8a !important;
    }
    .stTabs [aria-selected="true"] p {
        color: #1e3a8a !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

CACHE_PATH = Path(__file__).resolve().parent / "dashboard_cache.pkl"

if not CACHE_PATH.exists():
    st.error(f"Cache file not found at: {CACHE_PATH}")
    st.info("Please run 'python dashboard/build_cache.py' first to generate the dashboard cache.")
    st.stop()


@st.cache_resource
def load_cache():
    return joblib.load(CACHE_PATH)


cache = load_cache()
daily_sales = cache["daily_sales"]
monthly_sales = cache["monthly_sales"]
store_summary = cache["store_summary"]
promo_stats = cache["promo_stats"]
dow_stats = cache["dow_stats"]
heatmap_stats = cache["heatmap_stats"]
holiday_stats = cache["holiday_stats"]
val_predictions = cache.get("val_predictions", pd.DataFrame())
test_predictions = cache.get("test_predictions", pd.DataFrame())
feature_importance = cache.get("feature_importance", pd.DataFrame())
benchmark_df = cache.get("benchmark_df", pd.DataFrame())
val_rmspe = cache.get("val_rmspe", None)

min_date = daily_sales["Date"].min().date()
max_date = daily_sales["Date"].max().date()
store_types = sorted(daily_sales["StoreType"].dropna().unique().tolist())
assortments = sorted(daily_sales["Assortment"].dropna().unique().tolist())
store_ids = sorted(store_summary["Store"].unique().tolist())


def style_light_fig(fig):
    fig.update_layout(
        template="plotly_white",
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font=dict(color="#1e293b", family="Segoe UI, sans-serif"),
        title_font=dict(color="#0f172a", size=16),
    )
    return fig


# Header
st.markdown(
    """
    <div class="header-bar">
        <div class="header-title">Rossmann Retail Sales Intelligence</div>
        <p class="header-subtitle">Executive Analytics, Store Performance & Demand Forecasting</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Global Filter Bar inside white card
with st.container(border=True):
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        date_range = st.date_input("Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    with f2:
        selected_types = st.multiselect(
            "Store Type",
            options=store_types,
            default=store_types,
            format_func=lambda t: f"Type {t.upper()}",
        )
    with f3:
        selected_assortments = st.multiselect(
            "Assortment",
            options=assortments,
            default=assortments,
            format_func=lambda a: f"Level {a.upper()}",
        )
    with f4:
        promo_val = st.selectbox(
            "Promo Status",
            options=["all", 1, 0],
            format_func=lambda x: "All Days" if x == "all" else ("Promo Active (1)" if x == 1 else "No Promo (0)"),
        )

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date, end_date = min_date, max_date

dff = daily_sales[
    (daily_sales["Date"] >= pd.to_datetime(start_date))
    & (daily_sales["Date"] <= pd.to_datetime(end_date))
]
if selected_types:
    dff = dff[dff["StoreType"].isin(selected_types)]
if selected_assortments:
    dff = dff[dff["Assortment"].isin(selected_assortments)]
if promo_val != "all":
    dff = dff[dff["Promo"] == int(promo_val)]

# Tabs Navigation
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Overview",
        "2. Stores Analysis",
        "3. Promo & Seasonality",
        "4. Demand Forecast",
        "5. Model Performance",
    ]
)

# TAB 1: OVERVIEW
with tab1:
    total_rev = dff["TotalSales"].sum()
    total_cust = dff["TotalCustomers"].sum()
    avg_basket = total_rev / total_cust if total_cust > 0 else 0
    avg_daily = dff.groupby("Date")["TotalSales"].sum().mean() if not dff.empty else 0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Revenue", f"€{total_rev:,.0f}")
    k2.metric("Total Customers", f"{total_cust:,.0f}")
    k3.metric("Avg Basket Size", f"€{avg_basket:,.2f}")
    k4.metric("Avg Daily Network Sales", f"€{avg_daily:,.0f}")

    c_left, c_right = st.columns([2, 1])
    with c_left:
        with st.container(border=True):
            trend_df = dff.groupby("Date", as_index=False)["TotalSales"].sum()
            fig_daily = px.line(trend_df, x="Date", y="TotalSales", title="Daily Network Revenue Trend")
            fig_daily.update_traces(line_color="#1f77b4")
            st.plotly_chart(style_light_fig(fig_daily), width="stretch")

    with c_right:
        with st.container(border=True):
            type_share = dff.groupby("StoreType", as_index=False)["TotalSales"].sum()
            fig_pie = px.pie(type_share, names="StoreType", values="TotalSales", title="Revenue Share by Store Type", hole=0.45)
            st.plotly_chart(style_light_fig(fig_pie), width="stretch")

    with st.container(border=True):
        m_df = monthly_sales[monthly_sales["StoreType"].isin(selected_types or store_types)]
        fig_monthly = px.bar(m_df, x="YearMonth", y="TotalSales", color="StoreType", title="Monthly Revenue Breakdown by Store Type")
        st.plotly_chart(style_light_fig(fig_monthly), width="stretch")

# TAB 2: STORES
with tab2:
    s_df = store_summary.copy()
    if selected_types:
        s_df = s_df[s_df["StoreType"].isin(selected_types)]
    if selected_assortments:
        s_df = s_df[s_df["Assortment"].isin(selected_assortments)]

    top10 = s_df.nlargest(10, "AvgDailySales").sort_values("AvgDailySales")
    bot10 = s_df.nsmallest(10, "AvgDailySales").sort_values("AvgDailySales", ascending=False)

    g1, g2 = st.columns(2)
    with g1:
        with st.container(border=True):
            fig_top = px.bar(top10, x="AvgDailySales", y=top10["Store"].astype(str), orientation="h", color="StoreType", title="Top 10 Stores (Avg Daily Sales)", labels={"y": "Store ID"})
            st.plotly_chart(style_light_fig(fig_top), width="stretch")

    with g2:
        with st.container(border=True):
            fig_bot = px.bar(bot10, x="AvgDailySales", y=bot10["Store"].astype(str), orientation="h", color="StoreType", title="Bottom 10 Stores (Avg Daily Sales)", labels={"y": "Store ID"})
            st.plotly_chart(style_light_fig(fig_bot), width="stretch")

    with st.container(border=True):
        fig_scatter = px.scatter(
            s_df.dropna(subset=["CompetitionDistance"]),
            x="CompetitionDistance",
            y="AvgDailySales",
            color="StoreType",
            size="AvgDailyCustomers",
            hover_data=["Store", "Assortment"],
            title="Avg Daily Sales vs. Competition Distance",
        )
        st.plotly_chart(style_light_fig(fig_scatter), width="stretch")

    with st.container(border=True):
        st.markdown("#### Store Performance Directory")
        st.dataframe(s_df.round(2), width="stretch", hide_index=True)

# TAB 3: PROMO & SEASONALITY
with tab3:
    p_df = promo_stats[promo_stats["StoreType"].isin(selected_types or store_types)].copy()
    p_df["PromoLabel"] = p_df["Promo"].map({0: "No Promo", 1: "Promo Active"})

    dow_map = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
    d_df = dow_stats.copy()
    d_df["DayName"] = d_df["DayOfWeek"].map(dow_map)
    d_df["PromoLabel"] = d_df["Promo"].map({0: "No Promo", 1: "Promo Active"})

    p1, p2 = st.columns(2)
    with p1:
        with st.container(border=True):
            fig_promo = px.bar(p_df, x="StoreType", y="AvgSales", color="PromoLabel", barmode="group", title="Promotional Lift by Store Type (Avg Daily Sales)")
            st.plotly_chart(style_light_fig(fig_promo), width="stretch")

    with p2:
        with st.container(border=True):
            fig_dow = px.bar(d_df, x="DayName", y="AvgSales", color="PromoLabel", barmode="group", title="Average Sales by Day of Week & Promo")
            st.plotly_chart(style_light_fig(fig_dow), width="stretch")

    p3, p4 = st.columns(2)
    with p3:
        with st.container(border=True):
            hm_pivot = heatmap_stats.pivot(index="Month", columns="DayOfWeek", values="AvgSales")
            hm_pivot.columns = [dow_map.get(c, c) for c in hm_pivot.columns]
            fig_hm = px.imshow(hm_pivot, labels=dict(x="Day of Week", y="Month", color="Avg Sales"), title="Seasonality Heatmap (Month vs. Day of Week)", color_continuous_scale="Blues", aspect="auto")
            st.plotly_chart(style_light_fig(fig_hm), width="stretch")

    with p4:
        with st.container(border=True):
            fig_hol = px.bar(holiday_stats, x="StateHolidayClean", y="AvgSales", color="StateHolidayClean", title="Average Sales on Open Holiday Days")
            st.plotly_chart(style_light_fig(fig_hol), width="stretch")

# TAB 4: FORECAST
with tab4:
    if val_predictions.empty:
        with st.container(border=True):
            st.markdown("#### No Model Forecasts Available")
            st.write("Ensure 'models/best_model.pkl' exists and re-run 'python dashboard/build_cache.py'.")
    else:
        with st.container(border=True):
            selected_store = st.selectbox(
                "Select Store (or leave blank for Network Total):",
                options=[None] + store_ids,
                format_func=lambda s: "Network-Wide Aggregate" if s is None else f"Store #{s}",
            )

        vdf = val_predictions.copy()
        title_suffix = "Network-Wide Total"
        if selected_store is not None:
            vdf = vdf[vdf["Store"] == selected_store]
            title_suffix = f"Store #{selected_store}"

        agg_val = vdf.groupby("Date", as_index=False)[["Sales", "PredictedSales", "Residual"]].sum()

        with st.container(border=True):
            fig_comp = go.Figure()
            fig_comp.add_trace(go.Scatter(x=agg_val["Date"], y=agg_val["Sales"], mode="lines", name="Actual Sales", line=dict(color="#1f77b4", width=2)))
            fig_comp.add_trace(go.Scatter(x=agg_val["Date"], y=agg_val["PredictedSales"], mode="lines", name="Predicted Sales", line=dict(color="#ff7f0e", width=2, dash="dash")))
            fig_comp.update_layout(title=f"Validation: Actual vs. Predicted Sales ({title_suffix})", hovermode="x unified")
            st.plotly_chart(style_light_fig(fig_comp), width="stretch")

        if not test_predictions.empty:
            with st.container(border=True):
                tdf = test_predictions.copy()
                if selected_store is not None:
                    tdf = tdf[tdf["Store"] == selected_store]
                agg_test = tdf.groupby("Date", as_index=False)["PredictedSales"].sum()
                fig_future = px.line(agg_test, x="Date", y="PredictedSales", title=f"Future Demand Forecast ({title_suffix})")
                fig_future.update_traces(line_color="#2ca02c")
                st.plotly_chart(style_light_fig(fig_future), width="stretch")

        with st.container(border=True):
            fig_res = px.histogram(vdf[vdf["Open"] == 1], x="Residual", nbins=50, title=f"Prediction Residuals Distribution ({title_suffix})")
            st.plotly_chart(style_light_fig(fig_res), width="stretch")

# TAB 5: MODEL PERFORMANCE
with tab5:
    rmspe_display = f"{val_rmspe:.4f}" if val_rmspe is not None else "N/A"
    m1, m2 = st.columns(2)
    m1.metric("Validation RMSPE", rmspe_display)
    m2.metric("Validation Window", "Last 42 Days")

    bm1, bm2 = st.columns(2)
    with bm1:
        with st.container(border=True):
            st.markdown("#### Model Benchmark Comparison")
            st.dataframe(benchmark_df, width="stretch", hide_index=True)

    with bm2:
        with st.container(border=True):
            if not feature_importance.empty:
                fig_fi = px.bar(feature_importance.sort_values("Importance"), x="Importance", y="Feature", orientation="h", title="Top 15 Most Important Features")
                st.plotly_chart(style_light_fig(fig_fi), width="stretch")
            else:
                st.info("Feature Importance Not Available for This Model Type")