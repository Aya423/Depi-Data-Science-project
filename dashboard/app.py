import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, dash_table, dcc, html

CACHE_PATH = Path(__file__).resolve().parent / "dashboard_cache.pkl"

if not CACHE_PATH.exists():
    print(f"[ERROR] Cache file not found at: {CACHE_PATH}")
    print("Please run 'python dashboard/build_cache.py' first to generate the dashboard cache.")
    sys.exit(1)

cache = joblib.load(CACHE_PATH)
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

min_date = daily_sales["Date"].min()
max_date = daily_sales["Date"].max()
store_types = sorted(daily_sales["StoreType"].dropna().unique().tolist())
assortments = sorted(daily_sales["Assortment"].dropna().unique().tolist())
store_ids = sorted(store_summary["Store"].unique().tolist())

app = Dash(__name__, title="Rossmann Retail Sales Intelligence", suppress_callback_exceptions=True)

app.layout = html.Div(
    className="app-container",
    children=[
        # Header
        html.Div(
            className="header-bar",
            children=[
                html.Div(
                    [
                        html.H1("Rossmann Retail Sales Intelligence", className="header-title"),
                        html.P("Executive Analytics, Store Performance & Demand Forecasting", className="header-subtitle"),
                    ]
                ),
            ],
        ),
        # Global Filter Bar
        html.Div(
            className="filter-bar",
            children=[
                html.Div(
                    className="filter-item",
                    children=[
                        html.Label("Date Range"),
                        dcc.DatePickerRange(
                            id="date-filter",
                            min_date_allowed=min_date,
                            max_date_allowed=max_date,
                            start_date=min_date,
                            end_date=max_date,
                            display_format="YYYY-MM-DD",
                        ),
                    ],
                ),
                html.Div(
                    className="filter-item",
                    children=[
                        html.Label("Store Type"),
                        dcc.Dropdown(
                            id="store-type-filter",
                            options=[{"label": f"Type {t.upper()}", "value": t} for t in store_types],
                            value=store_types,
                            multi=True,
                            placeholder="All Store Types",
                        ),
                    ],
                ),
                html.Div(
                    className="filter-item",
                    children=[
                        html.Label("Assortment"),
                        dcc.Dropdown(
                            id="assortment-filter",
                            options=[{"label": f"Level {a.upper()}", "value": a} for a in assortments],
                            value=assortments,
                            multi=True,
                            placeholder="All Assortments",
                        ),
                    ],
                ),
                html.Div(
                    className="filter-item",
                    children=[
                        html.Label("Promo Status"),
                        dcc.Dropdown(
                            id="promo-filter",
                            options=[
                                {"label": "All Days", "value": "all"},
                                {"label": "Promo Active (1)", "value": 1},
                                {"label": "No Promo (0)", "value": 0},
                            ],
                            value="all",
                            clearable=False,
                        ),
                    ],
                ),
            ],
        ),
        # Tabs Navigation
        dcc.Tabs(
            id="main-tabs",
            value="tab-overview",
            className="custom-tabs",
            children=[
                dcc.Tab(label="1. Overview", value="tab-overview", className="custom-tab", selected_className="custom-tab--selected"),
                dcc.Tab(label="2. Stores Analysis", value="tab-stores", className="custom-tab", selected_className="custom-tab--selected"),
                dcc.Tab(label="3. Promo & Seasonality", value="tab-promo", className="custom-tab", selected_className="custom-tab--selected"),
                dcc.Tab(label="4. Demand Forecast", value="tab-forecast", className="custom-tab", selected_className="custom-tab--selected"),
                dcc.Tab(label="5. Model Performance", value="tab-model", className="custom-tab", selected_className="custom-tab--selected"),
            ],
        ),
        html.Div(id="tab-content", className="tab-content"),
    ],
)


def filter_daily(start_date, end_date, selected_types, selected_assortments, promo_val):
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
    return dff


@app.callback(
    Output("tab-content", "children"),
    [
        Input("main-tabs", "value"),
        Input("date-filter", "start_date"),
        Input("date-filter", "end_date"),
        Input("store-type-filter", "value"),
        Input("assortment-filter", "value"),
        Input("promo-filter", "value"),
    ],
)
def render_tab(tab, start_date, end_date, selected_types, selected_assortments, promo_val):
    dff = filter_daily(start_date, end_date, selected_types, selected_assortments, promo_val)

    # TAB 1: OVERVIEW
    if tab == "tab-overview":
        total_rev = dff["TotalSales"].sum()
        total_cust = dff["TotalCustomers"].sum()
        avg_basket = total_rev / total_cust if total_cust > 0 else 0
        avg_daily = dff.groupby("Date")["TotalSales"].sum().mean() if not dff.empty else 0

        trend_df = dff.groupby("Date", as_index=False)["TotalSales"].sum()
        fig_daily = px.line(
            trend_df,
            x="Date",
            y="TotalSales",
            title="Daily Network Revenue Trend",
            template="plotly_white",
        )
        fig_daily.update_traces(line_color="#1f77b4")

        type_share = dff.groupby("StoreType", as_index=False)["TotalSales"].sum()
        fig_pie = px.pie(
            type_share,
            names="StoreType",
            values="TotalSales",
            title="Revenue Share by Store Type",
            hole=0.45,
            template="plotly_white",
        )

        m_df = monthly_sales[monthly_sales["StoreType"].isin(selected_types or store_types)]
        fig_monthly = px.bar(
            m_df,
            x="YearMonth",
            y="TotalSales",
            color="StoreType",
            title="Monthly Revenue Breakdown by Store Type",
            template="plotly_white",
        )

        return html.Div(
            [
                html.Div(
                    className="kpi-grid",
                    children=[
                        html.Div([html.H4("Total Revenue"), html.H2(f"€{total_rev:,.0f}")], className="kpi-card"),
                        html.Div([html.H4("Total Customers"), html.H2(f"{total_cust:,.0f}")], className="kpi-card"),
                        html.Div([html.H4("Avg Basket Size"), html.H2(f"€{avg_basket:,.2f}")], className="kpi-card"),
                        html.Div([html.H4("Avg Daily Network Sales"), html.H2(f"€{avg_daily:,.0f}")], className="kpi-card"),
                    ],
                ),
                html.Div(
                    className="chart-grid-2-1",
                    children=[
                        html.Div(dcc.Graph(figure=fig_daily), className="card"),
                        html.Div(dcc.Graph(figure=fig_pie), className="card"),
                    ],
                ),
                html.Div(dcc.Graph(figure=fig_monthly), className="card"),
            ]
        )

    # TAB 2: STORES
    elif tab == "tab-stores":
        s_df = store_summary.copy()
        if selected_types:
            s_df = s_df[s_df["StoreType"].isin(selected_types)]
        if selected_assortments:
            s_df = s_df[s_df["Assortment"].isin(selected_assortments)]

        top10 = s_df.nlargest(10, "AvgDailySales").sort_values("AvgDailySales")
        bot10 = s_df.nsmallest(10, "AvgDailySales").sort_values("AvgDailySales", ascending=False)

        fig_top = px.bar(
            top10,
            x="AvgDailySales",
            y=top10["Store"].astype(str),
            orientation="h",
            color="StoreType",
            title="Top 10 Stores (Avg Daily Sales)",
            labels={"y": "Store ID"},
            template="plotly_white",
        )
        fig_bot = px.bar(
            bot10,
            x="AvgDailySales",
            y=bot10["Store"].astype(str),
            orientation="h",
            color="StoreType",
            title="Bottom 10 Stores (Avg Daily Sales)",
            labels={"y": "Store ID"},
            template="plotly_white",
        )
        fig_scatter = px.scatter(
            s_df.dropna(subset=["CompetitionDistance"]),
            x="CompetitionDistance",
            y="AvgDailySales",
            color="StoreType",
            size="AvgDailyCustomers",
            hover_data=["Store", "Assortment"],
            title="Avg Daily Sales vs. Competition Distance",
            template="plotly_white",
        )

        table_df = s_df.round(2)
        return html.Div(
            [
                html.Div(
                    className="chart-grid-2",
                    children=[
                        html.Div(dcc.Graph(figure=fig_top), className="card"),
                        html.Div(dcc.Graph(figure=fig_bot), className="card"),
                    ],
                ),
                html.Div(dcc.Graph(figure=fig_scatter), className="card"),
                html.Div(
                    className="card",
                    children=[
                        html.H3("Store Performance Directory"),
                        dash_table.DataTable(
                            data=table_df.to_dict("records"),
                            columns=[{"name": c, "id": c} for c in table_df.columns],
                            page_size=12,
                            sort_action="native",
                            filter_action="native",
                            style_table={"overflowX": "auto"},
                            style_cell={"textAlign": "left", "padding": "8px", "fontFamily": "Segoe UI"},
                            style_header={"backgroundColor": "#f0f2f5", "fontWeight": "bold"},
                        ),
                    ],
                ),
            ]
        )

    # TAB 3: PROMO & SEASONALITY
    elif tab == "tab-promo":
        p_df = promo_stats[promo_stats["StoreType"].isin(selected_types or store_types)].copy()
        p_df["PromoLabel"] = p_df["Promo"].map({0: "No Promo", 1: "Promo Active"})

        fig_promo = px.bar(
            p_df,
            x="StoreType",
            y="AvgSales",
            color="PromoLabel",
            barmode="group",
            title="Promotional Lift by Store Type (Avg Daily Sales)",
            template="plotly_white",
        )

        dow_map = {1: "Mon", 2: "Tue", 3: "Wed", 4: "Thu", 5: "Fri", 6: "Sat", 7: "Sun"}
        d_df = dow_stats.copy()
        d_df["DayName"] = d_df["DayOfWeek"].map(dow_map)
        d_df["PromoLabel"] = d_df["Promo"].map({0: "No Promo", 1: "Promo Active"})
        fig_dow = px.bar(
            d_df,
            x="DayName",
            y="AvgSales",
            color="PromoLabel",
            barmode="group",
            title="Average Sales by Day of Week & Promo",
            template="plotly_white",
        )

        hm_pivot = heatmap_stats.pivot(index="Month", columns="DayOfWeek", values="AvgSales")
        hm_pivot.columns = [dow_map.get(c, c) for c in hm_pivot.columns]
        fig_hm = px.imshow(
            hm_pivot,
            labels=dict(x="Day of Week", y="Month", color="Avg Sales"),
            title="Seasonality Heatmap (Month vs. Day of Week)",
            color_continuous_scale="Blues",
            aspect="auto",
        )

        fig_hol = px.bar(
            holiday_stats,
            x="StateHolidayClean",
            y="AvgSales",
            color="StateHolidayClean",
            title="Average Sales on Open Holiday Days",
            template="plotly_white",
        )

        return html.Div(
            [
                html.Div(
                    className="chart-grid-2",
                    children=[
                        html.Div(dcc.Graph(figure=fig_promo), className="card"),
                        html.Div(dcc.Graph(figure=fig_dow), className="card"),
                    ],
                ),
                html.Div(
                    className="chart-grid-2",
                    children=[
                        html.Div(dcc.Graph(figure=fig_hm), className="card"),
                        html.Div(dcc.Graph(figure=fig_hol), className="card"),
                    ],
                ),
            ]
        )

    # TAB 4: FORECAST
    elif tab == "tab-forecast":
        if val_predictions.empty:
            return html.Div(
                className="card",
                children=[
                    html.H3("No Model Forecasts Available"),
                    html.P("Ensure 'models/best_model.pkl' exists and re-run 'python dashboard/build_cache.py'."),
                ],
            )

        return html.Div(
            [
                html.Div(
                    className="card",
                    children=[
                        html.Label("Select Store (or leave blank for Network Total):"),
                        dcc.Dropdown(
                            id="forecast-store-selector",
                            options=[{"label": f"Store #{s}", "value": s} for s in store_ids],
                            value=None,
                            placeholder="Network-Wide Aggregate",
                            clearable=True,
                        ),
                    ],
                ),
                html.Div(id="forecast-charts-container"),
            ]
        )

    # TAB 5: MODEL PERFORMANCE
    elif tab == "tab-model":
        rmspe_display = f"{val_rmspe:.4f}" if val_rmspe is not None else "N/A"
        fig_fi = (
            px.bar(
                feature_importance.sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 15 Most Important Features",
                template="plotly_white",
            )
            if not feature_importance.empty
            else go.Figure().update_layout(title="Feature Importance Not Available for This Model Type")
        )

        return html.Div(
            [
                html.Div(
                    className="kpi-grid",
                    children=[
                        html.Div([html.H4("Validation RMSPE"), html.H2(rmspe_display)], className="kpi-card"),
                        html.Div([html.H4("Validation Window"), html.H2("Last 42 Days")], className="kpi-card"),
                        html.Div(
                            [html.H4("Model Source"),
                             html.H2(cache.get("model_source", "local best_model.pkl"))],
                            className="kpi-card",
                        ),
                    ],
                ),
                html.Div(
                    className="chart-grid-2",
                    children=[
                        html.Div(
                            className="card",
                            children=[
                                html.H3("Model Benchmark Comparison"),
                                dash_table.DataTable(
                                    data=benchmark_df.to_dict("records"),
                                    columns=[{"name": c, "id": c} for c in benchmark_df.columns],
                                    style_cell={"textAlign": "left", "padding": "10px"},
                                    style_header={"backgroundColor": "#f0f2f5", "fontWeight": "bold"},
                                ),
                            ],
                        ),
                        html.Div(dcc.Graph(figure=fig_fi), className="card"),
                    ],
                ),
            ]
        )


@app.callback(
    Output("forecast-charts-container", "children"),
    Input("forecast-store-selector", "value"),
)
def update_forecast_charts(selected_store):
    if val_predictions.empty:
        return html.Div()

    vdf = val_predictions.copy()
    title_suffix = "Network-Wide Total"
    if selected_store is not None:
        vdf = vdf[vdf["Store"] == selected_store]
        title_suffix = f"Store #{selected_store}"

    agg_val = vdf.groupby("Date", as_index=False)[["Sales", "PredictedSales", "Residual"]].sum()

    fig_comp = go.Figure()
    fig_comp.add_trace(go.Scatter(x=agg_val["Date"], y=agg_val["Sales"], mode="lines", name="Actual Sales", line=dict(color="#1f77b4", width=2)))
    fig_comp.add_trace(go.Scatter(x=agg_val["Date"], y=agg_val["PredictedSales"], mode="lines", name="Predicted Sales", line=dict(color="#ff7f0e", width=2, dash="dash")))
    fig_comp.update_layout(title=f"Validation: Actual vs. Predicted Sales ({title_suffix})", template="plotly_white", hovermode="x unified")

    fig_res = px.histogram(
        vdf[vdf["Open"] == 1],
        x="Residual",
        nbins=50,
        title=f"Prediction Residuals Distribution ({title_suffix})",
        template="plotly_white",
    )

    children = [
        html.Div(dcc.Graph(figure=fig_comp), className="card"),
        html.Div(dcc.Graph(figure=fig_res), className="card"),
    ]

    if not test_predictions.empty:
        tdf = test_predictions.copy()
        if selected_store is not None:
            tdf = tdf[tdf["Store"] == selected_store]
        agg_test = tdf.groupby("Date", as_index=False)["PredictedSales"].sum()
        fig_future = px.line(
            agg_test,
            x="Date",
            y="PredictedSales",
            title=f"Future Demand Forecast ({title_suffix})",
            template="plotly_white",
        )
        fig_future.update_traces(line_color="#2ca02c")
        children.insert(1, html.Div(dcc.Graph(figure=fig_future), className="card"))

    return html.Div(children)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)
