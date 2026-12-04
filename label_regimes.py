from pathlib import Path
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State, ctx

DATA_DIR = Path(r"C:\Users\Freedom\Documents\Business\Trading\quants\copilot\data")
PARQUET_PATH = DATA_DIR / "NQ_1min_features.parquet"
SUGGESTED_PATH = DATA_DIR / "suggested_days.csv"
LABELS_PATH = DATA_DIR / "regime_labels.csv"

LABEL_COLORS = {
    "Trend Up": "rgba(0, 200, 83, 0.22)",
    "Trend Down": "rgba(255, 82, 82, 0.22)",
    "Chop": "rgba(255, 193, 7, 0.25)",
}

# Load dataset once into memory
df_all = pd.read_parquet(PARQUET_PATH)
all_days = sorted(df_all["trading_day"].unique().tolist())

if SUGGESTED_PATH.exists():
    suggested_df = pd.read_csv(SUGGESTED_PATH)
    suggested_days = suggested_df["trading_day"].tolist()
    bucket_map = dict(zip(suggested_df["trading_day"], suggested_df["bucket"]))
else:
    suggested_days = all_days
    bucket_map = {}


def load_labels() -> pd.DataFrame:
    if LABELS_PATH.exists():
        return pd.read_csv(LABELS_PATH)
    return pd.DataFrame(columns=["trading_day", "start_et", "end_et", "label"])


def save_labels(ldf: pd.DataFrame) -> None:
    ldf.to_csv(LABELS_PATH, index=False)


app = Dash(__name__)
app.layout = html.Div(
    style={"fontFamily": "Segoe UI, sans-serif", "padding": "12px", "backgroundColor": "#111", "color": "#eee"},
    children=[
        html.Div(
            style={"display": "flex", "gap": "14px", "alignItems": "center", "flexWrap": "wrap", "marginBottom": "10px"},
            children=[
                dcc.RadioItems(
                    id="day-pool",
                    options=[{"label": "Suggested (36)", "value": "suggested"}, {"label": "All Days", "value": "all"}],
                    value="suggested",
                    inline=True,
                ),
                html.Button("◀ Prev", id="btn-prev", n_clicks=0),
                dcc.Dropdown(
                    id="day-dropdown",
                    options=[{"label": f"{d} ({bucket_map.get(d, '')})", "value": d} for d in suggested_days],
                    value=suggested_days[0] if suggested_days else all_days[0],
                    clearable=False,
                    style={"width": "240px", "color": "#111"},
                ),
                html.Button("Next ▶", id="btn-next", n_clicks=0),
                dcc.Dropdown(
                    id="window-dropdown",
                    options=[
                        {"label": "Full (06:30–16:00)", "value": "06:30-16:00"},
                        {"label": "Pre-Market (07:00–09:00)", "value": "07:00-09:00"},
                        {"label": "RTH Morning (09:30–12:00)", "value": "09:30-12:00"},
                    ],
                    value="06:30-16:00",
                    clearable=False,
                    style={"width": "210px", "color": "#111"},
                ),
                dcc.RadioItems(
                    id="active-label",
                    options=[
                        {"label": "🟢 Trend Up", "value": "Trend Up"},
                        {"label": "🔴 Trend Down", "value": "Trend Down"},
                        {"label": "🟡 Chop", "value": "Chop"},
                    ],
                    value="Chop",
                    inline=True,
                    style={"marginLeft": "10px"},
                ),
                html.Button("Undo Last", id="btn-undo", n_clicks=0),
                html.Button("Clear Day", id="btn-clear", n_clicks=0),
            ],
        ),
        html.Div(id="status-bar", style={"fontSize": "13px", "color": "#aaa", "marginBottom": "6px"}),
        dcc.Graph(id="chart", style={"height": "82vh"}, config={"scrollZoom": True}),
    ],
)


@app.callback(
    Output("day-dropdown", "options"),
    Output("day-dropdown", "value"),
    Input("day-pool", "value"),
    Input("btn-prev", "n_clicks"),
    Input("btn-next", "n_clicks"),
    State("day-dropdown", "value"),
)
def update_day(pool, _prev, _next, current_day):
    days = suggested_days if pool == "suggested" else all_days
    options = [{"label": f"{d} ({bucket_map.get(d, '')})" if d in bucket_map else d, "value": d} for d in days]
    trigger = ctx.triggered_id

    if current_day not in days:
        return options, days[0]

    idx = days.index(current_day)
    if trigger == "btn-prev":
        idx = max(0, idx - 1)
    elif trigger == "btn-next":
        idx = min(len(days) - 1, idx + 1)

    return options, days[idx]


@app.callback(
    Output("chart", "figure"),
    Output("status-bar", "children"),
    Input("day-dropdown", "value"),
    Input("window-dropdown", "value"),
    Input("chart", "selectedData"),
    Input("btn-undo", "n_clicks"),
    Input("btn-clear", "n_clicks"),
    State("active-label", "value"),
)
def update_chart(day, window_str, selected_data, _undo, _clear, active_label):
    ldf = load_labels()
    trigger = ctx.triggered_id

    if trigger == "chart" and selected_data and "range" in selected_data and "x" in selected_data["range"]:
        x0, x1 = selected_data["range"]["x"]
        t0 = pd.to_datetime(x0).floor("min")
        t1 = pd.to_datetime(x1).ceil("min")
        if t1 > t0:
            new_row = pd.DataFrame([{"trading_day": day, "start_et": t0.strftime("%H:%M"), "end_et": t1.strftime("%H:%M"), "label": active_label}])
            ldf = pd.concat([ldf, new_row], ignore_index=True)
            save_labels(ldf)
    elif trigger == "btn-undo":
        day_idx = ldf[ldf["trading_day"] == day].index
        if len(day_idx) > 0:
            ldf = ldf.drop(day_idx[-1])
            save_labels(ldf)
    elif trigger == "btn-clear":
        ldf = ldf[ldf["trading_day"] != day]
        save_labels(ldf)

    start_s, end_s = window_str.split("-")
    ddf = df_all[df_all["trading_day"] == day].copy()
    t = ddf["bar_end_et"].dt.time
    ddf = ddf[(t >= pd.to_datetime(start_s).time()) & (t <= pd.to_datetime(end_s).time())]

    # Strip tz for clean Plotly x-axis rendering
    x_dt = ddf["bar_end_et"].dt.tz_localize(None)

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.04, row_heights=[0.78, 0.22]
    )

    fig.add_trace(
        go.Candlestick(x=x_dt, open=ddf["open"], high=ddf["high"], low=ddf["low"], close=ddf["close"], name="NQ 1m"),
        row=1, col=1,
    )

    # MTF EMAs (1m, 2m, 5m)
    ema_specs = [
        ("ema9_1m", "1m EMA 9", "#00e5ff", 1.1, "solid"),
        ("ema20_1m", "1m EMA 20", "#2979ff", 1.1, "solid"),
        ("ema9_2m", "2m EMA 9", "#ffd54f", 1.3, "dot"),
        ("ema20_2m", "2m EMA 20", "#ff9100", 1.3, "dot"),
        ("ema9_5m", "5m EMA 9", "#e040fb", 1.8, "solid"),
        ("ema20_5m", "5m EMA 20", "#ff1744", 1.8, "solid"),
    ]
    for col, name, color, width, dash in ema_specs:
        fig.add_trace(
            go.Scatter(x=x_dt, y=ddf[col], mode="lines", name=name, line=dict(color=color, width=width, dash=dash)),
            row=1, col=1,
        )

    # Globex VWAP & Bands
    fig.add_trace(go.Scatter(x=x_dt, y=ddf["vwap"], mode="lines", name="VWAP", line=dict(color="#ffffff", width=1.6)), row=1, col=1)
    for k, op in [(1, 0.55), (2, 0.35), (3, 0.22)]:
        fig.add_trace(go.Scatter(x=x_dt, y=ddf[f"vwap_up{k}"], mode="lines", name=f"VWAP +{k}σ", line=dict(color=f"rgba(200,200,200,{op})", width=1, dash="dash")), row=1, col=1)
        fig.add_trace(go.Scatter(x=x_dt, y=ddf[f"vwap_dn{k}"], mode="lines", name=f"VWAP -{k}σ", line=dict(color=f"rgba(200,200,200,{op})", width=1, dash="dash")), row=1, col=1)

    # ATR Subplot
    fig.add_trace(go.Scatter(x=x_dt, y=ddf["atr_14"], mode="lines", name="ATR(14)", line=dict(color="#69f0ae", width=1.5)), row=2, col=1)
    fig.add_hline(y=30, line_dash="dash", line_color="#ff5252", row=2, col=1)

    # Render saved labels for this day
    day_labels = ldf[ldf["trading_day"] == day]
    for _, r in day_labels.iterrows():
        x0_ts = pd.to_datetime(f"{day} {r['start_et']}")
        x1_ts = pd.to_datetime(f"{day} {r['end_et']}")
        fig.add_vrect(
            x0=x0_ts, x1=x1_ts, fillcolor=LABEL_COLORS.get(r["label"], "rgba(150,150,150,0.2)"),
            opacity=1.0, layer="below", line_width=0,
            annotation_text=r["label"], annotation_position="top left", row=1, col=1,
        )

    fig.update_layout(
        template="plotly_dark",
        dragmode="select",
        selectdirection="h",
        xaxis_rangeslider_visible=False,
        margin=dict(l=40, r=20, t=25, b=25),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    )

    total_days_labeled = ldf["trading_day"].nunique()
    status = f"Day: {day} | Labels on this day: {len(day_labels)} | Total labeled days: {total_days_labeled} | Total intervals: {len(ldf)} (Drag horizontally on chart to label)"
    return fig, status


if __name__ == "__main__":
    app.run(debug=False, port=8050)