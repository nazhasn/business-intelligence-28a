# =====================================================================
# Marketing AI Arena - Executive Dashboard (Streamlit app)
# Responsive dark executive theme | many chart types | AI simulator
#
# Works from phones (~360 px) to ultra-wide monitors (2560 px+):
#   - KPI and takeaway cards use CSS grids that re-flow by themselves
#   - chart titles live in HTML (they wrap), not inside the plotly figure
#   - charts have no fixed-width elements, auto margins, bottom legends
#   - touch zoom/drag is disabled on charts so the page always scrolls
# =====================================================================

# ---- PART 1: Import the toolkits ------------------------------------
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---- PART 2: Page settings, colors and styling ----------------------
st.set_page_config(
    page_title="Marketing AI Arena | Executive Insights",
    page_icon=":bar_chart:",
    layout="wide",
)

CYAN = "#22d3ee"
PINK = "#f472b6"
VIOLET = "#a78bfa"
LIME = "#a3e635"
AMBER = "#fbbf24"
ORANGE = "#fb923c"
BLUE = "#60a5fa"
ROSE = "#fb7185"
SLATE = "#8195b8"          # muted color for non-highlighted bars
PALETTE = [CYAN, PINK, VIOLET, LIME, AMBER, ORANGE, BLUE, "#34d399"]
TEXT = "#f8fafc"
MUTED = "#cbd5e1"
GRID = "rgba(148,163,184,0.24)"
FONT = "Inter, Segoe UI, system-ui, -apple-system, sans-serif"

# Heatmap scale: deep indigo -> violet -> pink -> orange
HEAT = [[0.0, "#1e1b4b"], [0.35, "#6d28d9"], [0.7, "#db2777"], [1.0, "#f97316"]]

# Plotly chart settings: no toolbar, no scroll-zoom (keeps phones scrollable)
CONFIG = {"displayModeBar": False, "scrollZoom": False, "responsive": True}

st.markdown("""
<style>
/* ===== base ===== */
html {font-size: 16px;}
@media (min-width: 1900px) {html {font-size: 18px;}}
@media (min-width: 2500px) {html {font-size: 21px;}}

.stApp {
  background:
    radial-gradient(1100px 520px at 5% -8%, rgba(99,102,241,0.22), transparent 60%),
    radial-gradient(900px 480px at 100% 0%, rgba(236,72,153,0.14), transparent 55%),
    #0a101e;
  overflow-x: hidden;
}
header[data-testid="stHeader"] {background: transparent;}
.block-container {
  padding: 1.4rem clamp(0.8rem, 2.5vw, 3rem) 3rem clamp(0.8rem, 2.5vw, 3rem);
  max-width: min(100%, 2200px);
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0c1428 0%, #181442 100%);
  border-right: 1px solid rgba(167,139,250,0.22);
}
[data-testid="stSidebar"] h1 {
  background: linear-gradient(90deg, #22d3ee, #a78bfa, #f472b6);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; font-weight: 800;
}
[data-testid="stSidebar"] h3 {color: #fbbf24 !important;}

/* ===== banner ===== */
.banner {
  background: linear-gradient(120deg, rgba(30,27,75,0.92), rgba(15,23,42,0.92));
  border: 1px solid rgba(167,139,250,0.30);
  border-radius: 18px; padding: clamp(14px, 2vw, 26px) clamp(16px, 2.4vw, 32px);
  margin-bottom: 18px; box-shadow: 0 14px 40px rgba(79,70,229,0.22);
}
.banner h1 {
  margin: 0; padding: 0; font-size: clamp(1.4rem, 3.2vw, 2.3rem);
  font-weight: 800; letter-spacing: -0.02em; line-height: 1.15;
  background: linear-gradient(90deg, #22d3ee 0%, #a78bfa 50%, #f472b6 100%);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent;
}
.banner p {color: #e2e8f0 !important; margin: 8px 0 0 0;
  font-size: clamp(0.85rem, 1.4vw, 1.05rem);}
.chips {display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px;}
.chip {font-size: 0.74rem; font-weight: 700; padding: 4px 12px; border-radius: 999px;
  color: #ddd6fe; background: rgba(167,139,250,0.12);
  border: 1px solid rgba(167,139,250,0.28);}

/* ===== card grids (re-flow automatically on any screen) ===== */
.kpi-grid {display: grid; gap: 14px; margin: 4px 0 6px 0;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 170px), 1fr));}
.ins-grid {display: grid; gap: 14px; margin: 4px 0 6px 0;
  grid-template-columns: repeat(auto-fit, minmax(min(100%, 240px), 1fr));}

.kpi {
  position: relative; border-radius: 16px; padding: 18px 18px 14px 18px;
  background: linear-gradient(150deg, rgba(30,41,59,0.92), rgba(15,23,42,0.92));
  border: 1px solid rgba(255,255,255,0.07); min-width: 0;
  box-shadow: 0 10px 26px rgba(0,0,0,0.40), 0 18px 40px -16px var(--glow);
  transition: transform .25s ease;
}
.kpi::before {content: ""; position: absolute; left: 0; right: 0; top: 0;
  height: 4px; border-radius: 16px 16px 0 0; background: var(--accent);}
.kpi:hover {transform: translateY(-4px);}
.kpi-label {color: #cbd5e1 !important; font-size: 0.72rem; font-weight: 700;
  letter-spacing: 0.09em; text-transform: uppercase;}
.kpi-value {color: var(--accent) !important; font-size: clamp(1.45rem, 2.4vw, 2.1rem);
  font-weight: 800; margin-top: 6px; line-height: 1.1; overflow-wrap: anywhere;}
.kpi-sub {color: #b6c2d4 !important; font-size: 0.76rem; margin-top: 6px;}

.sec {display: flex; align-items: center; gap: 12px; margin: 26px 0 4px 0;}
.sec-bar {flex: none; width: 6px; height: 26px; border-radius: 4px; background: var(--accent);}
.sec-title {font-size: clamp(1.1rem, 2vw, 1.4rem); font-weight: 800;
  color: var(--accent); letter-spacing: -0.01em;}
.sec-desc {color: #cbd5e1; font-size: 0.88rem; margin: 0 0 12px 18px;}

.insight {
  border-radius: 14px; padding: 16px 20px; min-width: 0;
  background: linear-gradient(150deg, rgba(30,41,59,0.85), rgba(15,23,42,0.85));
  border: 1px solid rgba(255,255,255,0.06); border-left: 5px solid var(--accent);
  box-shadow: 0 10px 24px rgba(0,0,0,0.35);
}
.insight-k {color: #cbd5e1; font-size: 0.72rem; font-weight: 700;
  letter-spacing: 0.08em; text-transform: uppercase;}
.insight-v {color: var(--accent); font-size: clamp(1.25rem, 2vw, 1.6rem);
  font-weight: 800; margin-top: 4px; overflow-wrap: anywhere;}
.insight-s {color: #f1f5f9; font-size: 0.88rem; margin-top: 4px;}

.badge {display: inline-block; padding: 8px 20px; border-radius: 999px;
  font-weight: 800; letter-spacing: 0.05em; color: #0a101e;
  background: var(--accent); box-shadow: 0 0 22px var(--glow);}

/* ===== chart cards (bordered containers) ===== */
div[data-testid="stVerticalBlockBorderWrapper"] {
  background: linear-gradient(160deg, rgba(30,41,59,0.50), rgba(15,23,42,0.50));
  border: 1px solid rgba(148,163,184,0.16) !important;
  border-radius: 16px; box-shadow: 0 12px 32px rgba(0,0,0,0.35);
}
.ct {font-size: 1.02rem; font-weight: 800; color: var(--accent, #e5e7eb);
  line-height: 1.25; margin: 2px 0 0 2px;}
.cs {font-size: 0.8rem; color: #cbd5e1; margin: 2px 0 4px 2px;}
div[data-testid="stPlotlyChart"] {width: 100%; max-width: 100%; overflow: hidden;}

/* ===== tabs, buttons ===== */
button[data-baseweb="tab"] {font-weight: 700; font-size: 0.98rem;}
button[data-baseweb="tab"][aria-selected="true"] {color: #22d3ee !important;}
div[data-baseweb="tab-highlight"] {background-color: #22d3ee !important; height: 3px;}
div[data-baseweb="tab-list"] {overflow-x: auto;}
.stDownloadButton button {
  background: linear-gradient(90deg, #6366f1, #ec4899); color: white; border: 0;
  border-radius: 12px; font-weight: 700; padding: 0.55rem 1.2rem;
  box-shadow: 0 8px 22px rgba(236,72,153,0.30);
}
.stDownloadButton button:hover {filter: brightness(1.12); color: white;}
hr {border-color: rgba(148,163,184,0.2) !important;}

/* ===== highlighted chart legends ===== */
div[data-testid="stPlotlyChart"] .legend .bg {
  fill: rgba(99,102,241,0.22) !important;
  stroke: rgba(167,139,250,0.85) !important; stroke-width: 1.5px !important;
  rx: 10px; ry: 10px;
}
div[data-testid="stPlotlyChart"] .legend text {
  fill: #ffffff !important; font-weight: 700 !important;
  paint-order: stroke; stroke: rgba(10,16,30,0.6); stroke-width: 2px;
}
div[data-testid="stPlotlyChart"] .legend .traces:hover .legendtext {
  fill: #22d3ee !important;
}
div[data-testid="stPlotlyChart"] .legend .legendpoints path,
div[data-testid="stPlotlyChart"] .legend .legendpoints rect {
  stroke: #ffffff !important; stroke-width: 1.5px !important;
}

/* ===== readability boost for Streamlit's built-in text ===== */
[data-testid="stCaptionContainer"], .stCaption, small {
  color: #cbd5e1 !important; opacity: 1 !important;
}
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] p {
  color: #f1f5f9 !important; opacity: 1 !important; font-weight: 600;
}
button[data-baseweb="tab"] {color: #cbd5e1; opacity: 1;}
[data-testid="stExpander"] summary p {color: #f1f5f9 !important;}

/* ===== phones ===== */
@media (max-width: 640px) {
  .block-container {padding-top: 0.8rem;}
  .banner {border-radius: 14px; margin-bottom: 12px;}
  .kpi-grid {grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px;}
  .kpi {padding: 14px 12px 10px 12px; border-radius: 14px;}
  .kpi-label {font-size: 0.66rem;}
  .kpi-sub {font-size: 0.7rem;}
  .sec {margin-top: 20px;}
  .sec-desc {margin-left: 0;}
  button[data-baseweb="tab"] {font-size: 0.88rem; padding-left: 10px; padding-right: 10px;}
}
</style>
""", unsafe_allow_html=True)


# ---- Small building blocks ------------------------------------------
def banner(title, subtitle, chips=()):
    chip_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    chip_html = f'<div class="chips">{chip_html}</div>' if chip_html else ""
    st.markdown(
        f'<div class="banner"><h1>{title}</h1><p>{subtitle}</p>{chip_html}</div>',
        unsafe_allow_html=True)


def section(title, color=CYAN, desc=""):
    html = (f'<div class="sec" style="--accent:{color};">'
            f'<div class="sec-bar"></div><div class="sec-title">{title}</div></div>')
    if desc:
        html += f'<div class="sec-desc">{desc}</div>'
    st.markdown(html, unsafe_allow_html=True)


def kpi_grid(items):
    # items: (label, value, color, sub). One HTML grid = reflows on any screen.
    cards = "".join(
        f'<div class="kpi" style="--accent:{c}; --glow:{c}55;">'
        f'<div class="kpi-label">{label}</div><div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div></div>'
        for label, value, c, sub in items)
    st.markdown(f'<div class="kpi-grid">{cards}</div>', unsafe_allow_html=True)


def insight_grid(items):
    # items: (label, value, text, color)
    cards = "".join(
        f'<div class="insight" style="--accent:{c};">'
        f'<div class="insight-k">{label}</div><div class="insight-v">{value}</div>'
        f'<div class="insight-s">{text}</div></div>'
        for label, value, text, c in items)
    st.markdown(f'<div class="ins-grid">{cards}</div>', unsafe_allow_html=True)


def tidy(fig, height=340, legend=False, percent=False, bottom=None):
    # One clean dark look for every chart. No titles inside the figure.
    pad_bottom = bottom if bottom is not None else (70 if legend else 10)
    fig.update_layout(
        template="plotly_dark",
        autosize=True,
        height=height,
        showlegend=legend,
        margin=dict(l=8, r=14, t=10, b=pad_bottom),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        colorway=PALETTE,
        font=dict(color=TEXT, size=12, family=FONT),
        legend=dict(orientation="h", yanchor="top", y=-0.14, x=0.5,
                    xanchor="center",
                    font=dict(size=13, color="#ffffff", family=FONT),
                    bgcolor="rgba(99,102,241,0.22)",
                    bordercolor="rgba(167,139,250,0.85)", borderwidth=1.5,
                    itemsizing="constant", itemwidth=40,
                    tracegroupgap=8, itemclick="toggleothers",
                    itemdoubleclick=False),
        hoverlabel=dict(bgcolor="#0f172a", font=dict(color="#ffffff")),
        dragmode=False,
    )
    axis = dict(gridcolor=GRID, zerolinecolor=GRID, automargin=True,
                fixedrange=True, tickfont=dict(color=MUTED, size=11),
                title_font=dict(color=MUTED, size=12))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    if percent:
        fig.update_layout(yaxis_tickformat=".0%")
    return fig


def chart_card(title, fig, accent=CYAN, sub=""):
    # A bordered card: wrapped HTML title on top, chart below.
    with st.container(border=True):
        html = f'<div class="ct" style="--accent:{accent};">{title}</div>'
        if sub:
            html += f'<div class="cs">{sub}</div>'
        st.markdown(html, unsafe_allow_html=True)
        st.plotly_chart(fig, width="stretch", theme=None, config=CONFIG,
                        key="chart_" + title)


def ranked_bar(df, category, value, accent, fmt, label, highlight=None):
    # Horizontal bars, best on top. Winner bold, others muted.
    d = df.sort_values(value, ascending=True)
    best = d[value].max()
    if highlight is None:
        colors = [accent if v == best else SLATE for v in d[value]]
    else:
        colors = [accent if c == highlight else SLATE for c in d[category]]
    fig = go.Figure(go.Bar(
        x=d[value], y=d[category], orientation="h",
        marker=dict(color=colors, line=dict(width=0)),
        text=d[value], texttemplate="%{text:" + fmt + "}",
        textposition="outside", cliponaxis=False,
        textfont=dict(color=accent, size=13),
        hovertemplate="%{y}<br>" + label + ": %{x:" + fmt + "}<extra></extra>"))
    fig.update_layout(bargap=0.36)
    fig.update_xaxes(visible=False, range=[0, best * 1.3 if best else 1])
    fig.update_yaxes(showgrid=False)
    height = int(max(230, 70 + 48 * len(d)))
    fig = tidy(fig, height=height)
    fig.update_layout(margin=dict(l=8, r=48, t=10, b=10))
    return fig


def column_bar(labels, values, accent, fmt=".1%", label="Value"):
    # Vertical bars with the best one highlighted.
    best = max(values) if len(values) else 0
    fig = go.Figure(go.Bar(
        x=labels, y=values,
        marker=dict(color=[accent if v == best else SLATE for v in values]),
        text=values, texttemplate="%{text:" + fmt + "}",
        textposition="outside", cliponaxis=False,
        textfont=dict(color=accent, size=12),
        hovertemplate="%{x}<br>" + label + ": %{y:" + fmt + "}<extra></extra>"))
    fig.update_layout(bargap=0.3)
    fig.update_xaxes(showgrid=False, type="category")
    fig.update_yaxes(showgrid=True, visible=False,
                     range=[0, best * 1.22 if best else 1])
    return tidy(fig)


def heatmap(grid, height=360):
    fig = px.imshow(grid, text_auto=".1%", aspect="auto",
                    color_continuous_scale=HEAT)
    fig.update_traces(textfont=dict(color="#ffffff", size=12), xgap=3, ygap=3)
    fig.update_coloraxes(showscale=False)
    fig.update_xaxes(side="bottom", showgrid=False, title_text=None)
    fig.update_yaxes(showgrid=False, title_text=None)
    return tidy(fig, height=height)


def fmt_money(x):
    # Compact on purpose: long numbers overflow small cards on phones
    if x >= 1_000_000:
        return f"${x / 1_000_000:,.2f}M"
    if x >= 10_000:
        return f"${x / 1_000:,.1f}K"
    return f"${x:,.0f}"


# ---- PART 3: Load the data and train the model ----------------------
DATA_PATH = Path(__file__).resolve().parent / "data.csv"


@st.cache_data(show_spinner="Loading data...")
def load_data():
    # data.csv must sit next to app.py (works from any working directory)
    path = DATA_PATH if DATA_PATH.exists() else Path("data.csv")
    return pd.read_csv(path)


@st.cache_resource(show_spinner="Training the AI model (one time)...")
def train_model(_data, version):
    # `_data` is skipped by the cache hasher (fast); `version` tells the
    # cache when the data changed. Trained on all rows: app needs estimates.
    features = ["age", "channel", "campaign_type", "device", "region",
                "budget", "discount", "previous_purchases"]
    categorical = ["channel", "campaign_type", "device", "region"]
    numerical = ["age", "budget", "discount", "previous_purchases"]
    preprocess = ColumnTransformer([
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("numerical", "passthrough", numerical),
    ])
    pipeline = Pipeline([
        ("prep", preprocess),
        ("classifier", RandomForestClassifier(
            n_estimators=120, max_depth=10, random_state=42, n_jobs=-1,
            class_weight="balanced_subsample")),
    ])
    pipeline.fit(_data[features], _data["conversion"])
    return pipeline


try:
    data = load_data()
except Exception:
    st.error("Could not find data.csv. Please place data.csv in the same "
             "GitHub repository folder as app.py.")
    st.stop()

required_cols = ["age", "channel", "campaign_type", "device", "region",
                 "budget", "discount", "previous_purchases",
                 "conversion", "revenue"]
missing = [c for c in required_cols if c not in data.columns]
if missing:
    st.error("The data.csv file is missing these required columns: "
             + ", ".join(missing))
    st.stop()

model = train_model(data, (len(data), float(data["conversion"].sum())))

# ---- PART 4: Sidebar (navigation and filters) -----------------------
st.sidebar.title("Marketing AI Arena")
st.sidebar.caption("Executive campaign intelligence")
page = st.sidebar.radio(
    "Navigate",
    ["Executive Overview", "Performance Analytics", "AI Campaign Simulator"],
)
st.sidebar.divider()
st.sidebar.subheader("Analysis Filters")

all_channels = sorted(data["channel"].unique())
all_regions = sorted(data["region"].unique())
all_campaigns = sorted(data["campaign_type"].unique())

channels = st.sidebar.multiselect("Channel", all_channels, default=all_channels)
regions = st.sidebar.multiselect("Region", all_regions, default=all_regions)
campaigns = st.sidebar.multiselect("Campaign type", all_campaigns,
                                   default=all_campaigns)

filtered = data[
    data["channel"].isin(channels)
    & data["region"].isin(regions)
    & data["campaign_type"].isin(campaigns)
]
st.sidebar.caption(f"Showing {len(filtered):,} of {len(data):,} records")

filter_chips = [f"{len(filtered):,} records",
                f"{len(channels)}/{len(all_channels)} channels",
                f"{len(regions)}/{len(all_regions)} regions",
                f"{len(campaigns)}/{len(all_campaigns)} campaign types"]

# ---- PART 5: Page 1 - Executive Overview ----------------------------
if page == "Executive Overview":
    banner("Executive Marketing Performance",
           "A decision-oriented view of campaign outcomes, customer "
           "behavior, and revenue.", filter_chips)

    if filtered.empty:
        st.warning("Your filters currently select no records. "
                   "Adjust the sidebar filters.")
        st.stop()

    total_records = len(filtered)
    conversions = int(filtered["conversion"].sum())
    conv_rate = filtered["conversion"].mean()
    revenue = filtered["revenue"].sum()
    budget_total = filtered["budget"].sum()
    cost_per_conversion = budget_total / conversions if conversions else None
    roas = revenue / budget_total if budget_total else 0

    channel_summary = filtered.groupby("channel", as_index=False).agg(
        records=("conversion", "size"),
        conversions=("conversion", "sum"),
        revenue=("revenue", "sum"),
        budget=("budget", "sum"),
    )
    channel_summary["conversion_rate"] = (
        channel_summary["conversions"] / channel_summary["records"])

    campaign_summary = filtered.groupby("campaign_type", as_index=False).agg(
        revenue=("revenue", "sum"),
        budget=("budget", "sum"),
        conversions=("conversion", "sum"),
        records=("conversion", "size"),
    )
    campaign_summary["roas"] = (
        campaign_summary["revenue"] / campaign_summary["budget"])

    region_summary = filtered.groupby("region", as_index=False).agg(
        conversion_rate=("conversion", "mean"),
        revenue=("revenue", "sum"),
    )

    kpi_grid([
        ("Audience", f"{total_records:,}", CYAN, "Total records"),
        ("Conversions", f"{conversions:,}", LIME, "Customers won"),
        ("Conversion Rate", f"{conv_rate:.1%}", VIOLET, "Conversions / audience"),
        ("Revenue", fmt_money(revenue), AMBER, "Total revenue"),
        ("Budget per Conversion*",
         fmt_money(cost_per_conversion) if cost_per_conversion is not None else "N/A",
         PINK, "Spend efficiency"),
        ("Return on Budget", f"{roas:.2f}x", ORANGE, "Revenue / budget"),
    ])
    st.caption("*Total budget divided by total conversions in the current "
               "selection.")

    top_channel_row = channel_summary.sort_values(
        "conversion_rate", ascending=False).iloc[0]
    top_campaign_row = campaign_summary.sort_values(
        "revenue", ascending=False).iloc[0]
    top_region_row = region_summary.sort_values(
        "conversion_rate", ascending=False).iloc[0]

    section("Key Takeaways", AMBER, "The leaders in the current selection.")
    insight_grid([
        ("Top converting channel", top_channel_row["channel"],
         f"{top_channel_row['conversion_rate']:.1%} conversion rate", CYAN),
        ("Top revenue campaign", top_campaign_row["campaign_type"],
         f"{fmt_money(top_campaign_row['revenue'])} in revenue", AMBER),
        ("Top converting region", top_region_row["region"],
         f"{top_region_row['conversion_rate']:.1%} conversion rate", LIME),
    ])

    section("Channel and Campaign Performance", CYAN,
            "Bars are ranked best to worst; the leader is highlighted.")
    left, right = st.columns(2)
    with left:
        chart_card("Conversion Rate by Channel",
                   ranked_bar(channel_summary, "channel", "conversion_rate",
                              CYAN, ".1%", "Conversion rate"), CYAN)
    with right:
        chart_card("Revenue by Campaign",
                   ranked_bar(campaign_summary, "campaign_type", "revenue",
                              AMBER, "$.3s", "Revenue"), AMBER)

    section("Where Conversion Is Strongest", PINK,
            "Brighter cells convert better; the donut shows who the "
            "audience is.")
    big, small = st.columns([1.5, 1])
    with big:
        grid = filtered.pivot_table(
            index="region", columns="channel", values="conversion",
            aggfunc="mean", observed=False)
        chart_card("Conversion Rate: Region x Channel",
                   heatmap(grid, height=380), PINK)
    with small:
        device_summary = filtered.groupby("device", as_index=False).agg(
            records=("conversion", "size"))
        fig = px.pie(device_summary, names="device", values="records",
                     hole=0.62, color_discrete_sequence=[CYAN, PINK, AMBER, LIME])
        fig.update_traces(
            textinfo="percent", textfont=dict(size=13, color="#0a101e"),
            marker=dict(line=dict(color="#0a101e", width=3)),
            hovertemplate="%{label}<br>%{value:,} records<extra></extra>")
        fig.add_annotation(text=f"<b>{total_records:,}</b><br>records",
                           showarrow=False, font=dict(size=16, color=TEXT))
        chart_card("Audience Mix by Device",
                   tidy(fig, height=380, legend=True), VIOLET)

    section("Spend vs Return", ORANGE,
            "How much budget each channel absorbs and what it returns.")
    s1, s2 = st.columns(2)
    with s1:
        by_channel = channel_summary.sort_values("revenue", ascending=False)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=by_channel["channel"], y=by_channel["budget"],
                             name="Budget", marker_color=BLUE,
                             hovertemplate="%{x}<br>Budget $%{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Bar(x=by_channel["channel"], y=by_channel["revenue"],
                             name="Revenue", marker_color=LIME,
                             hovertemplate="%{x}<br>Revenue $%{y:,.0f}<extra></extra>"))
        fig.update_layout(barmode="group", bargap=0.3)
        fig.update_xaxes(showgrid=False, type="category")
        fig.update_yaxes(tickprefix="$", tickformat=".2s")
        chart_card("Budget vs Revenue by Channel",
                   tidy(fig, height=360, legend=True), ORANGE)
    with s2:
        chart_card("Return on Budget by Campaign",
                   ranked_bar(campaign_summary, "campaign_type", "roas",
                              ORANGE, ".2f", "Revenue per $1 of budget"),
                   ORANGE, "Revenue earned for every $1 of budget.")

    section("Regional Performance", LIME,
            "Conversion efficiency next to revenue contribution.")
    r1, r2 = st.columns(2)
    with r1:
        chart_card("Conversion Rate by Region",
                   ranked_bar(region_summary, "region", "conversion_rate",
                              LIME, ".1%", "Conversion rate"), LIME)
    with r2:
        chart_card("Revenue by Region",
                   ranked_bar(region_summary, "region", "revenue",
                              ORANGE, "$.3s", "Revenue"), ORANGE)

    st.download_button("Download filtered data",
                       filtered.to_csv(index=False).encode("utf-8"),
                       "marketing_filtered.csv", "text/csv")

# ---- PART 6: Page 2 - Performance Analytics -------------------------
elif page == "Performance Analytics":
    banner("Performance Analytics",
           "Explore segments and compare campaign outcomes across the "
           "selected data.", filter_chips)

    if filtered.empty:
        st.warning("Your filters currently select no records. "
                   "Adjust the sidebar filters.")
        st.stop()

    tab1, tab2, tab3 = st.tabs(
        ["Segment Comparisons", "Budget & Discount", "Data Explorer"])

    with tab1:
        section("Channels and Age Groups", CYAN,
                "Bubble size shows revenue; position shows scale and "
                "conversion rate.")
        a, b = st.columns(2)
        with a:
            group = filtered.groupby("channel", as_index=False).agg(
                records=("conversion", "size"),
                conversions=("conversion", "sum"),
                revenue=("revenue", "sum"))
            group["conversion_rate"] = group["conversions"] / group["records"]
            fig = px.scatter(group, x="records", y="conversion_rate",
                             size="revenue", color="channel",
                             hover_name="channel", size_max=48,
                             color_discrete_sequence=PALETTE,
                             labels={"records": "Number of records",
                                     "conversion_rate": "Conversion rate",
                                     "revenue": "Revenue"})
            fig.update_traces(marker=dict(
                line=dict(color="rgba(255,255,255,0.6)", width=2), opacity=0.9))
            chart_card("Channel: Scale vs Conversion Rate",
                       tidy(fig, height=380, legend=True, percent=True), CYAN)
        with b:
            age_group = pd.cut(filtered["age"], bins=[0, 25, 35, 45, 55, 100],
                               labels=["18-25", "26-35", "36-45", "46-55", "56+"])
            age_summary = (filtered.assign(age_group=age_group)
                           .groupby("age_group", observed=False, as_index=False)
                           .agg(conversion_rate=("conversion", "mean")))
            age_summary = age_summary.fillna(0)
            fig = column_bar(age_summary["age_group"].astype(str).tolist(),
                             age_summary["conversion_rate"].tolist(),
                             PINK, ".1%", "Conversion rate")
            chart_card("Conversion Rate by Age Group", fig, PINK)

        section("Campaign type x Channel", VIOLET,
                "Which campaign and channel pairings convert best.")
        pivot = filtered.pivot_table(
            index="campaign_type", columns="channel", values="conversion",
            aggfunc="mean", observed=False)
        chart_card("Conversion-rate matrix", heatmap(pivot, height=380), VIOLET)

        section("Where the Revenue Comes From", AMBER,
                "Larger blocks contribute more revenue.")
        rev_mix = filtered.groupby(["campaign_type", "channel"],
                                   as_index=False)["revenue"].sum()
        rev_mix = rev_mix[rev_mix["revenue"] > 0]
        t1, t2 = st.columns(2)
        with t1:
            if not rev_mix.empty:
                fig = px.treemap(rev_mix, path=["campaign_type", "channel"],
                                 values="revenue", color="campaign_type",
                                 color_discrete_sequence=PALETTE)
                fig.update_traces(
                    marker=dict(line=dict(color="#0a101e", width=3)),
                    textfont=dict(size=13, color="#0a101e"),
                    texttemplate="<b>%{label}</b><br>%{value:$,.0f}")
                chart_card("Revenue Mix: Campaign > Channel",
                           tidy(fig, height=420), AMBER)
        with t2:
            reg_dev = filtered.groupby(["region", "device"],
                                       as_index=False)["conversion"].sum()
            reg_dev = reg_dev[reg_dev["conversion"] > 0]
            if not reg_dev.empty:
                fig = px.sunburst(reg_dev, path=["region", "device"],
                                  values="conversion", color="region",
                                  color_discrete_sequence=PALETTE)
                fig.update_traces(
                    marker=dict(line=dict(color="#0a101e", width=2)),
                    textfont=dict(size=13, color="#0a101e"),
                    hovertemplate="%{label}<br>%{value:,} conversions<extra></extra>")
                chart_card("Conversions: Region > Device",
                           tidy(fig, height=420), LIME)

        section("Customers and Revenue", BLUE,
                "Who the customers are and what a converting customer is worth.")
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(filtered, x="age", nbins=19,
                               color_discrete_sequence=[CYAN],
                               labels={"age": "Age"})
            fig.update_traces(marker_line=dict(color="#0a101e", width=1),
                              hovertemplate="Age %{x}<br>%{y:,} customers<extra></extra>")
            fig.update_layout(bargap=0.05, yaxis_title="Customers")
            chart_card("Age Distribution of the Audience",
                       tidy(fig, height=340), CYAN)
        with c2:
            won = filtered[filtered["conversion"] == 1]
            if not won.empty:
                fig = px.box(won, x="campaign_type", y="revenue",
                             color="campaign_type", points=False,
                             color_discrete_sequence=PALETTE,
                             labels={"campaign_type": "", "revenue": "Revenue"})
                fig.update_yaxes(tickprefix="$")
                chart_card("Revenue per Converting Customer",
                           tidy(fig, height=340), PINK)

    with tab2:
        section("Budget and Discount", CYAN,
                "How conversion changes as spend and discount change.")
        a, b = st.columns(2)
        with a:
            bands = pd.qcut(filtered["budget"], 5, duplicates="drop")
            labels = [f"${iv.left:,.0f}-${iv.right:,.0f}"
                      for iv in bands.cat.categories]
            band_df = (filtered.assign(band=bands)
                       .groupby("band", observed=False, as_index=False)
                       .agg(conversion_rate=("conversion", "mean")))
            fig = column_bar(labels, band_df["conversion_rate"].fillna(0).tolist(),
                             CYAN, ".1%", "Conversion rate")
            chart_card("Conversion Rate by Budget Band", fig, CYAN)
        with b:
            disc = filtered.groupby("discount", as_index=False).agg(
                conversion_rate=("conversion", "mean"))
            fig = px.line(disc, x="discount", y="conversion_rate", markers=True,
                          labels={"discount": "Discount (%)",
                                  "conversion_rate": "Conversion rate"})
            fig.update_traces(
                line=dict(color=PINK, width=3, shape="spline"),
                marker=dict(size=7, color=AMBER, line=dict(color="#0a101e", width=1)),
                fill="tozeroy", fillcolor="rgba(244,114,182,0.16)")
            chart_card("Conversion Rate by Discount",
                       tidy(fig, height=340, percent=True), PINK)

        section("Loyalty and Spend Combined", VIOLET,
                "Repeat buyers, and the budget and discount sweet spot.")
        c, d = st.columns(2)
        with c:
            prev = filtered["previous_purchases"].clip(upper=6)
            prev_df = (filtered.assign(prev=prev)
                       .groupby("prev", as_index=False)
                       .agg(conversion_rate=("conversion", "mean")))
            prev_labels = [f"{int(p)}+" if p >= 6 else f"{int(p)}"
                           for p in prev_df["prev"]]
            fig = column_bar(prev_labels, prev_df["conversion_rate"].tolist(),
                             LIME, ".1%", "Conversion rate")
            chart_card("Conversion Rate by Previous Purchases", fig, LIME)
        with d:
            fig = px.density_heatmap(
                filtered, x="budget", y="discount", z="conversion",
                histfunc="avg", nbinsx=12, nbinsy=10,
                color_continuous_scale=HEAT,
                labels={"budget": "Budget", "discount": "Discount",
                        "conversion": "Conversion rate"})
            fig.update_coloraxes(colorbar=dict(
                orientation="h", thickness=10, len=0.9, y=-0.32,
                tickformat=".0%", tickfont=dict(color=MUTED), title=None))
            fig.update_xaxes(showgrid=False)
            fig.update_yaxes(showgrid=False)
            chart_card("Conversion Rate: Budget x Discount",
                       tidy(fig, height=340, bottom=80), VIOLET)
        st.caption("Charts describe associations in the data. They do not "
                   "prove that budget or discount caused the outcomes.")

    with tab3:
        st.dataframe(filtered.head(1000), width="stretch", hide_index=True)
        st.caption("Showing up to 1,000 rows to keep the browser responsive.")
        st.download_button("Download filtered data",
                           filtered.to_csv(index=False).encode("utf-8"),
                           "marketing_filtered.csv", "text/csv")

# ---- PART 7: Page 3 - AI Campaign Simulator -------------------------
else:
    banner("AI Campaign Simulator",
           "Enter a campaign and customer profile to estimate its "
           "conversion probability with the trained model.")

    section("Build Your Scenario", CYAN,
            "Adjust the inputs; the estimate updates instantly.")
    col1, col2, col3 = st.columns(3)
    with col1:
        age = st.slider("Customer age", 18, 75, 35)
        channel = st.selectbox("Marketing channel", all_channels)
        campaign_type = st.selectbox("Campaign type", all_campaigns)
    with col2:
        device = st.selectbox("Device", sorted(data["device"].unique()))
        region = st.selectbox("Region", all_regions)
        budget = st.slider("Campaign budget (per record)",
                           float(data["budget"].min()),
                           float(data["budget"].max()),
                           float(data["budget"].median()))
    with col3:
        discount = st.slider("Discount (%)",
                             int(data["discount"].min()),
                             int(data["discount"].max()),
                             int(data["discount"].median()))
        previous_purchases = st.slider(
            "Previous purchases",
            int(data["previous_purchases"].min()),
            int(data["previous_purchases"].max()),
            int(data["previous_purchases"].median()))

    inputs = pd.DataFrame([{
        "age": age, "channel": channel, "campaign_type": campaign_type,
        "device": device, "region": region, "budget": budget,
        "discount": discount, "previous_purchases": previous_purchases,
    }])
    probability = float(model.predict_proba(inputs)[0, 1])

    if probability >= 0.70:
        tone, tone_color, tone_text = "HIGH", LIME, "High estimated probability"
    elif probability >= 0.40:
        tone, tone_color, tone_text = "MODERATE", AMBER, \
            "Moderate estimated probability"
    else:
        tone, tone_color, tone_text = "LOWER", ROSE, "Lower estimated probability"

    section("Model Estimate", PINK,
            "The gauge shows your scenario; the curve shows how the "
            "discount would change it.")
    m1, m2 = st.columns([1, 1.4])
    with m1:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f",
                    "font": {"color": tone_color, "size": 46}},
            gauge={"axis": {"range": [0, 100], "tickcolor": MUTED,
                            "tickfont": {"color": MUTED, "size": 11}},
                   "bar": {"color": tone_color, "thickness": 0.35},
                   "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                   "steps": [
                       {"range": [0, 40], "color": "rgba(251,113,133,0.25)"},
                       {"range": [40, 70], "color": "rgba(251,191,36,0.25)"},
                       {"range": [70, 100], "color": "rgba(163,230,53,0.25)"}],
                   "threshold": {"line": {"color": "#ffffff", "width": 4},
                                 "thickness": 0.8, "value": probability * 100}}))
        gauge.update_layout(height=290, autosize=True,
                            margin=dict(l=24, r=24, t=24, b=6),
                            paper_bgcolor="rgba(0,0,0,0)",
                            font=dict(color=TEXT, family=FONT), dragmode=False)
        with st.container(border=True):
            st.markdown(f'<div class="ct" style="--accent:{PINK};">'
                        'Estimated conversion probability</div>',
                        unsafe_allow_html=True)
            st.plotly_chart(gauge, width="stretch", theme=None, config=CONFIG,
                            key="chart_gauge")
            st.markdown(
                f'<div style="text-align:center; padding-bottom:8px;">'
                f'<span class="badge" style="--accent:{tone_color}; '
                f'--glow:{tone_color}88;">{tone}</span>'
                f'<div style="color:#f1f5f9; margin-top:10px;">{tone_text}</div>'
                f'</div>', unsafe_allow_html=True)
    with m2:
        lo, hi = int(data["discount"].min()), int(data["discount"].max())
        sweep_values = np.unique(np.linspace(lo, hi, 15).astype(int))
        sweep = inputs.loc[inputs.index.repeat(len(sweep_values))].copy()
        sweep["discount"] = sweep_values
        sweep["probability"] = model.predict_proba(sweep)[:, 1]

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=sweep["discount"], y=sweep["probability"], mode="lines+markers",
            line=dict(color=CYAN, width=3, shape="spline"),
            marker=dict(size=7, color=PINK, line=dict(color="#0a101e", width=1)),
            fill="tozeroy", fillcolor="rgba(34,211,238,0.14)",
            name="Probability",
            hovertemplate="Discount %{x}%<br>Probability %{y:.1%}<extra></extra>"))
        fig.add_trace(go.Scatter(
            x=[discount], y=[probability], mode="markers",
            marker=dict(size=15, color=AMBER, symbol="diamond",
                        line=dict(color="#ffffff", width=2)),
            name="Your scenario",
            hovertemplate="Your scenario<br>%{y:.1%}<extra></extra>"))
        fig.update_layout(xaxis_title="Discount (%)",
                          yaxis_title="Conversion probability")
        chart_card("What-if: Probability vs Discount",
                   tidy(fig, height=370, legend=True, percent=True), CYAN)

    section("What If You Switched?", VIOLET,
            "Same customer and budget; only the channel or campaign "
            "type changes. Your current choice is highlighted.")

    def what_if(column, options):
        # Predict the same scenario once per option of one column
        rows = inputs.loc[inputs.index.repeat(len(options))].copy()
        rows[column] = list(options)
        rows["probability"] = model.predict_proba(rows)[:, 1]
        return rows[[column, "probability"]]

    w1, w2 = st.columns(2)
    with w1:
        chart_card("Probability by Channel",
                   ranked_bar(what_if("channel", all_channels), "channel",
                              "probability", CYAN, ".1%", "Probability",
                              highlight=channel), CYAN)
    with w2:
        chart_card("Probability by Campaign Type",
                   ranked_bar(what_if("campaign_type", all_campaigns),
                              "campaign_type", "probability", PINK, ".1%",
                              "Probability", highlight=campaign_type), PINK)

    section("Scenario Profile", VIOLET)
    st.dataframe(inputs, width="stretch", hide_index=True)
    st.caption("This probability is a model estimate based on past campaign "
               "data. It is not a guarantee, a causal effect, or a "
               "validated market forecast.")

    with st.expander("How to use the simulator"):
        st.markdown(
            "1. Change one input at a time and note the estimate.\n"
            "2. Keep the first scenario as a baseline.\n"
            "3. Change another input and compare.\n"
            "4. Changing several inputs together makes it harder to "
            "interpret which change drove the difference."
        )
