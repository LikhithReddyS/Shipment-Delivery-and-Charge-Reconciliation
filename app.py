from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


st.set_page_config(
    page_title="UC05 | Shipment Intelligence",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "cleaned_outputs"
UNKNOWN_CARRIER = "UNKNOWN CARRIER"
UNKNOWN_STATUS = "STATUS NOT RECORDED"
CURRENCIES = ("INR", "USD")
HUBS = [f"H{number:02d}" for number in range(1, 13)]
TABLE_PAGE_SIZE = 1_000

COLORS = {
    "navy": "#11213D",
    "blue": "#4263EB",
    "cyan": "#1DB7C7",
    "purple": "#845EF7",
    "green": "#15966A",
    "orange": "#F08C32",
    "red": "#E85D75",
    "ink": "#17243A",
    "muted": "#66758B",
    "grid": "#E7ECF3",
    "palette": ["#4263EB", "#1DB7C7", "#845EF7", "#F08C32", "#15966A", "#E85D75"],
}

BASE_COLUMNS = [
    "record_id",
    "shipment_id",
    "contract_id",
    "carrier_id",
    "service_code",
    "zone",
    "dispatch_at",
    "promised_at",
    "delivered_at",
    "shipment_status",
    "weight_kg",
    "charged_amount",
    "currency",
    "origin_hub",
    "destination_hub",
    "delivery_note",
]


def _read_csv(filename: str, *, columns: list[str] | None = None) -> pd.DataFrame | None:
    """Read one of the supplied cleaned exports without changing its source."""
    path = DATA_DIR / filename
    if not path.is_file():
        return None
    options: dict[str, Any] = {"low_memory": False}
    if columns:
        allowed = set(columns)
        options["usecols"] = lambda column: column in allowed
    return pd.read_csv(path, **options)


def _prepare_dataset(frame: pd.DataFrame, *, analysis: bool = False) -> pd.DataFrame:
    """Add dashboard-only normalized fields; exported values stay untouched."""
    result = frame.copy()
    result["_carrier"] = (
        result["carrier_id"]
        .astype("string")
        .str.strip()
        .str.upper()
        .replace("", pd.NA)
        .fillna(UNKNOWN_CARRIER)
    )
    result["_status"] = (
        result["shipment_status"]
        .astype("string")
        .str.strip()
        .str.upper()
        .replace("", pd.NA)
        .fillna(UNKNOWN_STATUS)
    )
    result["_currency"] = (
        result["currency"]
        .astype("string")
        .str.strip()
        .str.upper()
        .replace("", pd.NA)
        .fillna("UNSPECIFIED")
    )
    for column in ("dispatch_at", "promised_at", "delivered_at"):
        if column in result.columns:
            result[f"_{column}_utc"] = pd.to_datetime(
                result[column], errors="coerce", utc=True
            )

    if analysis:
        delivered = result["_status"].eq("DELIVERED")
        result["_delay_hours"] = (
            result["_delivered_at_utc"] - result["_promised_at_utc"]
        ).dt.total_seconds() / 3600
        evaluable = delivered & result["_delay_hours"].notna()
        result["_delivery_result"] = pd.Series(pd.NA, index=result.index, dtype="string")
        result.loc[evaluable & result["_delay_hours"].le(0), "_delivery_result"] = "ON_TIME"
        result.loc[evaluable & result["_delay_hours"].gt(0), "_delivery_result"] = "LATE"
    return result


@st.cache_resource(show_spinner="Loading cleaned shipment datasets...")
def load_data() -> dict[str, Any]:
    """Load attached clean exports and derive display metrics in memory."""
    files = {
        "analysis": "UC05_cleaned_analysis.csv",
        "report": "UC05_cleaning_report.csv",
        "invalid": "UC05_invalid_measurements.csv",
        "conflicts": "UC05_conflicting_versions.csv",
    }
    data: dict[str, Any] = {}
    for key, filename in files.items():
        frame = _read_csv(filename)
        if frame is not None and key in ("analysis", "full", "invalid", "conflicts"):
            frame = _prepare_dataset(frame, analysis=key == "analysis")
        data[key] = frame
    data["full"] = None
    return data


@st.cache_resource(show_spinner="Loading full shipment records...")
def _load_full_dataset() -> pd.DataFrame | None:
    frame = _read_csv("UC05_cleaned_full_dataset.csv")
    return None if frame is None else _prepare_dataset(frame)


def _report_lookup(report: pd.DataFrame | None, metric: str) -> int | None:
    if report is None or not {"metric", "value"}.issubset(report.columns):
        return None
    values = report.loc[report["metric"] == metric, "value"]
    if values.empty:
        return None
    numeric = pd.to_numeric(values, errors="coerce").dropna()
    return None if numeric.empty else int(numeric.iloc[0])


def _rate(frame: pd.DataFrame) -> float | None:
    if "_delivery_result" not in frame.columns:
        return None
    outcomes = frame["_delivery_result"].dropna()
    if outcomes.empty:
        return None
    return float(outcomes.eq("ON_TIME").mean() * 100)


def _filter_frame(frame: pd.DataFrame | None, filters: dict[str, Any]) -> pd.DataFrame:
    """Apply the shared sidebar controls where a source has the corresponding fields."""
    if frame is None:
        return pd.DataFrame()
    result = frame
    for key, column in (
        ("carrier", "_carrier"),
        ("service", "service_code"),
        ("status", "_status"),
        ("currency", "_currency"),
    ):
        value = filters.get(key, "All")
        if value != "All" and column in result.columns:
            result = result.loc[result[column].astype(str) == value]

    hub = filters.get("hub", "All")
    if hub != "All":
        matching_columns = [
            column
            for column in ("origin_hub", "destination_hub")
            if column in result.columns
        ]
        if matching_columns:
            mask = pd.Series(False, index=result.index)
            for column in matching_columns:
                mask |= result[column].fillna("").astype(str) == hub
            result = result.loc[mask]

    date_range = filters.get("dispatch_dates")
    if (
        date_range
        and len(date_range) == 2
        and filters.get("dispatch_dates_active", True)
        and "_dispatch_at_utc" in result.columns
    ):
        dispatch = result["_dispatch_at_utc"]
        start = pd.Timestamp(date_range[0], tz="UTC")
        end = pd.Timestamp(date_range[1], tz="UTC") + pd.Timedelta(days=1) - pd.Timedelta(microseconds=1)
        result = result.loc[dispatch.notna() & dispatch.between(start, end)]

    search = filters.get("search", "").strip().casefold()
    if search:
        id_columns = [column for column in ("shipment_id", "record_id") if column in result.columns]
        if id_columns:
            mask = pd.Series(False, index=result.index)
            for column in id_columns:
                mask |= result[column].fillna("").astype(str).str.casefold().str.contains(
                    search, regex=False
                )
            result = result.loc[mask]
    return result.copy()


def _sidebar_filters(data: dict[str, Any]) -> dict[str, Any]:
    analysis = data["analysis"]
    st.sidebar.markdown(
        """
        <div class="brand">
          <div class="brand-icon">UC</div>
          <div><div class="brand-title">SHIPMENT INTELLIGENCE</div>
          <div class="brand-subtitle">UC05 · DELIVERY & CHARGES</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if analysis is None:
        st.sidebar.error("Cleaned analysis CSV not found in cleaned_outputs.")
        return {}

    def options(column: str, normalized: str | None = None) -> list[str]:
        target = normalized or column
        if target not in analysis.columns:
            return []
        return sorted(analysis[target].dropna().astype(str).unique())

    st.sidebar.markdown("#### Refine results")
    carrier = st.sidebar.selectbox(
        "Carrier", ["All"] + options("carrier_id", "_carrier"), key="filter_carrier"
    )
    service = st.sidebar.selectbox(
        "Service", ["All"] + options("service_code"), key="filter_service"
    )
    status = st.sidebar.selectbox(
        "Status", ["All"] + options("shipment_status", "_status"), key="filter_status"
    )
    currency = st.sidebar.selectbox(
        "Currency", ["All"] + options("currency", "_currency"), key="filter_currency"
    )
    hubs = sorted(set(options("origin_hub") + options("destination_hub")))
    hub = st.sidebar.selectbox("Hub", ["All"] + hubs, key="filter_hub")

    dates = analysis.get("_dispatch_at_utc", pd.Series(dtype="datetime64[ns, UTC]")).dropna()
    dispatch_dates = None
    dispatch_dates_active = False
    if not dates.empty:
        min_date, max_date = dates.min().date(), dates.max().date()
        selected_dates = st.sidebar.date_input(
            "Dispatch dates · UTC",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            key="filter_dispatch_dates",
        )
        if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
            dispatch_dates = (selected_dates[0], selected_dates[1])
            dispatch_dates_active = dispatch_dates != (min_date, max_date)

    search = st.sidebar.text_input(
        "Find shipment or record", placeholder="e.g. SH0123456", key="global_search"
    )
    st.sidebar.divider()
    st.sidebar.caption("Values shown are sourced from the supplied cleaned CSV exports.")
    return {
        "carrier": carrier,
        "service": service,
        "status": status,
        "currency": currency,
        "hub": hub,
        "dispatch_dates": dispatch_dates,
        "dispatch_dates_active": dispatch_dates_active,
        "search": search,
    }


def _inject_styles() -> None:
    st.markdown(
        """
        <style>
        :root { --ink:#17243a; --muted:#66758b; --line:#e7ecf3; }
        [data-testid="stAppViewContainer"] {
            background: radial-gradient(ellipse at 85% 0%, #edf2ff 0, #f7f9fc 38%, #f7f9fc 100%);
        }
        .block-container { padding-top:1.55rem; padding-bottom:2.4rem; max-width:1500px; }
        [data-testid="stSidebar"] {
            background:linear-gradient(180deg,#ffffff 0%,#f0f4fc 100%);
            border-right:1px solid #e3e9f2;
        }
        [data-testid="stSidebar"] * { color:#263750; }
        [data-testid="stSidebar"] [data-baseweb="select"] div { color:#18263c; }
        [data-testid="stSidebar"] input { color:#18263c; }
        [data-testid="stSidebar"] hr { border-color:#dbe3ee; }
        h1,h2,h3 { color:#17243a; letter-spacing:-.025em; }
        .brand { display:flex;align-items:center;gap:12px;padding:8px 0 24px; }
        .brand-icon { display:flex;align-items:center;justify-content:center;width:42px;height:42px;
          border-radius:14px;background:linear-gradient(135deg,#597bff,#22c5c7);
          color:#fff;font-weight:800;font-size:15px;box-shadow:0 7px 18px #4263eb25; }
        .brand-title { color:#1b2b45;font-size:11px;letter-spacing:.13em;font-weight:800; }
        .brand-subtitle { color:#718096;font-size:10px;letter-spacing:.10em;margin-top:3px; }
        .hero { border-radius:24px;padding:26px 30px;margin:2px 0 20px;
          background:linear-gradient(118deg,#4263eb 0%,#4f74ed 52%,#7654d8 100%);
          color:#fff;box-shadow:0 16px 40px rgba(37,65,123,.18);position:relative;overflow:hidden; }
        .hero:after { content:"";position:absolute;width:270px;height:270px;right:-50px;top:-150px;
          border:1px solid rgba(255,255,255,.17);border-radius:50%;
          box-shadow:0 0 0 28px rgba(255,255,255,.035),0 0 0 58px rgba(255,255,255,.03); }
        .hero-kicker { text-transform:uppercase;letter-spacing:.14em;font-size:10px;
          font-weight:800;color:#b8d7ff;margin-bottom:8px; }
        .hero-title { font-size:29px;font-weight:760;letter-spacing:-.04em;line-height:1.18;color:#fff; }
        .hero-copy { color:#d5e0f6;font-size:13px;margin-top:8px;max-width:740px; }
        .hero-pill { display:inline-block;margin-top:15px;padding:6px 11px;border-radius:20px;
          background:#ffffff20;border:1px solid #ffffff35;font-size:11px;color:#fff; }
        .metric-card { background:#fff;border:1px solid #e8edf5;border-radius:17px;padding:17px 18px;
          min-height:110px;box-shadow:0 5px 16px rgba(29,48,80,.035); }
        .metric-label { color:#718096;font-size:10px;font-weight:700;letter-spacing:.04em;text-transform:uppercase; }
        .metric-value { color:#182842;font-size:23px;font-weight:760;letter-spacing:-.04em;margin-top:8px;white-space:nowrap; }
        .metric-note { color:#8290a4;font-size:11px;margin-top:2px; }
        .section-eyebrow { color:#77859b;font-size:10px;font-weight:800;letter-spacing:.12em;text-transform:uppercase; }
        .carrier-card { height:130px;border-radius:18px;border:1px solid #e5eaf2;background:#fff;
          padding:16px;box-shadow:0 8px 20px rgba(29,48,80,.045); }
        .carrier-icon { width:34px;height:34px;display:flex;align-items:center;justify-content:center;
          background:#edf2ff;color:#4263eb;border-radius:12px;font-size:17px; }
        .carrier-name { color:#1b2b45;font-weight:750;font-size:16px;margin-top:10px; }
        .carrier-caption { color:#8390a3;font-size:11px;margin-top:3px; }
        .hint { color:#78869b;font-size:12px; }
        [data-testid="stMetric"] { background:#fff;border:1px solid #e8edf5;border-radius:15px;padding:13px 15px; }
        [data-testid="stMetricLabel"] p { color:#75839a;font-size:11px;font-weight:700;text-transform:uppercase; }
        [data-testid="stMetricValue"] { color:#17243a;font-size:25px; }
        div[data-testid="stDataFrame"] { border:1px solid #e5eaf2;border-radius:12px;overflow:hidden; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _hero(title: str, copy: str, *, pill: str = "CLEANED ANALYSIS") -> None:
    st.markdown(
        f"""
        <div class="hero">
          <div class="hero-kicker">UC05 · Logistics operations</div>
          <div class="hero-title">{html.escape(title)}</div>
          <div class="hero-copy">{html.escape(copy)}</div>
          <div class="hero-pill">{html.escape(pill)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _metric_card(label: str, value: str, note: str, accent: str) -> None:
    st.markdown(
        f"""
        <div class="metric-card" style="border-top:3px solid {accent}">
          <div class="metric-label">{html.escape(label)}</div>
          <div class="metric-value">{html.escape(value)}</div>
          <div class="metric-note">{html.escape(note)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _chart(fig: go.Figure, key: str, *, height: int | None = None) -> Any:
    fig.update_layout(
        clickmode="event+select",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, Segoe UI, sans-serif", color=COLORS["ink"], size=12),
        margin=dict(l=12, r=12, t=46, b=14),
        legend=dict(orientation="h", y=1.1, x=0),
        hoverlabel=dict(bgcolor="#14223c", font_color="white"),
    )
    fig.update_xaxes(showgrid=False, linecolor=COLORS["grid"])
    fig.update_yaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["grid"])
    if height:
        fig.update_layout(height=height)
    return st.plotly_chart(
        fig,
        width="stretch",
        key=key,
        on_select="rerun",
        selection_mode="points",
        config={"displayModeBar": False},
    )


def _clicked(event: Any, *, axis: str = "x") -> Any | None:
    try:
        points = event.selection.points
        if not points:
            return None
        return points[0].get(axis)
    except (AttributeError, TypeError, IndexError):
        return None


def _clear_selection(state_key: str) -> None:
    if st.button("Clear selection", key=f"clear_{state_key}"):
        st.session_state.pop(state_key, None)
        st.rerun()


def _table(
    frame: pd.DataFrame,
    *,
    name: str,
    key: str,
    download_frame: pd.DataFrame | None = None,
    selection: bool = False,
    height: int = 380,
) -> list[int]:
    """Display a filtered table with a downloadable CSV and optional row selection."""
    visible = frame.drop(
        columns=[column for column in frame if column.startswith("_")],
        errors="ignore",
    )
    download_source = download_frame if download_frame is not None else frame
    downloadable = download_source.drop(
        columns=[column for column in download_source if column.startswith("_")],
        errors="ignore",
    )
    st.download_button(
        "↓  Download filtered CSV",
        data=downloadable.to_csv(index=False).encode("utf-8"),
        file_name=f"{name}.csv",
        mime="text/csv",
        key=f"download_{key}",
    )
    if visible.empty:
        st.info("No rows match the current filters.")
        return []
    if not selection:
        st.dataframe(visible, width="stretch", height=height, hide_index=True)
        return []
    event = st.dataframe(
        visible,
        width="stretch",
        height=height,
        hide_index=True,
        on_select="rerun",
        selection_mode="single-row",
        key=f"select_{key}",
    )
    try:
        return list(event.selection.rows)
    except (AttributeError, TypeError):
        return []


def _deliveries(frame: pd.DataFrame) -> pd.DataFrame:
    if "_delivery_result" not in frame.columns:
        return frame.iloc[0:0]
    return frame.loc[frame["_delivery_result"].notna()].copy()


def _status_mix(frame: pd.DataFrame, *, title: str, key: str) -> Any:
    if frame.empty:
        st.info("No status data matches the current filters.")
        return None
    counts = frame["_status"].value_counts().rename_axis("Status").reset_index(name="Shipments")
    fig = px.bar(
        counts,
        x="Shipments",
        y="Status",
        orientation="h",
        color="Status",
        color_discrete_sequence=COLORS["palette"],
        title=title,
        text_auto=".2s",
    )
    fig.update_layout(showlegend=False, xaxis_title="Shipments", yaxis_title="")
    return _chart(fig, key, height=330)


def _delay_histogram(frame: pd.DataFrame, *, title: str, key: str) -> None:
    delays = _deliveries(frame)
    if delays.empty:
        st.info("No timestamp-valid delivered shipments match the current filters.")
        return
    fig = px.histogram(
        delays,
        x="_delay_hours",
        color="_delivery_result",
        nbins=36,
        color_discrete_map={"ON_TIME": COLORS["green"], "LATE": COLORS["red"]},
        labels={"_delay_hours": "Hours after / before promise", "_delivery_result": "Outcome"},
        title=title,
        hover_data=[
            column
            for column in ("shipment_id", "_carrier", "origin_hub", "destination_hub")
            if column in delays.columns
        ],
    )
    fig.add_vline(x=0, line_dash="dash", line_color="#52627a")
    _chart(fig, key, height=330)


def _filter_note() -> None:
    st.caption(
        "Analysis uses the supplied conflict-free cleaned-analysis CSV. "
        "Dashboard-only carrier/status labels are normalized for consistent grouping."
    )


def render_overview(data: dict[str, Any], filters: dict[str, Any]) -> None:
    analysis = _filter_frame(data["analysis"], filters)
    valid_deliveries = _deliveries(analysis)
    rate = _rate(valid_deliveries)
    original_rows = _report_lookup(data["report"], "Original rows")
    clean_rows = _report_lookup(data["report"], "Clean conflict-free analysis rows")
    total_rows = len(analysis)
    _hero(
        "A clearer view of every shipment",
        "Explore delivery performance, route reliability and recorded charges from the cleaned, conflict-free dataset.",
        pill=f"{total_rows:,} ROWS IN CURRENT VIEW · CSV VALUES PRESERVED",
    )

    card_columns = st.columns(5)
    metrics = [
        ("Clean analysis rows", f"{total_rows:,}", f"of {original_rows or 0:,} original rows", COLORS["blue"]),
        ("Evaluable deliveries", f"{len(valid_deliveries):,}", "Delivered with valid promise and delivery times", COLORS["cyan"]),
        ("On-time delivery", f"{rate:.2f}%" if rate is not None else "—", "On time among evaluable deliveries", COLORS["green"]),
        ("Late deliveries", f"{int(valid_deliveries['_delivery_result'].eq('LATE').sum()):,}", "Evaluable shipments delivered after promise", COLORS["orange"]),
        ("Carriers in view", f"{analysis['_carrier'].nunique():,}", "Including unknown carrier where applicable", COLORS["purple"]),
    ]
    for column, metric in zip(card_columns, metrics):
        with column:
            _metric_card(*metric)
    st.markdown("")
    _filter_note()

    left, right = st.columns([1.45, 1])
    with left:
        if analysis.empty:
            st.info("No shipments match the selected filters.")
        else:
            monthly = analysis.loc[analysis["_dispatch_at_utc"].notna()].copy()
            monthly["Month"] = monthly["_dispatch_at_utc"].dt.strftime("%Y-%m")
            trend = monthly.groupby("Month", as_index=False).agg(Shipments=("record_id", "size"))
            fig = px.area(
                trend,
                x="Month",
                y="Shipments",
                title="Shipment volume · dispatch month (UTC)",
                markers=True,
                color_discrete_sequence=[COLORS["blue"]],
            )
            fig.update_traces(line=dict(width=3), fillcolor="rgba(66,99,235,.10)")
            _chart(fig, "overview_volume", height=360)
    with right:
        _status_mix(analysis, title="Shipment status mix", key="overview_status")

    lower_left, lower_right = st.columns([1.1, 1.35])
    with lower_left:
        if not valid_deliveries.empty:
            service = valid_deliveries.groupby("service_code", dropna=False).agg(
                Evaluated=("_delivery_result", "size"),
                On_time=("_delivery_result", lambda values: values.eq("ON_TIME").sum()),
            ).reset_index()
            service["On-time rate"] = service["On_time"] / service["Evaluated"] * 100
            fig = px.bar(
                service,
                x="service_code",
                y="On-time rate",
                color="service_code",
                text=service["On-time rate"].map(lambda value: f"{value:.1f}%"),
                color_discrete_sequence=[COLORS["blue"], COLORS["cyan"]],
                title="On-time delivery by service",
                hover_data={"Evaluated": True, "On_time": True, "On-time rate": ":.2f"},
            )
            fig.update_layout(showlegend=False, xaxis_title="Service", yaxis_title="On-time rate (%)")
            _chart(fig, "overview_service_rate", height=330)
        else:
            st.info("No timestamp-valid deliveries match the current filters.")
    with lower_right:
        if not valid_deliveries.empty:
            valid_deliveries = valid_deliveries.copy()
            valid_deliveries["Route"] = (
                valid_deliveries["origin_hub"].fillna("—")
                + " → "
                + valid_deliveries["destination_hub"].fillna("—")
            )
            routes = valid_deliveries.groupby("Route").agg(
                Evaluated=("_delivery_result", "size"),
                On_time=("_delivery_result", lambda values: values.eq("ON_TIME").sum()),
            ).reset_index()
            routes["On-time rate"] = routes["On_time"] / routes["Evaluated"] * 100
            routes = routes.sort_values(["Evaluated", "On-time rate"], ascending=[False, False]).head(8)
            fig = px.bar(
                routes.sort_values("On-time rate"),
                x="On-time rate",
                y="Route",
                orientation="h",
                color="On-time rate",
                color_continuous_scale=["#f28a78", "#f7c75e", "#36b990"],
                title="Most-travelled routes · on-time performance",
                hover_data={"Evaluated": True, "On_time": True, "On-time rate": ":.2f"},
            )
            fig.update_layout(coloraxis_showscale=False, xaxis_title="On-time rate (%)", yaxis_title="")
            _chart(fig, "overview_routes", height=360)
        else:
            st.info("No timestamp-valid route deliveries match the current filters.")

    if data["report"] is not None:
        with st.expander("How this cleaned view was prepared"):
            st.markdown(
                f"The dashboard reads **{clean_rows or 0:,} conflict-free analysis rows** "
                "from `UC05_cleaned_analysis.csv`. It derives delivery outcome only when "
                "status is DELIVERED and both promised/delivered timestamps parse: "
                "delivery at or before promise is on time; later delivery is late. "
                "No source CSV values are rewritten."
            )


def _carrier_summary(frame: pd.DataFrame) -> pd.DataFrame:
    deliveries = _deliveries(frame)
    if deliveries.empty:
        return pd.DataFrame(columns=["Carrier", "Evaluated", "On time", "Late", "On-time rate"])
    grouped = deliveries.groupby("_carrier", dropna=False).agg(
        Evaluated=("_delivery_result", "size"),
        On_time=("_delivery_result", lambda values: values.eq("ON_TIME").sum()),
        Late=("_delivery_result", lambda values: values.eq("LATE").sum()),
    ).reset_index(names="Carrier")
    grouped["On-time rate"] = grouped["On_time"] / grouped["Evaluated"] * 100
    return grouped


def render_carriers(data: dict[str, Any], filters: dict[str, Any]) -> None:
    frame = _filter_frame(data["analysis"], filters)
    _hero(
        "Carrier performance",
        "Compare on-time service across carriers, then open a carrier to inspect service mix, delays, statuses and charges.",
        pill="SELECT A CARRIER CARD TO EXPLORE",
    )
    _filter_note()
    summary = _carrier_summary(frame)
    if summary.empty:
        st.info("No timestamp-valid delivered shipments match the current filters.")
        return
    summary = summary.sort_values("Carrier").reset_index(drop=True)
    cols = st.columns(min(4, max(1, len(summary))))
    for position, row in summary.iterrows():
        carrier = str(row["Carrier"])
        rate = float(row["On-time rate"])
        badge_color = COLORS["green"] if rate >= 70 else COLORS["orange"] if rate >= 60 else COLORS["red"]
        with cols[position % len(cols)]:
            st.markdown(
                f"""
                <div class="carrier-card">
                  <div class="carrier-icon">▦</div>
                  <div class="carrier-name">{html.escape(carrier)}</div>
                  <div class="carrier-caption">{int(row['Evaluated']):,} evaluated ·
                    <b style="color:{badge_color}">{rate:.2f}% on time</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(f"Explore {carrier}", key=f"open_carrier_{carrier}", use_container_width=True):
                st.session_state["selected_carrier"] = carrier

    selected = st.session_state.get("selected_carrier")
    if not selected or selected not in summary["Carrier"].astype(str).tolist():
        st.info("Choose a carrier card to open its performance details.")
        return
    carrier_rows = frame.loc[frame["_carrier"] == selected]
    deliveries = _deliveries(carrier_rows)
    st.divider()
    title_col, clear_col = st.columns([5, 1])
    title_col.subheader(f"{selected} · carrier detail")
    with clear_col:
        _clear_selection("selected_carrier")

    rate = _rate(deliveries)
    kpi_cols = st.columns(4)
    for col, label, value in zip(
        kpi_cols,
        ("Evaluated deliveries", "On-time rate", "Late deliveries", "Analysis shipments"),
        (
            f"{len(deliveries):,}",
            f"{rate:.2f}%" if rate is not None else "—",
            f"{int(deliveries['_delivery_result'].eq('LATE').sum()):,}",
            f"{len(carrier_rows):,}",
        ),
    ):
        col.metric(label, value)

    detail_left, detail_right = st.columns(2)
    with detail_left:
        if not deliveries.empty:
            service = deliveries.groupby("service_code", dropna=False).agg(
                Evaluated=("_delivery_result", "size"),
                On_time=("_delivery_result", lambda values: values.eq("ON_TIME").sum()),
            ).reset_index()
            service["On-time rate"] = service["On_time"] / service["Evaluated"] * 100
            fig = px.bar(
                service,
                x="service_code",
                y="On-time rate",
                color="service_code",
                text=service["On-time rate"].map(lambda value: f"{value:.1f}%"),
                title="EXP vs STD · on-time rate",
                color_discrete_sequence=[COLORS["blue"], COLORS["cyan"]],
                hover_data={"Evaluated": True, "On_time": True, "On-time rate": ":.2f"},
            )
            fig.update_layout(showlegend=False, xaxis_title="Service", yaxis_title="On-time (%)")
            _chart(fig, f"carrier_service_{selected}", height=340)
    with detail_right:
        _status_mix(carrier_rows, title="Carrier status mix", key=f"carrier_status_{selected}")
    _delay_histogram(deliveries, title="Delivery delay · hours vs promise", key=f"carrier_delay_{selected}")

    st.markdown("#### Recorded charge profile · currencies stay separate")
    tabs = st.tabs(list(CURRENCIES))
    for tab, currency in zip(tabs, CURRENCIES):
        with tab:
            charges = carrier_rows.loc[
                (carrier_rows["_currency"] == currency)
                & pd.to_numeric(carrier_rows["charged_amount_clean"], errors="coerce").notna()
            ]
            amounts = pd.to_numeric(charges["charged_amount_clean"], errors="coerce")
            if amounts.empty:
                st.info(f"No usable {currency} charges for this carrier in the current view.")
            else:
                metrics = st.columns(4)
                for col, label, value in zip(
                    metrics,
                    ("Shipments", "Total recorded", "Median", "Average"),
                    (len(amounts), amounts.sum(), amounts.median(), amounts.mean()),
                ):
                    col.metric(label, f"{value:,.2f}" if label != "Shipments" else f"{value:,}")
                fig = px.box(
                    charges.assign(_amount=amounts),
                    y="_amount",
                    points="outliers",
                    title=f"{currency} charges",
                    labels={"_amount": f"Charge ({currency})"},
                    color_discrete_sequence=[COLORS["purple"]],
                    hover_data=["shipment_id", "service_code"],
                )
                _chart(fig, f"carrier_charge_{selected}_{currency}", height=300)

    if data["invalid"] is not None or data["conflicts"] is not None:
        st.markdown("#### Related data-quality records")
        records: list[pd.DataFrame] = []
        for source in (data["invalid"], data["conflicts"]):
            filtered = _filter_frame(source, filters)
            if not filtered.empty and "_carrier" in filtered.columns:
                records.append(filtered.loc[filtered["_carrier"] == selected])
        if records:
            related = pd.concat(records, ignore_index=True).drop_duplicates(
                subset=["record_id"], keep="first"
            )
            _table(related, name=f"{selected.lower()}_quality_records", key=f"carrier_quality_{selected}")
        else:
            st.info("No related invalid-measurement or conflict records in this view.")


def _route_summary(frame: pd.DataFrame) -> pd.DataFrame:
    deliveries = _deliveries(frame)
    if deliveries.empty:
        return pd.DataFrame(
            columns=["origin_hub", "destination_hub", "Evaluated", "On time", "Late", "On-time rate"]
        )
    routes = deliveries.groupby(["origin_hub", "destination_hub"], dropna=False).agg(
        Evaluated=("_delivery_result", "size"),
        On_time=("_delivery_result", lambda values: values.eq("ON_TIME").sum()),
        Late=("_delivery_result", lambda values: values.eq("LATE").sum()),
    ).reset_index()
    routes["On-time rate"] = routes["On_time"] / routes["Evaluated"] * 100
    return routes


def render_routes(data: dict[str, Any], filters: dict[str, Any]) -> None:
    frame = _filter_frame(data["analysis"], filters)
    routes = _route_summary(frame)
    _hero(
        "Route intelligence",
        "Spot high-performing corridors and routes that may need attention. Select any cell to see its shipment-level detail.",
        pill="12 × 12 ORIGIN / DESTINATION MATRIX",
    )
    _filter_note()
    if routes.empty:
        st.info("No timestamp-valid deliveries are available for this route view.")
        return

    custom = routes[["Evaluated", "On_time", "Late", "On-time rate"]].values.tolist()
    fig = go.Figure(
        go.Scatter(
            x=routes["destination_hub"],
            y=routes["origin_hub"],
            mode="markers",
            marker=dict(
                symbol="square",
                size=29,
                color=routes["On-time rate"],
                colorscale=[[0, "#e97179"], [0.5, "#f5c45e"], [1, "#36b990"]],
                cmin=0,
                cmax=100,
                colorbar=dict(title="On-time %", ticksuffix="%"),
                line=dict(color="white", width=1),
            ),
            customdata=custom,
            hovertemplate=(
                "Origin %{y} → %{x}<br>On-time %{customdata[3]:.2f}%<br>"
                "Evaluated %{customdata[0]:,}<br>On time %{customdata[1]:,}"
                "<br>Late %{customdata[2]:,}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title="On-time rate by route · click a cell",
        height=660,
        xaxis_title="Destination hub",
        yaxis_title="Origin hub",
        xaxis=dict(categoryorder="array", categoryarray=HUBS),
        yaxis=dict(categoryorder="array", categoryarray=HUBS, autorange="reversed"),
    )
    event = _chart(fig, "route_heatmap", height=680)
    point: dict[str, Any] = {}
    try:
        if event.selection.points:
            point = event.selection.points[0]
    except (AttributeError, TypeError):
        pass
    if point and point.get("x") and point.get("y"):
        st.session_state["selected_route"] = (str(point["y"]), str(point["x"]))

    selected = st.session_state.get("selected_route")
    if not selected:
        st.info("Select a route cell to open its delivery details.")
        return
    origin, destination = selected
    matched = routes.loc[
        (routes["origin_hub"] == origin) & (routes["destination_hub"] == destination)
    ]
    if matched.empty:
        st.info(f"No timestamp-valid deliveries for {origin} → {destination} in the current filters.")
        return

    header, clear = st.columns([5, 1])
    header.subheader(f"{origin} → {destination}")
    with clear:
        _clear_selection("selected_route")
    route_row = matched.iloc[0]
    cols = st.columns(4)
    for col, label, key in zip(
        cols,
        ("Evaluated", "On time", "Late", "On-time rate"),
        ("Evaluated", "On_time", "Late", "On-time rate"),
    ):
        value = route_row[key]
        col.metric(label, f"{value:,.2f}%" if key == "On-time rate" else f"{value:,.0f}")

    route_deliveries = _deliveries(frame)
    route_deliveries = route_deliveries.loc[
        (route_deliveries["origin_hub"] == origin)
        & (route_deliveries["destination_hub"] == destination)
    ]
    _delay_histogram(
        route_deliveries,
        title=f"Delay distribution · {origin} to {destination}",
        key=f"route_delay_{origin}_{destination}",
    )
    st.markdown("#### Evaluable shipments")
    _table(route_deliveries, name=f"shipments_{origin.lower()}_{destination.lower()}", key=f"route_table_{origin}_{destination}")


def render_shipments(data: dict[str, Any], filters: dict[str, Any]) -> None:
    frame = _filter_frame(data["analysis"], filters)
    _hero(
        "Shipment explorer",
        "Search by shipment or record ID, filter the cleaned records, and select any row to inspect every supplied field and related version.",
        pill="SEARCH · FILTER · OPEN DETAIL",
    )
    st.info("Overdue not calculated – no reporting cutoff supplied.")
    if frame.empty:
        st.info("No shipments match the current filters.")
        return

    status_counts = frame["_status"].value_counts().rename_axis("Status").reset_index(name="Shipments")
    fig = px.bar(
        status_counts,
        x="Status",
        y="Shipments",
        color="Status",
        title="Shipment status · select a bar to narrow the table",
        color_discrete_sequence=COLORS["palette"],
        text_auto=".2s",
    )
    fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Records")
    event = _chart(fig, "shipment_status_bars", height=310)
    clicked = _clicked(event)
    if clicked:
        st.session_state["selected_status_bar"] = str(clicked)
    chosen_status = st.session_state.get("selected_status_bar")
    if chosen_status:
        top, clear = st.columns([5, 1])
        top.caption(f"Status chart selection: **{chosen_status}**")
        with clear:
            _clear_selection("selected_status_bar")
        frame = frame.loc[frame["_status"] == chosen_status]

    st.markdown("#### Cleaned analysis records")
    page_count = (len(frame) + TABLE_PAGE_SIZE - 1) // TABLE_PAGE_SIZE
    page = st.selectbox(
        "Table page",
        range(1, page_count + 1),
        format_func=lambda value: f"Page {value} of {page_count}",
        key="shipment_table_page",
    )
    start = (page - 1) * TABLE_PAGE_SIZE
    page_frame = frame.iloc[start : start + TABLE_PAGE_SIZE]
    st.caption(
        f"{len(frame):,} records match the current filters. "
        f"Showing {start + 1:,}–{start + len(page_frame):,}; download includes all matches."
    )
    selected_rows = _table(
        page_frame,
        name="filtered_cleaned_shipments",
        key="shipment_table",
        download_frame=frame,
        selection=True,
        height=430,
    )
    if selected_rows and 0 <= selected_rows[0] < len(page_frame):
        st.session_state["selected_shipment"] = str(
            page_frame.iloc[selected_rows[0]].get("shipment_id", "")
        )

    shipment_id = st.session_state.get("selected_shipment")
    if not shipment_id:
        return
    st.divider()
    detail_header, clear = st.columns([5, 1])
    detail_header.subheader(f"Shipment detail · {shipment_id}")
    with clear:
        _clear_selection("selected_shipment")
    full = data["full"] if data["full"] is not None else _load_full_dataset()
    if full is not None:
        records = full.loc[full["shipment_id"].fillna("").astype(str) == shipment_id]
        if records.empty and "record_id" in frame.columns:
            record_id = frame.loc[
                frame["shipment_id"].fillna("").astype(str) == shipment_id, "record_id"
            ].head(1)
            if not record_id.empty:
                records = full.loc[full["record_id"].astype(str) == str(record_id.iloc[0])]
        st.markdown("**All matching cleaned full-dataset records**")
        _table(records, name=f"shipment_{shipment_id}", key="shipment_detail")
    else:
        st.warning("UC05_cleaned_full_dataset.csv is missing.")
    conflict_rows = data["conflicts"]
    if conflict_rows is not None:
        versions = conflict_rows.loc[
            conflict_rows["shipment_id"].fillna("").astype(str) == shipment_id
        ]
        if not versions.empty:
            st.markdown("**Quarantined conflicting versions**")
            _table(versions, name=f"versions_{shipment_id}", key="shipment_versions")
        else:
            st.caption("No quarantined conflicting versions for this shipment ID.")


def render_charges_weights(data: dict[str, Any], filters: dict[str, Any]) -> None:
    frame = _filter_frame(data["analysis"], filters)
    _hero(
        "Charges & parcel weights",
        "Review recorded charge distributions separately by currency and inspect cleaned shipment weights without mixing measurement units.",
        pill="INR AND USD ARE ALWAYS KEPT SEPARATE",
    )
    tabs = st.tabs(list(CURRENCIES))
    for tab, currency in zip(tabs, CURRENCIES):
        with tab:
            charges = frame.loc[
                (frame["_currency"] == currency)
                & pd.to_numeric(frame["charged_amount_clean"], errors="coerce").notna()
            ].copy()
            amounts = pd.to_numeric(charges.get("charged_amount_clean"), errors="coerce")
            st.markdown(f"#### Recorded charges · {currency}")
            if amounts.empty:
                st.info(f"No usable {currency} amounts in the current filtered view.")
            else:
                cols = st.columns(4)
                for col, label, value in zip(
                    cols,
                    ("Shipments with charge", "Total recorded", "Average", "Median"),
                    (len(amounts), amounts.sum(), amounts.mean(), amounts.median()),
                ):
                    col.metric(
                        label,
                        f"{value:,.2f}" if label != "Shipments with charge" else f"{value:,}",
                    )
                charges["_charge_plot"] = amounts
                fig = px.box(
                    charges,
                    y="_charge_plot",
                    points="outliers",
                    title=f"{currency} charge distribution",
                    labels={"_charge_plot": f"Recorded amount ({currency})"},
                    color_discrete_sequence=[COLORS["purple"] if currency == "USD" else COLORS["blue"]],
                    hover_data=["shipment_id", "_carrier", "service_code"],
                )
                _chart(fig, f"charges_box_{currency}", height=370)

                by_service = charges.groupby("service_code")["_charge_plot"].agg(
                    Shipments="count", Average="mean", Median="median"
                ).reset_index()
                fig = px.bar(
                    by_service,
                    x="service_code",
                    y="Average",
                    color="service_code",
                    title=f"Average recorded charge by service · {currency}",
                    color_discrete_sequence=[COLORS["blue"], COLORS["cyan"]],
                    hover_data={"Shipments": True, "Median": ":.2f", "Average": ":.2f"},
                )
                fig.update_layout(showlegend=False, xaxis_title="Service", yaxis_title=f"Average ({currency})")
                _chart(fig, f"charges_service_{currency}", height=310)

    st.divider()
    st.markdown("#### Cleaned weight distribution")
    weights = pd.to_numeric(frame.get("weight_kg_clean"), errors="coerce").dropna()
    if weights.empty:
        st.info("No usable parcel weights match the current filters.")
    else:
        cols = st.columns(4)
        for col, label, value in zip(
            cols,
            ("Measured shipments", "Average weight", "Median weight", "Maximum weight"),
            (len(weights), weights.mean(), weights.median(), weights.max()),
        ):
            col.metric(
                label,
                f"{value:,.2f} kg" if label != "Measured shipments" else f"{value:,}",
            )
        fig = px.histogram(
            frame.assign(_weight_plot=pd.to_numeric(frame["weight_kg_clean"], errors="coerce")),
            x="_weight_plot",
            nbins=35,
            title="Cleaned shipment weight · kilograms",
            labels={"_weight_plot": "Weight (kg)"},
            color_discrete_sequence=[COLORS["cyan"]],
            hover_data=["shipment_id", "_carrier", "service_code"],
        )
        _chart(fig, "weight_histogram", height=350)

    invalid = _filter_frame(data["invalid"], filters)
    if not invalid.empty:
        st.markdown("#### Invalid weight / charge measurements")
        invalid_view = invalid
        if "weight_invalid" in invalid.columns and "charge_invalid" in invalid.columns:
            flag = st.selectbox(
                "Measurement issue",
                ["All issues", "Invalid weight", "Invalid charge"],
                key="measurement_issue",
            )
            if flag == "Invalid weight":
                invalid_view = invalid.loc[invalid["weight_invalid"].astype(bool)]
            elif flag == "Invalid charge":
                invalid_view = invalid.loc[invalid["charge_invalid"].astype(bool)]
        _table(invalid_view, name="filtered_invalid_measurements", key="invalid_measurements")


def render_data_quality(data: dict[str, Any], filters: dict[str, Any]) -> None:
    _hero(
        "Data quality & cleaning",
        "Review the supplied cleaning report and inspect the records set aside for invalid measurements or conflicting shipment versions.",
        pill="TRANSPARENT · AUDITABLE · SOURCE FILES UNCHANGED",
    )
    report = data["report"]
    if report is None or report.empty:
        st.warning("UC05_cleaning_report.csv is missing or empty.")
    else:
        report_display = report.copy()
        report_display["value"] = pd.to_numeric(report_display["value"], errors="coerce")
        funnel_metrics = [
            ("Original rows", "Original rows", COLORS["blue"]),
            ("After exact deduplication", "Rows after removing exact duplicates", COLORS["cyan"]),
            ("Conflict-free analysis", "Clean conflict-free analysis rows", COLORS["green"]),
            ("Quarantined conflict rows", "Quarantined conflicting rows", COLORS["orange"]),
            ("Invalid measurement rows", "Invalid weight and charge rows", COLORS["red"]),
        ]
        cols = st.columns(5)
        for col, (label, metric, accent) in zip(cols, funnel_metrics):
            value = _report_lookup(report, metric)
            with col:
                _metric_card(label, f"{value:,}" if value is not None else "—", "From cleaning report", accent)

        visual = report_display.loc[
            ~report_display["metric"].isin(["Original rows", "Rows after removing exact duplicates"])
        ].sort_values("value", ascending=True)
        fig = px.bar(
            visual,
            x="value",
            y="metric",
            orientation="h",
            color="value",
            color_continuous_scale=["#d9e3ff", "#4263eb"],
            title="Cleaning report · quality counts",
            text=visual["value"].map(lambda value: f"{value:,.0f}"),
            hover_data={"value": ":,"},
        )
        fig.update_layout(coloraxis_showscale=False, xaxis_title="Rows", yaxis_title="")
        _chart(fig, "quality_report_chart", height=400)
        st.caption(
            "Cleaning report counts may overlap; for example, a row can have both an invalid measurement and a missing field."
        )
        with st.expander("Full cleaning report"):
            _table(report, name="cleaning_report", key="cleaning_report")

    invalid = _filter_frame(data["invalid"], filters)
    conflicts = _filter_frame(data["conflicts"], filters)
    tab_invalid, tab_conflicts = st.tabs(["Invalid measurements", "Conflicting versions"])
    with tab_invalid:
        st.markdown("#### Records with invalid weight or charge")
        if invalid.empty:
            st.info("No invalid-measurement records match the current filters.")
        else:
            cols = st.columns(3)
            weight_count = int(invalid.get("weight_invalid", pd.Series(False, index=invalid.index)).fillna(False).astype(bool).sum())
            charge_count = int(invalid.get("charge_invalid", pd.Series(False, index=invalid.index)).fillna(False).astype(bool).sum())
            cols[0].metric("Filtered rows", f"{len(invalid):,}")
            cols[1].metric("Invalid weight flags", f"{weight_count:,}")
            cols[2].metric("Invalid charge flags", f"{charge_count:,}")
            _table(invalid, name="invalid_measurements", key="quality_invalid")
    with tab_conflicts:
        st.markdown("#### Quarantined shipment versions")
        if conflicts.empty:
            st.info("No conflict rows match the current filters.")
        else:
            shipment_count = conflicts["shipment_id"].nunique(dropna=True)
            cols = st.columns(2)
            cols[0].metric("Filtered conflict rows", f"{len(conflicts):,}")
            cols[1].metric("Shipment IDs affected", f"{shipment_count:,}")
            _table(conflicts, name="conflicting_versions", key="quality_conflicts")


PAGES = {
    "Overview": render_overview,
    "Carrier performance": render_carriers,
    "Route intelligence": render_routes,
    "Shipment explorer": render_shipments,
    "Charges & weights": render_charges_weights,
    "Data quality": render_data_quality,
}


def main() -> None:
    _inject_styles()
    data = load_data()
    if data["analysis"] is None:
        st.title("Shipment intelligence")
        st.error(
            "Could not find `cleaned_outputs/UC05_cleaned_analysis.csv`. "
            "Keep the supplied cleaned CSV exports in the project cleaned_outputs folder."
        )
        return

    filters = _sidebar_filters(data)
    page = st.sidebar.radio("Workspace", list(PAGES), key="active_page")
    PAGES[page](data, filters)


if __name__ == "__main__":
    main()
