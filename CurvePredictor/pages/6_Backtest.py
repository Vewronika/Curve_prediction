"""Backtest: score the crash probability against what really happened on many past dates."""
import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from application.backtest import (
    MODEL_LABELS,
    calibration_table,
    estimated_dates,
    list_history_tables,
    load_history_table,
    mode_of,
    model_label,
    probability_columns,
    rows_needed,
    run_live_backtest,
    score_forecasts,
    setup_rows,
    top_risk_dates,
)
from data_acess import provider
from data_acess.db_utils import fetch_all_dataset_names, fetch_companies_by_dataset
from ui import ACCENT, AMBER, GREEN, MUTED, RISK, VIOLET, page_header

MODEL_COLORS = {"mode1": ACCENT, "mode2": VIOLET, "mode1plus": AMBER, "mode2plus": GREEN}
LIVE_RESULT_KEY = "backtest_live_result"
STEP_WORDS = {"1d": "trading days", "1wk": "weeks", "1h": "trading hours"}

page_header(
    "Backtest",
    "Score the crash probability against what really happened on many past dates.",
    eyebrow="Analysis · History",
)

# A run on the Predictor Engine can open this page with its settings filled in.
prefill = st.session_state.pop("backtest_prefill", None)
if prefill:
    st.session_state["bt_source"] = "My portfolio (live market data)"
    for key, value in prefill.items():
        st.session_state[f"bt_{key}"] = value


@st.cache_data(show_spinner="Loading the history table...", max_entries=3)
def _load_table(path: str, modified: float) -> pd.DataFrame:
    return load_history_table(path)


def _number(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    if value == 0:
        return "0"
    if abs(value) < 0.001:
        return f"{value:.1e}"
    return f"{value:.3f}"


def _percent(value: float) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    if 0 < value < 0.0001:
        return f"{value * 100:.1e}%"
    return f"{value * 100:.2f}%"


# ---------------------------------------------------------------- results

def render_results(rows: pd.DataFrame, columns: list[str], *, interval: str, survivorship: bool) -> None:
    """Headline scores, timeline, calibration and top-risk dates for one setup."""
    if rows.empty:
        st.warning("No dates match this setup.")
        return
    first = rows.iloc[0]
    k, k_target, b = int(first["k_active"]), int(first["k_target"]), float(first["b_percent"])
    step_word = STEP_WORDS.get(interval, "steps")

    st.markdown("---")
    st.subheader("How often the event happened")
    st.caption(
        f"The event on each date: at least {k_target} of {int(first['N'])} assets fall to B = {b:g}% "
        f"(after removing their usual trend) within the next {k} {step_word}."
    )
    crash_rate = rows["crash"].mean()
    c1, c2, c3 = st.columns(3)
    c1.metric("Dates checked", f"{len(rows):,}")
    c2.metric("Event happened", f"{int(rows['crash'].sum()):,} times")
    c3.metric("Real frequency", _percent(crash_rate))
    if survivorship:
        st.warning(
            "Survivorship bias: these are today's index members, looked at in the past. Companies that later failed or were removed "
            "are missing, so real crashes were probably more frequent than shown here."
        )

    st.subheader("How good were the forecasts?")
    score_rows = []
    for column in columns:
        scores = score_forecasts(rows[column], rows["crash"])
        score_rows.append({
            "Model": model_label(mode_of(column)),
            "Average forecast": _percent(scores.mean_forecast),
            "Real frequency": _percent(scores.crash_rate),
            "Brier score": _number(scores.brier),
            "Skill vs. average": _number(scores.skill),
            "Ranking (AUC)": _number(scores.auc) if scores.auc is not None else "—",
        })
    st.dataframe(pd.DataFrame(score_rows), hide_index=True, width="stretch")
    with st.expander("What do these numbers mean?"):
        st.markdown(
            "- **Average forecast vs. real frequency:** a well-calibrated model's average probability is close to how often the event really happened.\n"
            "- **Brier score:** the average squared gap between the forecast and the outcome (1 = happened, 0 = did not). Lower is better.\n"
            "- **Skill vs. average:** compares the Brier score with simply always saying the real frequency. "
            "Above 0 means the model beats that; below 0 means always saying the average would have been better. "
            "The average is only known afterwards, so this is a demanding comparison.\n"
            "- **Ranking (AUC):** the chance that a date when the event happened got a higher forecast than a date when it did not. "
            "0.5 is a coin flip, 1.0 is perfect. It measures whether the model knows *when* risk is higher, even if its level is off.\n\n"
            "Neighbouring dates share part of their future window, so they are not independent: treat small differences between models with caution."
        )

    st.subheader("Forecasts over time")
    log_scale = st.toggle("Logarithmic probability axis", value=False, help="Useful when forecasts are very small.")
    figure = go.Figure()
    figure.add_scatter(
        x=rows["cutoff"], y=rows["crash"], yaxis="y2", name="Event happened",
        mode="lines", line=dict(width=0, shape="hv"), fill="tozeroy",
        fillcolor="rgba(217,120,112,0.18)", hoverinfo="skip",
    )
    for column in columns:
        mode = mode_of(column)
        figure.add_scatter(
            x=rows["cutoff"], y=rows[column], mode="lines", name=model_label(mode),
            line=dict(color=MODEL_COLORS.get(mode, MUTED), width=1.6),
            hovertemplate="%{x|%Y-%m-%d}<br>%{y:.3%}<extra>" + model_label(mode) + "</extra>",
        )
    figure.add_hline(y=crash_rate, line_dash="dot", line_color=MUTED,
                     annotation_text="real frequency", annotation_position="top left")
    first_date, last_date = rows["cutoff"].iloc[0], rows["cutoff"].iloc[-1]
    view_start = max(first_date, last_date - pd.DateOffset(years=15))
    figure.update_layout(
        height=480, margin=dict(l=24, r=24, t=40, b=28),
        xaxis=dict(title="Date of the forecast", range=[view_start, last_date],
                   rangeslider=dict(visible=last_date - first_date > pd.Timedelta(days=365 * 15), thickness=0.08)),
        yaxis=dict(title="Crash probability", type="log" if log_scale else "linear",
                   tickformat=".0%" if not log_scale else None),
        yaxis2=dict(overlaying="y", range=[0, 1], visible=False),
        legend=dict(orientation="h", y=1.08),
    )
    st.plotly_chart(figure, width="stretch", theme=None)
    caption = "Red bands mark the dates whose following window really contained the event."
    if view_start > first_date:
        caption += " The chart opens on the last 15 years; drag the bar underneath to see earlier years."
    st.caption(caption)

    st.subheader("Do the probabilities mean what they say?")
    calibration = go.Figure()
    upper = 0.0
    for column in columns:
        table = calibration_table(rows[column], rows["crash"])
        upper = max(upper, table["mean_forecast"].max(), table["observed_rate"].max())
        mode = mode_of(column)
        calibration.add_scatter(
            x=table["mean_forecast"], y=table["observed_rate"], mode="lines+markers",
            name=model_label(mode), line=dict(color=MODEL_COLORS.get(mode, MUTED)),
            customdata=table["dates"],
            hovertemplate="forecast %{x:.2%}<br>happened %{y:.2%}<br>%{customdata} dates<extra></extra>",
        )
    upper = min(1.0, upper * 1.05 + 0.01)
    calibration.add_scatter(x=[0, upper], y=[0, upper], mode="lines", name="perfect",
                            line=dict(color=MUTED, dash="dash"))
    calibration.update_layout(
        height=420, margin=dict(l=24, r=24, t=30, b=28),
        xaxis=dict(title="Average forecast in the group", tickformat=".0%"),
        yaxis=dict(title="How often it really happened", tickformat=".0%"),
    )
    st.plotly_chart(calibration, width="stretch", theme=None)
    st.caption(
        "Dates are split into groups of equal size by forecast. A point above the dashed line means the event "
        "happened more often than the model said (the model underestimated the risk)."
    )

    st.subheader("Highest-risk dates")
    chosen = columns[0] if len(columns) == 1 else st.selectbox(
        "Model", columns, format_func=lambda c: model_label(mode_of(c)), key="bt_top_model"
    )
    top = top_risk_dates(rows, chosen, 10)
    top["cutoff"] = top["cutoff"].dt.strftime("%Y-%m-%d %H:%M" if interval == "1h" else "%Y-%m-%d")
    top[chosen] = top[chosen].map(_percent)
    top["crash"] = top["crash"].map({1: "Yes", 0: "No"})
    top.columns = ["Date", "Forecast", "Assets that reached B", "Needed (k)", "Event happened"]
    st.dataframe(top, hide_index=True, width="stretch")


# ---------------------------------------------------------------- source A: research tables

def research_source() -> None:
    tables = list_history_tables()
    if not tables:
        st.info(
            "No research history tables yet. They are built with `build_history_dataset.py` "
            "(or `run_overnight_builds.ps1`) and saved in `artifacts/history`."
        )
        return
    st.caption(
        "Built from the Ken French data library (CRSP), which includes firms that later failed, "
        "so these results have no survivorship bias."
    )
    choice = st.selectbox("History table", tables, format_func=lambda t: t["label"], key="bt_table")
    path = choice["path"]
    frame = _load_table(str(path), path.stat().st_mtime)

    columns = st.columns(4)
    intervals = sorted(frame["interval"].unique())
    interval = columns[0].selectbox(
        "Sampling interval", intervals, format_func=lambda i: {"1d": "Daily", "1wk": "Weekly"}.get(i, i)
    )
    rows = frame[frame["interval"] == interval]
    portfolios = rows.groupby("portfolio_id")["N"].first().sort_values()
    portfolio = columns[1].selectbox(
        "Portfolio", list(portfolios.index),
        format_func=lambda p: f"All assets (N = {portfolios[p]})" if p == "all" else f"{p} (N = {portfolios[p]})",
    )
    rows = rows[rows["portfolio_id"] == portfolio]
    windows = sorted({(int(a), int(b)) for a, b in zip(rows["k_prior"], rows["k_active"])})
    window = columns[2].selectbox("Windows", windows, format_func=lambda w: f"K_prior = {w[0]}, K = {w[1]}")
    rows = rows[(rows["k_prior"] == window[0]) & (rows["k_active"] == window[1])]
    barrier = columns[3].selectbox("Barrier B", sorted(rows["b_percent"].unique(), reverse=True),
                                   format_func=lambda b: f"{b:g}%")
    rows = rows[np.isclose(rows["b_percent"], barrier)]
    k_values = sorted(rows["k_target"].unique())
    k_target = st.select_slider("Crash count k", options=k_values, value=k_values[0])

    available = [c for c in probability_columns(frame) if frame[c].notna().any()]
    models = st.multiselect("Models", available, default=available,
                            format_func=lambda c: model_label(mode_of(c)), key="bt_research_models")
    if not models:
        st.info("Choose at least one model.")
        return
    selected = setup_rows(frame, interval=interval, portfolio_id=portfolio, k_prior=window[0],
                          k_active=window[1], b_percent=barrier, k_target=k_target)
    render_results(selected, models, interval=interval, survivorship=False)


# ---------------------------------------------------------------- source B: the user's portfolio

def live_source() -> None:
    st.caption(
        "Runs the algorithm on every past date for companies you choose, using Yahoo prices, "
        "and checks what happened after each date."
    )
    universes = fetch_all_dataset_names()
    if not universes:
        st.error("No company universes in the local database. Run `python setup_db.py` first.")
        return
    if st.session_state.get("bt_universe") not in universes:
        st.session_state["bt_universe"] = "S&P 500" if "S&P 500" in universes else universes[0]
    universe = st.selectbox("Market universe", universes, key="bt_universe")
    companies = fetch_companies_by_dataset(universe)
    labels = {row["ticker"]: f"{row['ticker']} - {row['company_name']}" for _, row in companies.iterrows()}
    known = [t for t in st.session_state.get("bt_tickers", []) if t in labels]
    if not known:
        known = list(labels)[:10]
    st.session_state["bt_tickers"] = known
    tickers = st.multiselect("Companies", list(labels), key="bt_tickers", format_func=lambda t: labels[t])

    for key, default in {"bt_interval": "1d", "bt_k_prior": 30, "bt_k": 30, "bt_b_percent": -10.0, "bt_k_target": 3}.items():
        st.session_state.setdefault(key, default)
    st.session_state["bt_b_percent"] = float(st.session_state["bt_b_percent"])
    st.session_state["bt_k_target"] = min(int(st.session_state["bt_k_target"]), max(3, len(tickers)))
    c1, c2, c3, c4, c5 = st.columns(5)
    interval = c1.selectbox("Sampling interval", ["1d", "1wk", "1h"], key="bt_interval",
                            format_func=lambda i: {"1d": "Daily", "1h": "Hourly", "1wk": "Weekly"}[i])
    k_prior = c2.number_input("K_prior (steps)", min_value=2, step=1, key="bt_k_prior")
    k = c3.number_input("K (steps)", min_value=2, step=1, key="bt_k")
    b_percent = c4.number_input("Barrier B (%)", min_value=-99.0, max_value=-0.5, step=1.0, key="bt_b_percent")
    k_target = c5.number_input("Crash count k", min_value=3, max_value=max(3, len(tickers)), step=1, key="bt_k_target")

    today = datetime.date.today()
    default_years = {"1d": 10, "1wk": 20, "1h": 1}[interval]
    d1, d2, d3 = st.columns(3)
    start = d1.date_input("First forecast date", value=today.replace(year=today.year - default_years), key=f"bt_start_{interval}")
    end = d2.date_input("Last date of data", value=today, max_value=today, key="bt_end")
    stride = d3.number_input("Check every … steps", min_value=1, value=max(1, int(k) // 4), step=1, key="bt_stride",
                             help="1 checks every date; larger numbers are faster. Neighbouring dates overlap anyway.")
    if interval == "1h" and (today - start).days > 700:
        st.warning("Yahoo keeps only about 2 years of hourly prices; choose a later first date.")

    modes = st.multiselect("Models", list(MODEL_LABELS), default=["mode1", "mode1plus"],
                           format_func=model_label, key="bt_modes",
                           help="Mode 1+ and 2+ are the research versions with corrected volatility and correlation.")

    try:
        dates = estimated_dates(interval, start, end, int(stride))
    except ValueError as exc:
        st.error(str(exc))
        return
    ready = len(tickers) >= 3 and modes and k_target <= len(tickers)
    st.caption(
        f"About {dates:,} dates × {len(modes)} model(s): roughly {max(1, dates * len(modes) // 40)} s, "
        "longer while the computer is busy with other heavy work."
    )
    if len(tickers) < 3:
        st.info("Choose at least 3 companies.")

    signature = (tuple(tickers), interval, int(k_prior), int(k), float(b_percent), int(k_target),
                 str(start), str(end), int(stride), tuple(modes))
    if st.button("Run backtest", type="primary", disabled=not ready, width="stretch"):
        try:
            with st.status("Running the backtest...", expanded=True) as status:
                st.write("Downloading prices...")
                needed = rows_needed(interval, start, end, int(k_prior), int(k))
                prices, report = provider.get_sliced_portfolio(
                    all_tickers=list(labels), selected_tickers=tickers, end_date=end,
                    interval=interval, required_rows=needed, replace_incomplete=False,
                )
                prices = prices.dropna(how="any")
                if report.get("removed"):
                    st.write("Left out (incomplete history): " + ", ".join(r["ticker"] for r in report["removed"]))
                if prices.shape[1] < max(3, int(k_target)):
                    raise ValueError(f"Only {prices.shape[1]} companies have complete prices for this period; k = {k_target} needs more.")
                st.write(f"Running the algorithm on {prices.shape[1]} companies...")
                bar = st.progress(0.0)
                table = run_live_backtest(
                    prices, k_prior=int(k_prior), k=int(k), k_target=int(k_target), b_percent=float(b_percent),
                    interval=interval, modes=modes, stride=int(stride), start=start,
                    progress=lambda done, total: bar.progress(done / total),
                )
                status.update(label=f"Backtest finished: {len(table):,} dates.", state="complete", expanded=False)
            st.session_state[LIVE_RESULT_KEY] = {"signature": signature, "table": table, "interval": interval}
        except Exception as exc:
            st.error(f"Could not run the backtest: {exc}")
            return

    result = st.session_state.get(LIVE_RESULT_KEY)
    if result is None:
        return
    if result["signature"] != signature:
        st.info("The settings changed since the last run. Press **Run backtest** to update the results below.")
    table = result["table"]
    render_results(table, probability_columns(table), interval=result["interval"], survivorship=True)


source = st.radio(
    "Data",
    ["Research history tables", "My portfolio (live market data)"],
    horizontal=True,
    key="bt_source",
    help="Research tables have no survivorship bias. Your own portfolio uses today's index members.",
)
if source == "Research history tables":
    research_source()
else:
    live_source()
