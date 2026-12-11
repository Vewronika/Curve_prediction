"""GARCH volatility, dynamic correlations, and historical portfolio tail risk."""
from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from data_acess import provider
from econometrics.risk import EconometricRiskResult, analyze_econometric_risk
from ui import DIVERGING, page_header


page_header(
    "Econometric risk analysis",
    "Review conditional stock volatility, changing correlations, and historical portfolio losses.",
    eyebrow="Risk · GARCH · DCC · VaR / ES",
)

context = st.session_state.get("last_prediction_context")
if context is None:
    st.info("Run an analysis in Predictor Engine first to choose the portfolio and date anchor.")
    st.stop()
if context.get("frequency") != "1d":
    st.warning("This first version supports daily observations. Select daily data in Predictor Engine and run again.")
    st.stop()

market_data = context.get("data_source") == "Live Market Data (yfinance)"
if market_data:
    st.info(
        "GARCH estimation uses a longer daily history than the Predictor Engine window. "
        "The model’s K remains the VaR/ES horizon."
    )
else:
    available_rows = len(context["prices"].dropna(axis=0, how="any"))
    if available_rows < 252:
        st.warning(
            f"The uploaded price file has {available_rows} complete observations. "
            "At least 252 are required; upload a longer daily history to run GARCH/DCC-GARCH."
        )
        st.stop()

st.subheader("Analysis setup")
if market_data:
    with st.form("econometric_risk_form"):
        estimation_years = st.select_slider(
            "Historical estimation period",
            options=[1, 2, 3, 5],
            value=2,
            format_func=lambda years: f"{years} year{'s' if years != 1 else ''}",
        )
        submitted = st.form_submit_button("Run econometric analysis", type="primary")
else:
    available_rows = len(context["prices"].dropna(axis=0, how="any"))
    default_rows = min(available_rows, 756)
    with st.form("econometric_risk_form"):
        estimation_rows = st.number_input(
            "Historical estimation period (observations)",
            min_value=252,
            max_value=available_rows,
            value=default_rows,
            step=63,
            help="The uploaded CSV must contain at least 252 complete daily observations.",
        )
        submitted = st.form_submit_button("Run econometric analysis", type="primary")

if submitted:
    st.session_state.pop("econometric_risk_result", None)
    try:
        progress_bar = st.progress(0.0, text="Preparing econometric analysis...")
        with st.status("Preparing history and fitting econometric models...", expanded=True) as status:
            def report_progress(fraction: float, message: str) -> None:
                progress_bar.progress(fraction, text=message)
                status.update(label=message, state="running", expanded=True)

            if market_data:
                requested_rows = int(estimation_years) * 252
                tickers = list(context["prices"].columns)
                status.write(f"Fetching up to {estimation_years} years for {len(tickers)} assets...")
                raw_prices = provider.fetch_stock_data(
                    tickers,
                    context.get("target_date") or date.today(),
                    interval="1d",
                    required_rows=requested_rows,
                )
                minimum_asset_rows = int(np.ceil(requested_rows * 0.80))
                eligible_tickers = [
                    ticker
                    for ticker in raw_prices.columns
                    if int(raw_prices[ticker].notna().sum()) >= minimum_asset_rows
                ]
                dropped_tickers = sorted(set(tickers) - set(eligible_tickers))
                if len(eligible_tickers) < 2:
                    raise ValueError(
                        "Fewer than two assets have enough history for GARCH/DCC estimation."
                    )
                prices = raw_prices[eligible_tickers].dropna(axis=0, how="any").tail(requested_rows)
                if len(prices) < 252:
                    raise ValueError(
                        f"Only {len(prices)} complete common observations remain after "
                        "aligning asset histories; at least 252 are required."
                    )
            else:
                requested_rows = int(estimation_rows)
                prices = context["prices"].dropna(axis=0, how="any").tail(requested_rows)
                dropped_tickers = []

            status.write(
                f"Fitting GARCH(1,1) for {prices.shape[1]} assets over {len(prices)} observations..."
            )
            result = analyze_econometric_risk(
                prices,
                horizon=int(context["k"]),
                progress_callback=report_progress,
            )
            status.update(label="Econometric analysis complete", state="complete", expanded=False)
        progress_bar.progress(1.0, text="Econometric analysis complete")
        st.session_state.econometric_risk_result = {
            "run_id": context["run_id"],
            "result": result,
            "dropped_tickers": dropped_tickers,
            "first_date": str(prices.index.min().date()),
            "last_date": str(prices.index.max().date()),
        }
    except Exception as exc:
        st.error(f"Econometric analysis could not be completed: {exc}")

saved = st.session_state.get("econometric_risk_result")
if saved is not None:
    if saved["run_id"] != context["run_id"]:
        st.info("The Predictor Engine run has changed. Run the econometric analysis again for the new input.")
    else:
        result: EconometricRiskResult = saved["result"]
        if saved["dropped_tickers"]:
            st.warning(
                "Excluded assets with insufficient history: "
                + ", ".join(saved["dropped_tickers"])
            )
        st.caption(
            f"Fitted on {result.observations} complete daily observations, "
            f"{saved['first_date']} through {saved['last_date']}, "
            f"using {result.asset_volatility.shape[0]} assets."
        )

        st.subheader(f"GARCH(1,1) volatility forecast · next {context['k']} observations")
        median_horizon_vol = result.asset_volatility["forecast_horizon_volatility"].median()
        p90_horizon_vol = result.asset_volatility["forecast_horizon_volatility"].quantile(0.90)
        vol_col1, vol_col2, vol_col3 = st.columns(3)
        vol_col1.metric("Median horizon volatility", f"{median_horizon_vol:.2%}")
        vol_col2.metric("90th percentile", f"{p90_horizon_vol:.2%}")
        vol_col3.metric("Assets modeled", result.asset_volatility.shape[0])
        st.dataframe(
            result.asset_volatility.style.format(
                {
                    "current_daily_volatility": "{:.3%}",
                    "forecast_horizon_volatility": "{:.2%}",
                }
            ),
            width="stretch",
        )

        st.subheader("DCC-GARCH conditional correlations")
        corr_col1, corr_col2, corr_col3 = st.columns(3)
        corr_col1.metric("Mean pairwise correlation", f"{result.mean_pairwise_correlation:.3f}")
        corr_col2.metric("90th percentile pairwise correlation", f"{result.p90_pairwise_correlation:.3f}")
        corr_col3.metric("DCC parameters (α, β)", f"{result.dcc_alpha:.3f}, {result.dcc_beta:.3f}")
        heatmap_tickers = result.asset_volatility.head(25).index.tolist()
        heatmap_corr = result.conditional_correlation.loc[heatmap_tickers, heatmap_tickers]
        figure = go.Figure(
            go.Heatmap(
                z=heatmap_corr.to_numpy(),
                x=heatmap_tickers,
                y=heatmap_tickers,
                zmin=-1,
                zmax=1,
                colorscale=DIVERGING,
                colorbar={"title": "Correlation"},
            )
        )
        figure.update_layout(
            title="Latest conditional correlations among the 25 highest-volatility assets",
            height=680,
            margin=dict(l=24, r=24, t=64, b=28),
        )
        st.plotly_chart(figure, width="stretch", theme=None)

        st.subheader(f"Historical equal-weight portfolio VaR / ES · {context['k']}-observation horizon")
        tail_columns = st.columns(4)
        tail_columns[0].metric("95% VaR", f"{result.portfolio_var_95:.2%}")
        tail_columns[1].metric("95% Expected Shortfall", f"{result.portfolio_es_95:.2%}")
        tail_columns[2].metric("99% VaR", f"{result.portfolio_var_99:.2%}")
        tail_columns[3].metric("99% Expected Shortfall", f"{result.portfolio_es_99:.2%}")
        st.caption(
            "VaR/ES use historical rolling K-observation losses of an equal-weight, daily rebalanced "
            "portfolio. These diagnostics are separate from the algorithm’s drift-adjusted B-barrier event probability."
        )

st.divider()
st.caption(
    "GARCH and DCC-GARCH are fitted to daily log returns. Reliable fitting needs a longer history "
    "than the Predictor Engine’s current prior/active windows."
)
