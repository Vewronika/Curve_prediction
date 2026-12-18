import streamlit as st
import datetime
import math
from uuid import uuid4
from data_acess import provider
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from data_acess.provider import parse_uploaded_csv
from data_acess.db_utils import fetch_all_dataset_names, fetch_companies_by_dataset
from application.backtest import prefill_from_run
from application.model_comparison import compare_models
from application.trained_models import cached_trained_models
from machine_learning.stacking import label as stacking_label
from method import algorithm_fast
from application.outcome import check_market_outcome
from application.pipeline import InsufficientObservationsError, run_prediction
from ui import ACCENT, DIVERGING, MUTED, MUTED_LINE, RISK, page_header, page_link, stepper


def is_positive_whole_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value >= 1
        and float(value).is_integer()
    )


if "step" not in st.session_state:
    st.session_state.step = 1
if "data_source" not in st.session_state:
    st.session_state.data_source = "Live Market Data (yfinance)"

# Streamlit deletes a widget's value after a run in which the widget is not
# drawn. Steps 1 and 2 are not drawn on step 3, so a second run of step 3 (any
# click there) would lose the target date, interval and windows. A plain copy
# is kept when moving to the next step and put back whenever a value is gone.
SAVED_SETTINGS_KEY = "_saved_run_settings"
SETTING_KEYS = (
    "company_range", "ui_company_selection", "replace_incomplete_assets",
    "target_date", "frequency", "advanced_mode", "future_k", "K", "K_prior", "k_target", "b_percent",
)
for _key, _value in st.session_state.get(SAVED_SETTINGS_KEY, {}).items():
    if _key not in st.session_state:
        st.session_state[_key] = _value


def save_settings():
    saved = dict(st.session_state.get(SAVED_SETTINGS_KEY, {}))
    saved.update({key: st.session_state[key] for key in SETTING_KEYS if key in st.session_state})
    st.session_state[SAVED_SETTINGS_KEY] = saved


def sync_data_source():
    st.session_state.data_source = st.session_state._data_source_widget


def next_step():
    save_settings()
    st.session_state.step += 1


def prev_step():
    st.session_state.step -= 1


def edit_settings():
    st.session_state.step = 2


def reset_wizard():
    st.session_state.step = 1

def render_other_models(prices, *, k_prior, k, k_target, b_percent, interval):
    """A compact row with the research modes and the meta-model; returns the meta-model probability."""
    try:
        trained = cached_trained_models()
        comparison = compare_models(prices=prices, k_prior=k_prior, k=k, k_target=k_target,
                                    b_percent=b_percent, frequency=interval, trained=trained)
    except Exception as exc:  # the main result stays valid if the extra models fail
        st.caption(f"Other models could not run: {exc}")
        return None
    values = {e.key: e.probability for e in comparison.estimates}
    st.markdown("**Other models for the same input**")
    cols = st.columns(3)
    cols[0].metric("Mode 1+", f"{values['mode1plus'] * 100:.2f}%",
                   help="Mode 1 with total volatility, trend uncertainty and correlated crashes.")
    if comparison.final is not None:
        cols[1].metric("Meta-model", f"{comparison.final.probability * 100:.2f}%",
                       help="A neural network that combines the algorithm and the ML models, trained on research history.")
    else:
        cols[1].metric("Meta-model", "not trained", help="Train the models in Model Lab.")
    if comparison.recommendation:
        rec = comparison.recommendation
        best = rec["best_model"]
        cols[2].metric(stacking_label(best), f"{values.get(best, float('nan')) * 100:.2f}%",
                       help=f"The most accurate model on past test years for similar setups "
                            f"({rec['size']}, {rec['barrier']}).")
        st.caption(f"{stacking_label(best)} was the most accurate model on past setups like this one "
                   f"({rec['size']}, {rec['barrier']}).")
    for note in comparison.notes:
        st.caption("Note: " + note)
    page_link("pages/3_Model_Comparison.py", "Compare all models for this run", icon=":material/compare_arrows:")
    return comparison.final.probability if comparison.final is not None else None


def render_outcome_card(prices, *, is_market_data, k_prior, k, k_target, b_percent, interval, probability, combined=None):
    """Show whether the forecast event really happened after the target date."""
    st.subheader("What actually happened")
    if not is_market_data:
        st.caption(
            "The outcome check needs live market data, so it is not available for an uploaded CSV."
        )
        return

    steps_word = {"1d": "trading days", "1wk": "weeks", "1h": "trading hours"}.get(interval, "steps")
    st.caption(
        f"The forecast is about the {k} {steps_word} after the target date. Here the app downloads the real prices "
        f"for that period and applies the same rule as the algorithm: an asset counts when its return since the target "
        f"date, minus its normal trend from the prior window, reaches B = {b_percent:g}%."
    )
    try:
        with st.spinner("Downloading prices after the target date..."):
            outcome = check_market_outcome(
                prices, k_prior=k_prior, k=k, k_target=k_target, b_percent=b_percent, interval=interval
            )
    except Exception as exc:  # the main result is still valid; only this check failed
        st.warning(f"Could not check the outcome: {exc}")
        return

    target = outcome.cutoff_date.strftime("%Y-%m-%d")
    last = outcome.last_observed_date
    last_text = last.strftime("%Y-%m-%d") if last is not None else None
    crossed, n = outcome.crash_count, outcome.asset_count
    if outcome.status == "crash":
        first_hit = sorted(outcome.first_crossing.values())[k_target - 1].strftime("%Y-%m-%d")
        st.error(
            f"**The event happened.** {crossed} of {n} assets reached the barrier "
            f"(at least {k_target} needed). The count reached {k_target} on {first_hit}."
        )
    elif outcome.status == "no_crash":
        st.success(
            f"**The event did not happen.** In the {k} {steps_word} after {target} "
            f"(through {last_text}), {crossed} of {n} assets reached the barrier; {k_target} were needed."
        )
    elif outcome.status == "pending":
        st.info(
            f"**Not final yet.** {outcome.steps_observed} of {k} {steps_word} have passed (through {last_text}). "
            f"So far {crossed} of {n} assets reached the barrier; {k_target} are needed. "
            f"The answer is final after {outcome.steps_remaining} more {steps_word}."
        )
    else:
        st.info(
            f"**The forecast period has not started yet.** There are no prices after {target}. "
            f"Run this again after the next {k} {steps_word} to see the outcome."
        )

    columns = st.columns(4 if combined is not None else 3)
    columns[0].metric("Mode 1", f"{probability * 100:.2f}%", help="The original algorithm's forecast.")
    if combined is not None:
        columns[1].metric("Meta-model", f"{combined * 100:.2f}%", help="The combined ML forecast.")
    columns[-2].metric("Reached B", f"{crossed} of {n}", help=f"{k_target} needed for the event.")
    columns[-1].metric("Steps seen", f"{outcome.steps_observed} / {k}",
                       help="Steps of the forecast window with real prices so far.")

    if outcome.missing_assets:
        st.warning(
            "No prices after the target date for: " + ", ".join(outcome.missing_assets)
            + ". They are not counted, so the real number of crossings could be higher."
        )
    if outcome.skipped_rows:
        st.caption(
            f"{outcome.skipped_rows} date(s) were skipped because some asset had no price that day (prices are never filled in)."
        )

    if outcome.paths is not None:
        figure = go.Figure()
        for asset in outcome.paths.columns:
            hit = asset in outcome.first_crossing
            figure.add_scatter(
                x=outcome.paths.index,
                y=outcome.paths[asset],
                mode="lines",
                name=asset,
                line=dict(color=RISK if hit else MUTED_LINE, width=2 if hit else 1),
                showlegend=hit and len(outcome.first_crossing) <= 12,
                hovertemplate=f"{asset}<br>%{{x}}<br>%{{y:.2f}}%<extra></extra>",
            )
        figure.add_hline(
            y=b_percent,
            line_dash="dash",
            line_color=RISK,
            annotation_text=f"Barrier B = {b_percent:g}%",
            annotation_position="bottom right",
        )
        figure.update_layout(
            title="Each asset after the target date (crossed assets in red)",
            xaxis_title="Date",
            yaxis_title="Return since target date minus trend (log %)",
            height=420,
            margin=dict(l=24, r=24, t=64, b=28),
        )
        st.plotly_chart(figure, width="stretch", theme=None)
    st.caption(
        "One outcome cannot show whether a probability was right: a 20% forecast should miss most of the time. "
        "Judging the model needs many past dates."
    )
    if st.button("See how this setup performed over history →", width="stretch",
                 help="Opens the Backtest tab with these companies and settings."):
        context = st.session_state.get("last_prediction_context")
        if context:
            st.session_state.backtest_prefill = prefill_from_run(context, st.session_state.get("selected_universe"))
            st.session_state.pop("backtest_live_result", None)
        st.switch_page("pages/6_Backtest.py")


step_labels = ["Choose data", "Configure model", "Review results"]
current_step = st.session_state.step
page_header(
    "Predictor engine",
    "Run a single systemic-risk analysis using historical asset prices.",
    eyebrow="Analysis · Single run",
)
stepper(step_labels, current_step)

# ==========================================
# STEP 1: DATASET & ASSET SELECTION
# ==========================================
if st.session_state.step == 1:
    st.header("Choose your data")
    st.write("Select a live market universe or bring your own price history.")

    st.radio(
        "Data source",
        ["Live Market Data (yfinance)", "Upload Custom CSV"],
        key="_data_source_widget",
        on_change=sync_data_source,
        horizontal=True,
    )

    if st.session_state.data_source == "Live Market Data (yfinance)":
        available_datasets = fetch_all_dataset_names()
        if not available_datasets:
            st.error("No company universes are available in the local database. Run `python setup_db.py` from the project directory to initialize/refresh them.")
        else:
            default_dataset = "S&P 500" if "S&P 500" in available_datasets else available_datasets[0]
            selected_dataset = st.selectbox("Select Market Universe", available_datasets,
                                             index=available_datasets.index(default_dataset))

            st.session_state.selected_universe = selected_dataset
            companies_df = fetch_companies_by_dataset(selected_dataset)
            total_companies = len(companies_df)
            st.session_state.all_dataset_tickers = companies_df["ticker"].tolist()

            st.caption(
                "These are current index constituents from the last successful database refresh. "
                "Historical membership is not reconstructed yet, so backtests can have survivorship bias."
            )
            if "market_cap_usd" in companies_df and companies_df["market_cap_usd"].notna().any():
                st.info("This universe has dated market-cap metadata; companies are ordered by available market cap.")
            else:
                st.warning("The current rank is source-list order, **not market-cap rank**. Use explicit company selection; similar company sizes are not guaranteed.")

            if total_companies:
                rank_start, rank_end = st.slider(
                    "Choose a range from the universe list",
                    min_value=1,
                    max_value=total_companies,
                    value=(1, min(50, total_companies)),
                    key="company_range",
                    help="This range follows the displayed ordering. It is not a market-cap slice unless dated market-cap data is available."
                )
                sliced_df = companies_df.iloc[rank_start - 1: rank_end]
                ui_labels = [f"{row['ticker']} - {row['company_name']}" for _, row in sliced_df.iterrows()]

                # The range slider changes the available multiselect options.
                # Reset selection when either the universe or range changes so
                # Streamlit cannot retain values that are no longer valid options.
                selection_context = (selected_dataset, rank_start, rank_end)
                if st.session_state.get("_company_selection_context") != selection_context:
                    st.session_state["ui_company_selection"] = ui_labels.copy()
                    st.session_state["_company_selection_context"] = selection_context
                elif "ui_company_selection" not in st.session_state:
                    st.session_state["ui_company_selection"] = ui_labels.copy()

                with st.popover("Choose companies", width="stretch"):
                    st.write("Select the companies to include. Changing the range above resets the selection to all companies in that range. Incomplete assets may be excluded and replaced from this same universe.")
                    selected_labels = st.multiselect(
                        "Review and Filter Companies",
                        options=ui_labels,
                        key="ui_company_selection",
                        label_visibility="collapsed"
                    )
                st.session_state.tickers = [label.split(" - ")[0].strip() for label in selected_labels]
                st.success(f"{len(st.session_state.tickers)} companies selected for analysis.")
                st.checkbox("Replace assets with incomplete/unavailable prices using other companies from this universe",
                            value=True, key="replace_incomplete_assets",
                            help="No missing prices are filled. Replacements and exclusions will be listed in the result summary.")
            else:
                st.session_state.tickers = []
                st.warning("The selected universe has no companies. Refresh the database.")


    else:

        st.info(
            "**Prepare your price history**\n\n"
            "CSV format: first column contains dates; each other column is one asset. "
            "Dates must be unique and ordered oldest to newest. Prices must be positive "
            "numbers with no missing values."
        )

        uploaded_file = st.file_uploader(
            "Upload your portfolio dataset",
            type=["csv"],
        )

        if uploaded_file is not None:
            try:
                custom_df = parse_uploaded_csv(uploaded_file)
                st.session_state.custom_df = custom_df

                st.session_state.tickers = list(custom_df.columns)

                st.success(
                    f"Successfully loaded {len(custom_df.columns)} assets "
                    f"and {len(custom_df)} trading periods."
                )

                with st.expander("Preview uploaded data", expanded=True):
                    st.dataframe(custom_df.head(), width="stretch")

            except ValueError as exc:
                st.session_state.pop("custom_df", None)
                st.session_state.pop("tickers", None)
                st.error(f"Invalid CSV: {exc}")

            except Exception:
                st.session_state.pop("custom_df", None)
                st.session_state.pop("tickers", None)
                st.error("Could not process the uploaded file. Check its format.")


    block_next_step = False
    if st.session_state.data_source == "Upload Custom CSV" and "custom_df" not in st.session_state:
        block_next_step = True
        st.warning("Please upload a CSV file to continue.")

    st.button("Continue to model settings →", on_click=next_step, type="primary", disabled=block_next_step, width="stretch")

# ==========================================
# STEP 2: TIMEFRAME & MATH CONFIGURATION
# ==========================================
elif st.session_state.step == 2:
    st.header("Configure the analysis")
    st.write("Choose the target period and observation windows used by the model.")
    market_date_valid = True

    with st.expander("Parameter guide"):
        st.markdown(
            "- **N** is the number of assets selected for this run.\n"
            "- **k_target** is the number of assets that must default together for the model's systemic event.\n"
            "- **K** is the number of time steps in the active window; K steps use K+1 price observations.\n"
            "- **K_prior** is the number of time steps in the prior reference window; the windows share one boundary price observation.\n"
            "- **B** is the algorithm barrier threshold, entered as a percentage."
        )
        st.caption("Uppercase K values count time steps; lowercase k_target counts assets.")

    with st.container(border=True):
        st.subheader("Market data")
        col1, col2 = st.columns(2)
        with col1:
            target_date = st.date_input(
                "Target date",
                value=datetime.date.today(),
                key="target_date",
                help="The engine counts backward from this date to fetch historical data. Future dates are not valid for historical market data."
            )
            if (
                st.session_state.data_source == "Live Market Data (yfinance)"
                and target_date > datetime.date.today()
            ):
                market_date_valid = False
                st.error("Target date cannot be in the future for historical market data.")
        with col2:
            st.selectbox(
                "Sampling interval",
                options=["1d", "1h", "1wk"],
                format_func=lambda x: {"1d": "Daily", "1h": "Hourly", "1wk": "Weekly"}[x],
                key="frequency",
                help="K and K_prior count time steps at this sampling interval. For example, K=10 means 10 hourly steps and uses 11 hourly price observations in the active window.",
            )

    with st.container(border=True):
        st.subheader("Observation windows")
        advanced_mode = st.toggle(
            "Set prior and active windows separately",
            key="advanced_mode",
        )
        windows_valid = True

        if not advanced_mode:
            future_k = st.number_input(
                "Window length K = K_prior (steps)",
                value=30,
                step=1,
                key="future_k",
                help="With separate windows turned off, the prior reference and active windows use this same number of time steps.",
            )
            windows_valid = is_positive_whole_number(future_k)
            if not windows_valid:
                st.error("Prediction horizon must be a whole number of at least 1 step.")
            else:
                st.session_state.K = int(future_k)
                st.session_state.K_prior = int(future_k)
            st.caption("The prior reference window and active window both use this same length.")
        else:
            st.warning("The model compares a prior reference window with an active window. Use similar lengths unless your experiment specifically studies different window sizes.")
            c1, c2 = st.columns(2)
            with c1:
                k_value = st.number_input(
                    "Active window K (steps)",
                    value=30,
                    step=1,
                    key="K",
                    help="Number of time steps in the active period. K steps require K+1 price observations.",
                )
            with c2:
                k_prior_value = st.number_input(
                    "Prior reference window K_prior (steps)",
                    value=30,
                    step=1,
                    key="K_prior",
                    help="Number of time steps in the prior reference period. It shares one boundary price observation with the active window.",
                )
            k_valid = is_positive_whole_number(k_value)
            k_prior_valid = is_positive_whole_number(k_prior_value)
            windows_valid = k_valid and k_prior_valid
            if not k_valid:
                st.error("Active window K must be a whole number of at least 1 step.")
            if not k_prior_valid:
                st.error("Prior window K_prior must be a whole number of at least 1 step.")

    with st.container(border=True):
        st.subheader("Systemic event threshold")

        num_companies = len(st.session_state.get("tickers", []))

        if num_companies < 3:
            # Do not construct a slider with an invalid range for N < 3.
            st.session_state.pop("k_target", None)
            st.warning(
                f"Currently selected: {num_companies} companies. Return to Step 1 and select at least 3 companies before running the analysis."
            )
        elif num_companies == 3:
            # Streamlit sliders require min_value < max_value.
            st.session_state["k_target"] = 3
            st.info("With N = 3 selected companies, the threshold is fixed at k = 3.")
        else:
            previous_k = st.session_state.get("k_target")
            if previous_k is None or not (3 <= previous_k <= num_companies):
                st.session_state["k_target"] = min(max(3, num_companies // 2), num_companies)

            st.slider(
                f"How many companies out of {num_companies} must default to trigger the model's systemic event (k_target)?",
                min_value=3,
                max_value=num_companies,
                key="k_target",
                help="This is a count of assets, not a time-window length. It defines the model's event threshold; it is not a validated real-world crash label."
            )

        if num_companies >= 3:
            st.caption(
                f"**Model definition:** The threshold is k={st.session_state.k_target} out of the currently selected N={num_companies} assets. This is the model's systemic-event definition, not evidence that these companies will literally default at the same time."
            )

    with st.container(border=True):
        st.subheader("Barrier threshold B")
        b_percent = st.number_input(
            "Barrier threshold B (%)",
            value=-10,
            step=1,
            key="b_percent",
            help="Enter one percentage from -100% to 0%. The value is divided by 100 before it reaches the algorithm.",
        )
        b_is_valid = (
            isinstance(b_percent, (int, float))
            and not isinstance(b_percent, bool)
            and math.isfinite(b_percent)
            and -100 <= b_percent <= 0
        )
        if b_is_valid:
            st.caption(f"Value passed to the algorithm: B = {b_percent / 100:g}")
        else:
            st.error("B must be between -100% and 0%. Correct this value before running the analysis.")

    csv_history_valid = True
    if windows_valid:
        total_needed = int(st.session_state.K_prior) + int(st.session_state.K) + 1
        st.info(f"**Data requirement:** This run needs **{total_needed:,} complete observations** at the selected interval.")
        custom_prices = st.session_state.get("custom_df")
        if (
            st.session_state.data_source == "Upload Custom CSV"
            and custom_prices is not None
            and len(custom_prices.dropna(axis=0, how="any")) < total_needed
        ):
            csv_history_valid = False
            available_observations = len(custom_prices.dropna(axis=0, how="any"))
            st.error(
                f"This CSV has {available_observations} complete observations, but the selected windows need {total_needed}. "
                "Reduce the windows or upload more data."
            )
    else:
        csv_history_valid = False
        st.info("Correct the observation windows to see the data requirement.")

    nav1, nav2 = st.columns([1, 3], vertical_alignment="bottom")

    with nav1:
        st.button("Back", on_click=prev_step)

    with nav2:
        st.button(
            "Run analysis →",
            on_click=next_step,
            type="primary",
            disabled=(
                num_companies < 3
                or not b_is_valid
                or not windows_valid
                or not csv_history_valid
                or not market_date_valid
            ),
            width="stretch",
        )

# ==========================================
# STEP 3: LIVE EXECUTION & RESULTS
# ==========================================
elif st.session_state.step == 3:
    st.header("Analysis results")
    st.write("Review the model output and the data used for this run.")
    st.button(
        "← Adjust settings",
        on_click=edit_settings,
        help="Return to model settings while keeping your selected data and current values.",
    )

    simulation_success = False

    with st.status("Preparing data and running the model...", expanded=True) as status:
        try:
            is_market_data = st.session_state.data_source == "Live Market Data (yfinance)"
            if is_market_data:
                st.write("Fetching historical market data...")
            else:
                st.write("Processing custom uploaded portfolio data...")
            st.write("Validating inputs and preparing the model run...")
            run = run_prediction(
                data_mode="market" if is_market_data else "csv",
                k_prior=st.session_state.K_prior,
                k=st.session_state.K,
                k_target=st.session_state.get("k_target"),
                b_percent=st.session_state.get("b_percent", -10),
                custom_prices=st.session_state.get("custom_df"),
                all_tickers=st.session_state.get("all_dataset_tickers"),
                selected_tickers=st.session_state.get("tickers"),
                target_date=st.session_state.get("target_date"),
                interval=st.session_state.get("frequency"),
                replace_incomplete=st.session_state.get("replace_incomplete_assets", True),
                include_mode2=False,
                # Same results as method/algorithm.py (checked by tests/test_algorithm_fast.py), much faster.
                model_runner=algorithm_fast.run_algorithm_fast,
            )
            raw_df = run.prices
            data_report = run.data_report
            results = run.model_output
            N = run.asset_count
            K = run.k
            K_prior = run.k_prior
            k_target = run.k_target
            b_percent = run.b_percent
            st.session_state.data_report = data_report
            st.session_state.last_prediction_context = {
                "run_id": uuid4().hex,
                "prices": raw_df.copy(),
                "data_report": data_report,
                "model_output": results,
                "asset_count": N,
                "k_prior": K_prior,
                "k": K,
                "k_target": k_target,
                "b_percent": b_percent,
                "frequency": st.session_state.get("frequency", "1d"),
                "target_date": st.session_state.get("target_date"),
                "data_source": st.session_state.get("data_source"),
            }
            st.session_state.pop("model_comparison_result", None)

            st.write(f"Validated matrix: {raw_df.shape[0]} periods × {raw_df.shape[1]} assets.")

            status.update(label="Engine Execution Complete!", state="complete", expanded=False)
            simulation_success = True

        except (provider.InsufficientHistoricalDataError, InsufficientObservationsError) as e:
            st.warning(str(e))
            status.update(label="Insufficient historical data", state="error", expanded=False)
        except Exception as e:
            st.error(f"Error running pipeline: {e}")
            if isinstance(e, provider.NoMarketDataError):
                st.info("No rows were returned. Check the selected date range and whether the provider supports this interval for that period.")
            status.update(label="Execution Failed", state="error", expanded=False)

    # ==========================================
    # OUTPUT LAYOUT
    # ==========================================
    if simulation_success:
        st.markdown("---")
        st.header("Simulation Results")

        # --- SECTION 1: DATA INPUT SUMMARY ---
        st.subheader("1. Configuration Summary")
        st.caption("The parameters used for this model run.")

        sum_col1, sum_col2, sum_col3, sum_col4 = st.columns(4)
        sum_col1.metric("Portfolio Size (N)", f"{N} Assets")
        sum_col2.metric("Crash Threshold (k)", f"{k_target} Assets")
        sum_col3.metric("Barrier threshold B", f"{b_percent:g}%")
        sum_col4.metric("Anchor Date", str(st.session_state.target_date))

        sum_col5, sum_col6, sum_col7 = st.columns(3)
        sum_col5.metric("Data Frequency", st.session_state.frequency)
        sum_col6.metric("Prior Drift Window", f"{st.session_state.K_prior} steps")
        sum_col7.metric("Active Sim Window", f"{st.session_state.K} steps")

        report = st.session_state.get("data_report", {})
        with st.expander("Data quality and portfolio changes", expanded=bool(report.get("removed") or report.get("replacements"))):
            st.write(f"Requested assets: **{report.get('requested_count', N)}** · Final usable assets: **{report.get('final_count', N)}** · Complete observations: **{report.get('observations', raw_df.shape[0])}**")
            st.caption(report.get("note", ""))
            if report.get("replacements"):
                st.write("**Replacement assets added:** " + ", ".join(report["replacements"]))
            if report.get("removed"):
                st.write("**Assets/candidates excluded:**")
                st.dataframe(pd.DataFrame(report["removed"]), width="stretch", hide_index=True)
            if report.get("shortfall", 0):
                st.warning(f"Could not fill the requested portfolio: shortfall of {report['shortfall']} asset(s). The displayed N is the actual usable count.")

        st.markdown("---")

        # --- SECTION 2: MATH OUTPUT ---
        st.subheader("2. Macro State Variables")
        st.caption("Summary measures calculated from the selected asset returns.")

        math_col1, math_col2, math_col3 = st.columns(3)
        math_col1.metric("Target Fraction (q)", f"{results['q']:.4f}", help="k / N")
        math_col2.metric("Equilibrium Default (p*)", f"{results['p_star']:.4f}",
                         help="Single-stock default probability")
        math_col3.metric("Rate Function (I*)", f"{results['I_q']:.4f}", help="Large deviation rate")

        st.markdown("---")

        st.subheader("Original algorithm result")
        with st.container(key="result_hero"):
            st.metric(
                f"Probability of at least {k_target} barrier crossings",
                f"{results['crash_probability'] * 100:.4f}%",
            )
        st.caption(
            "This page runs the original stochastic algorithm (Mode 1) with a faster implementation that gives the same result."
        )
        combined = render_other_models(
            raw_df, k_prior=K_prior, k=K, k_target=k_target, b_percent=b_percent,
            interval=st.session_state.get("frequency", "1d"),
        )

        st.markdown("---")
        render_outcome_card(
            raw_df,
            combined=combined,
            is_market_data=is_market_data,
            k_prior=K_prior,
            k=K,
            k_target=k_target,
            b_percent=b_percent,
            interval=st.session_state.get("frequency", "1d"),
            probability=results["crash_probability"],
        )

        st.markdown("---")
        st.subheader("Input data diagnostics")
        st.caption(
            "These descriptive charts show the price and return data supplied to this run. "
            "They do not validate the model's assumptions or measure predictive accuracy."
        )

        total_steps = K_prior + K + 1
        analysis_prices = raw_df.iloc[-total_steps:]
        normalized_prices = analysis_prices.div(analysis_prices.iloc[0], axis=1)
        step_returns = analysis_prices.pct_change().iloc[1:]
        prior_returns = step_returns.iloc[:K_prior]
        active_returns = step_returns.iloc[K_prior:]
        return_percent = step_returns * 100
        prior_return_percent = prior_returns * 100
        active_return_percent = active_returns * 100

        price_tab, return_tab, distribution_tab, correlation_tab, windows_tab = st.tabs(
            [
                "Normalized prices",
                "Asset returns",
                "Return distribution",
                "Return correlations",
                "Prior vs active",
            ]
        )

        with price_tab:
            price_figure = px.line(
                normalized_prices,
                labels={
                    "value": "Normalized price (start = 1.0)",
                    "index": "Date",
                    "variable": "Asset",
                },
                title="Individual asset price paths",
            )
            price_figure.update_traces(
                line=dict(color=MUTED_LINE, width=1)
            )
            portfolio_average = normalized_prices.mean(axis=1)
            price_figure.add_scatter(
                x=portfolio_average.index,
                y=portfolio_average,
                mode="lines",
                name="Equal-weight portfolio average",
                line=dict(color=ACCENT, width=3),
            )
            split_date = normalized_prices.index[K_prior]
            price_figure.add_vline(x=split_date, line_dash="dash", line_color=RISK)
            price_figure.add_annotation(
                x=split_date,
                y=1.04,
                yref="paper",
                text="Active window starts",
                showarrow=False,
                font=dict(color=RISK),
            )
            price_figure.update_layout(
                height=520,
                margin=dict(l=24, r=24, t=64, b=28),
                showlegend=False,
                hovermode="x unified",
            )
            st.caption("Each asset starts at 1.0 so their relative price paths can be compared.")
            st.plotly_chart(price_figure, width="stretch", theme=None)

        with return_tab:
            return_figure = px.line(
                return_percent,
                labels={"value": "Return per time step (%)", "index": "Date", "variable": "Asset"},
                title="Individual asset returns",
            )
            return_figure.update_traces(
                line=dict(color=MUTED_LINE, width=1)
            )
            average_return = return_percent.mean(axis=1)
            return_figure.add_scatter(
                x=average_return.index,
                y=average_return,
                mode="lines",
                name="Equal-weight average return",
                line=dict(color=ACCENT, width=3),
            )
            return_figure.add_hline(y=0, line_color=MUTED, line_width=1)
            return_figure.add_vline(
                x=return_percent.index[K_prior],
                line_dash="dash",
                line_color=RISK,
            )
            return_figure.update_layout(
                height=520,
                margin=dict(l=24, r=24, t=64, b=28),
                showlegend=False,
                hovermode="x unified",
            )
            st.caption("Returns are simple percentage changes between adjacent prices at the selected interval.")
            st.plotly_chart(return_figure, width="stretch", theme=None)

        with distribution_tab:
            pooled_returns = pd.DataFrame(
                {"Return per time step (%)": return_percent.to_numpy().ravel()}
            )
            distribution_figure = px.histogram(
                pooled_returns,
                x="Return per time step (%)",
                nbins=50,
                histnorm="probability density",
                title="Pooled distribution of asset returns",
            )
            distribution_figure.update_layout(
                height=480,
                xaxis_title="Return per time step (%)",
                yaxis_title="Density",
                margin=dict(l=24, r=24, t=64, b=28),
            )
            st.caption("This combines the selected assets' returns over both model windows.")
            st.plotly_chart(distribution_figure, width="stretch", theme=None)

        with correlation_tab:
            return_correlation = step_returns.corr()
            correlation_figure = go.Figure(
                go.Heatmap(
                    z=return_correlation.to_numpy(),
                    x=return_correlation.columns.astype(str),
                    y=return_correlation.index.astype(str),
                    zmin=-1,
                    zmax=1,
                    zmid=0,
                    colorscale=DIVERGING,
                    colorbar={"title": "Correlation"},
                )
            )
            correlation_figure.update_layout(
                title="Asset return correlations across both windows",
                height=max(520, min(1000, 18 * N + 180)),
                xaxis_title="Asset",
                yaxis_title="Asset",
                margin=dict(l=24, r=24, t=64, b=28),
            )
            st.caption(
                "Descriptive sample correlation of returns. "
                "Hover over or zoom into the heatmap for asset labels."
            )
            st.plotly_chart(correlation_figure, width="stretch", theme=None)

        with windows_tab:
            prior_mean_returns = prior_return_percent.mean(axis=0)
            active_mean_returns = active_return_percent.mean(axis=0)
            window_comparison = pd.DataFrame(
                {
                    "Asset": prior_mean_returns.index.astype(str),
                    "Prior mean return per step (%)": prior_mean_returns.to_numpy(),
                    "Active mean return per step (%)": active_mean_returns.to_numpy(),
                    "Prior volatility per step (%)": prior_return_percent.std(axis=0, ddof=0).to_numpy(),
                    "Active volatility per step (%)": active_return_percent.std(axis=0, ddof=0).to_numpy(),
                }
            )
            comparison_figure = px.scatter(
                window_comparison,
                x="Prior mean return per step (%)",
                y="Active mean return per step (%)",
                hover_name="Asset",
                title="Per-asset mean return: prior vs active window",
            )
            diagonal_min = min(
                window_comparison["Prior mean return per step (%)"].min(),
                window_comparison["Active mean return per step (%)"].min(),
            )
            diagonal_max = max(
                window_comparison["Prior mean return per step (%)"].max(),
                window_comparison["Active mean return per step (%)"].max(),
            )
            comparison_figure.add_trace(
                go.Scatter(
                    x=[diagonal_min, diagonal_max],
                    y=[diagonal_min, diagonal_max],
                    mode="lines",
                    name="Same mean return",
                    line=dict(color=MUTED, dash="dash"),
                )
            )
            comparison_figure.update_layout(
                height=480,
                margin=dict(l=24, r=24, t=64, b=28),
            )
            st.caption(
                "Each point is one asset. Values above or below the dashed line had higher or lower mean returns in the active window. "
                "Volatility columns use the population standard deviation of each window's per-step returns."
            )
            st.plotly_chart(comparison_figure, width="stretch", theme=None)
            st.dataframe(window_comparison, width="stretch", hide_index=True)

    st.button("Start a new analysis", on_click=reset_wizard, width="stretch")
