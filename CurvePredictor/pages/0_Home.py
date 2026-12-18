"""Landing page: what the app does and where to go next."""
import base64

import streamlit as st

HERO_SVG = """
<svg viewBox="0 0 560 300" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">
  <g stroke="rgba(143,160,188,.12)" stroke-width="1">
    <line x1="0" y1="60" x2="560" y2="60"/><line x1="0" y1="120" x2="560" y2="120"/>
    <line x1="0" y1="180" x2="560" y2="180"/><line x1="0" y1="240" x2="560" y2="240"/>
  </g>
  <line x1="0" y1="210" x2="560" y2="210" stroke="#D97870" stroke-width="1.5" stroke-dasharray="5 6" opacity=".75"/>
  <text x="14" y="203" fill="#D97870" font-size="12" font-family="sans-serif" font-weight="600" opacity=".9">barrier B</text>
  <path d="M0 150 C40 140 60 120 100 126 S160 90 200 96 S250 60 290 70 S330 40 360 52 S390 110 410 180 S440 252 470 238 S520 222 560 232" fill="none" stroke="#78A9C8" stroke-width="2.5" stroke-linecap="round"/>
  <circle cx="440" cy="246" r="5" fill="#D97870"/>
</svg>
"""
HERO_ART = (
    '<img class="cp-hero-art" alt="" src="data:image/svg+xml;base64,'
    + base64.b64encode(HERO_SVG.strip().encode("utf-8")).decode("ascii")
    + '">'
)

st.html(
    '<div class="cp-hero">'
    + HERO_ART
    + '<div class="cp-hero-body">'
    '<div class="cp-eyebrow">Diploma research prototype</div>'
    '<h1 class="cp-hero-title">CurvePredictor</h1>'
    '<p class="cp-tagline">Estimate systemic risk from historical market data.</p>'
    '<p class="cp-lede">How likely is it that at least <b>k</b> of <b>N</b> stocks cross a crash barrier '
    '<b>B</b> in a future window? Choose a market universe or upload your own price history, '
    "set the observation windows, and run the analysis.</p>"
    '<div class="cp-chips">'
    '<span class="cp-chip"><b>N</b> assets</span>'
    '<span class="cp-chip"><b>k</b> crash threshold</span>'
    '<span class="cp-chip"><b>B</b> barrier</span>'
    '<span class="cp-chip"><b>K</b> windows</span>'
    "</div></div></div>"
)
st.caption(
    "The output is a model-based scenario estimate, not a forecast or investment recommendation."
)

# ---------- how it works ----------
st.html('<div class="cp-section-label">How it works</div>')
st.html(
    '<div class="cp-how">'
    '<div class="cp-how-card"><div class="num">01</div><h4>Choose data</h4>'
    "<p>Use the current constituents stored in the local database, or upload a CSV price matrix.</p></div>"
    '<div class="cp-how-card"><div class="num">02</div><h4>Set the windows</h4>'
    "<p>Choose the sampling interval, anchor date, and prior and active observation windows.</p></div>"
    '<div class="cp-how-card"><div class="num">03</div><h4>Review the result</h4>'
    "<p>Inspect the model output alongside the portfolio and data-quality summary.</p></div>"
    "</div>"
)

# ---------- explore ----------
st.html('<div class="cp-section-label">Explore the app</div>')

CARDS = [
    (
        "engine",
        "Predictor Engine",
        "Run the algorithm once on a market universe or your own CSV and inspect the crash "
        "probability, macro state variables and data diagnostics.",
        "pages/1_Predictor_Engine.py",
        ":material/query_stats:",
    ),
    (
        "experiments",
        "Experiments",
        "Vary one parameter (N, k, B, K or K_prior) and see how the estimated probability "
        "responds on a sensitivity curve.",
        "pages/2_Experiments.py",
        ":material/science:",
    ),
    (
        "backtest",
        "Backtest",
        "Score every model against what really happened on many past dates: research history "
        "without survivorship bias, or your own portfolio.",
        "pages/6_Backtest.py",
        ":material/history:",
    ),
    (
        "lab",
        "Model Lab",
        "Train the machine-learning models and the meta-model on the research history, with honest "
        "walk-forward testing on unseen years.",
        "pages/4_Model_Lab.py",
        ":material/model_training:",
    ),
    (
        "comparison",
        "Model Comparison",
        "Your latest Engine input through all four algorithm modes, the ML models and the combined "
        "meta-model, side by side.",
        "pages/3_Model_Comparison.py",
        ":material/compare_arrows:",
    ),
    (
        "risk",
        "Econometric Risk",
        "GARCH volatility, DCC correlations and historical VaR / Expected Shortfall for the same portfolio.",
        "pages/5_Econometric_Risk.py",
        ":material/show_chart:",
    ),
]

for row in (CARDS[:3], CARDS[3:]):  # two rows of three
    columns = st.columns(3)
    for column, (key, title, text, path, icon) in zip(columns, row):
        with column.container(border=True, key=f"nav_{key}"):
            st.html(f'<div class="cp-card-title">{title}</div><p class="cp-card-text">{text}</p>')
            st.page_link(path, label="Open", icon=icon)

# ---------- glossary ----------
st.html('<div class="cp-section-label">Parameter guide</div>')
st.html(
    '<div class="cp-glossary">'
    '<div class="cp-gloss"><div class="sym">N</div><div class="def">Number of assets selected for a run.</div></div>'
    '<div class="cp-gloss"><div class="sym">k_target</div><div class="def">Assets that must cross the barrier for the event to occur.</div></div>'
    '<div class="cp-gloss"><div class="sym">K</div><div class="def">Time steps in the active window (K steps use K+1 prices).</div></div>'
    '<div class="cp-gloss"><div class="sym">K_prior</div><div class="def">Time steps in the prior reference window.</div></div>'
    '<div class="cp-gloss"><div class="sym">B</div><div class="def">Barrier threshold, entered as a percentage.</div></div>'
    "</div>"
)
