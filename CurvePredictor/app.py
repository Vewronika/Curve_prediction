import streamlit as st

from ui import apply_theme

st.set_page_config(
    page_title="CurvePredictor",
    page_icon="assets/icon.svg",
    layout="wide",
)

apply_theme()

navigation = st.navigation(
    {
        "Overview": [
            st.Page("pages/0_Home.py", title="Home", icon=":material/home:", default=True),
        ],
        "Analysis": [
            st.Page("pages/1_Predictor_Engine.py", title="Predictor Engine", icon=":material/query_stats:"),
            st.Page("pages/2_Experiments.py", title="Experiments", icon=":material/science:"),
            st.Page("pages/6_Backtest.py", title="Backtest", icon=":material/history:"),
        ],
        "Models": [
            st.Page("pages/4_Model_Lab.py", title="Model Lab", icon=":material/model_training:"),
            st.Page("pages/3_Model_Comparison.py", title="Model Comparison", icon=":material/compare_arrows:"),
        ],
        "Risk": [
            st.Page("pages/5_Econometric_Risk.py", title="Econometric Risk", icon=":material/show_chart:"),
        ],
    }
)
navigation.run()
