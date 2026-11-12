"""
Solar Power Generation Forecasting & Performance Optimization
Main Streamlit entry-point (multi-page via st.navigation).

Run with:
    streamlit run streamlit_app.py
"""
import streamlit as st

st.set_page_config(
    page_title="Solar AI Dashboard",
    page_icon="☀️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── global CSS ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* dark gradient background */
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #0a0f1e 0%, #0d1b2a 50%, #0a0f1e 100%);
    min-height: 100vh;
}
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1b2a 0%, #0a1628 100%);
    border-right: 1px solid rgba(245,158,11,0.15);
}
[data-testid="stSidebar"] * { color: #e2e8f0 !important; }

/* metric cards */
[data-testid="metric-container"] {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(245,158,11,0.2) !important;
    border-radius: 12px !important;
    padding: 12px 14px !important;
    backdrop-filter: blur(10px) !important;
    overflow: visible !important;
    min-width: 0 !important;
}

[data-testid="metric-container"] label,
[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] > div,
[data-testid="stMetricLabel"] label {
    color: #94a3b8 !important;
    font-size: 0.78rem !important;
    white-space: normal !important;
    overflow: visible !important;
    text-overflow: unset !important;
}

/* metric values - NEVER TRUNCATE, allow word wrap, responsive font size */
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] > div,
[data-testid="stMetricValue"] span,
div[data-testid="stMetricValue"],
div[data-testid="stMetricValue"] > div,
[data-testid="metric-container"] [data-testid="stMetricValue"],
[data-testid="metric-container"] [data-testid="stMetricValue"] > div {
    color: #f8fafc !important;
    white-space: normal !important;
    word-break: break-word !important;
    overflow-wrap: break-word !important;
    overflow: visible !important;
    text-overflow: clip !important;
    font-size: clamp(1.05rem, 1.35vw, 1.4rem) !important;
    font-weight: 700 !important;
    line-height: 1.25 !important;
}

/* metric deltas / subtext - NEVER TRUNCATE */
[data-testid="stMetricDelta"],
[data-testid="stMetricDelta"] > div,
[data-testid="stMetricDelta"] svg,
div[data-testid="stMetricDelta"],
div[data-testid="stMetricDelta"] > div,
[data-testid="metric-container"] [data-testid="stMetricDelta"],
[data-testid="metric-container"] [data-testid="stMetricDelta"] > div {
    white-space: normal !important;
    word-break: break-word !important;
    overflow-wrap: break-word !important;
    overflow: visible !important;
    text-overflow: clip !important;
    font-size: 0.75rem !important;
    line-height: 1.2 !important;
}

/* section headers */
h1 { color: #f8fafc !important; font-weight: 800 !important; }
h2 { color: #f1f5f9 !important; font-weight: 700 !important; }
h3 { color: #e2e8f0 !important; font-weight: 600 !important; }

/* tabs */
[data-testid="stTabs"] [data-baseweb="tab"] {
    color: #94a3b8 !important;
    font-weight: 500;
}
[data-testid="stTabs"] [aria-selected="true"] {
    color: #F59E0B !important;
    border-bottom: 2px solid #F59E0B !important;
}

/* divider */
hr { border-color: rgba(245,158,11,0.2) !important; }

/* selectbox / slider labels */
label { color: #94a3b8 !important; }

/* buttons */
.stButton > button {
    background: linear-gradient(135deg, #F59E0B, #D97706);
    color: #0a0f1e !important;
    border: none;
    border-radius: 8px;
    font-weight: 700;
    padding: 0.5rem 1.5rem;
    transition: opacity 0.2s;
}
.stButton > button:hover { opacity: 0.85; }

/* sidebar radio nav */
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    font-size: 0.9rem !important;
    padding: 4px 0;
    cursor: pointer;
}

/* dataframe */
[data-testid="stDataFrame"] { border-radius: 10px; overflow: hidden; }

/* alert / info boxes */
.stAlert { border-radius: 10px; }

/* hero gradient text */
.hero-title {
    background: linear-gradient(135deg, #F59E0B 0%, #FBBF24 40%, #60A5FA 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    font-size: 2.4rem;
    font-weight: 800;
    line-height: 1.2;
}
.hero-sub { color: #94a3b8; font-size: 1rem; margin-top: 6px; }

.kpi-badge {
    display: inline-block;
    background: rgba(245,158,11,0.15);
    border: 1px solid rgba(245,158,11,0.35);
    color: #F59E0B;
    border-radius: 20px;
    padding: 3px 14px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-right: 6px;
}
.good-badge {
    background: rgba(34,197,94,0.15);
    border-color: rgba(34,197,94,0.35);
    color: #22c55e;
}
.bad-badge {
    background: rgba(239,68,68,0.15);
    border-color: rgba(239,68,68,0.35);
    color: #ef4444;
}
</style>
""", unsafe_allow_html=True)

# ── sidebar navigation ─────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center; padding: 16px 0 8px 0;">
        <div style="font-size:2.5rem;">☀️</div>
        <div style="color:#F59E0B; font-weight:800; font-size:1.1rem; letter-spacing:0.5px;">Solar AI</div>
        <div style="color:#475569; font-size:0.72rem; margin-top:2px;">B.Tech EE Final Year Project</div>
    </div>
    """, unsafe_allow_html=True)
    st.divider()

    pages = {
        "🏠  Overview": "overview",
        "📊  EDA & Data Insights": "eda",
        "🤖  Model Performance": "model",
        "🔮  Prediction Simulator": "simulator",
        "⚠️  Anomaly Monitor": "anomaly",
    }
    selection = st.radio("Navigation", list(pages.keys()), label_visibility="collapsed")
    page_key = pages[selection]

    st.divider()
    st.markdown("<div style='color:#475569; font-size:0.72rem; text-align:center;'>Two Indian solar plants · 34 days · 15-min intervals</div>", unsafe_allow_html=True)

# ── route to page ──────────────────────────────────────────────────────────────
if page_key == "overview":
    from app.pages.overview import render
elif page_key == "eda":
    from app.pages.eda import render
elif page_key == "model":
    from app.pages.model_performance import render
elif page_key == "simulator":
    from app.pages.simulator import render
elif page_key == "anomaly":
    from app.pages.anomaly import render

render()
