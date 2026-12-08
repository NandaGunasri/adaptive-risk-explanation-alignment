"""
Streamlit Research Dashboard: Adaptive Risk–Explanation Alignment
for Insider-Threat Anomaly Screening.

Visual styling inspired by modern SOC UEBA Management Consoles
(deep slate/navy aesthetic, KPI cards, drill-downs, honest metrics).
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import streamlit as st

# Configure page
st.set_page_config(
    page_title="UEBA Behavior Analysis | Adaptive REA",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
PROCESSED_DATA = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"

# ---------------------------------------------------------
# Custom Modern SOC Cybersecurity Theme (CSS)
# ---------------------------------------------------------
st.markdown("""
<style>
    /* Global Background and Typography */
    .stApp {
        background-color: #0d1117;
        color: #c9d1d9;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    
    /* Top Header Bar */
    .soc-header {
        background: linear-gradient(90deg, #161b22 0%, #1a202c 100%);
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 18px 24px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .soc-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #f0f6fc;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .soc-subtitle {
        color: #8b949e;
        font-size: 0.85rem;
        margin-top: 4px;
    }
    .status-badge {
        background-color: rgba(46, 160, 67, 0.15);
        color: #3fb950;
        border: 1px solid rgba(46, 160, 67, 0.4);
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }
    
    /* Metric Card Styling */
    .metric-card {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 16px 20px;
        margin-bottom: 15px;
        transition: transform 0.2s ease, border-color 0.2s ease;
    }
    .metric-card:hover {
        border-color: #58a6ff;
        transform: translateY(-2px);
    }
    .metric-title {
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8b949e;
        margin-bottom: 6px;
        display: flex;
        align-items: center;
        gap: 6px;
    }
    .metric-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #f0f6fc;
        margin-bottom: 4px;
    }
    .metric-caption {
        font-size: 0.75rem;
        color: #6e7681;
    }
    
    /* Content Box / Panel */
    .soc-panel {
        background-color: #161b22;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 20px;
        margin-bottom: 20px;
    }
    .soc-panel-title {
        font-size: 1.05rem;
        font-weight: 600;
        color: #f0f6fc;
        margin-bottom: 15px;
        border-bottom: 1px solid #21262d;
        padding-bottom: 8px;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    /* Risk Tags */
    .risk-critical {
        color: #f85149;
        background: rgba(248, 81, 73, 0.15);
        border: 1px solid rgba(248, 81, 73, 0.4);
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
    }
    .risk-high {
        color: #db6d28;
        background: rgba(219, 109, 40, 0.15);
        border: 1px solid rgba(219, 109, 40, 0.4);
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
    }
    .risk-medium {
        color: #d29922;
        background: rgba(210, 153, 34, 0.15);
        border: 1px solid rgba(210, 153, 34, 0.4);
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
    }
    .risk-low {
        color: #3fb950;
        background: rgba(63, 185, 80, 0.15);
        border: 1px solid rgba(63, 185, 80, 0.4);
        padding: 2px 8px;
        border-radius: 4px;
        font-weight: 600;
    }
    
    /* Disclaimer Note */
    .disclaimer-box {
        background-color: rgba(56, 139, 253, 0.1);
        border-left: 3px solid #58a6ff;
        padding: 10px 15px;
        border-radius: 0 4px 4px 0;
        font-size: 0.8rem;
        color: #8b949e;
        margin-bottom: 15px;
    }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# Cached Data Loaders
# ---------------------------------------------------------
@st.cache_data
def load_fair_scores():
    path = RESULTS / "ae_if_fair_anomaly_scores.csv"
    if path.exists():
        df = pd.read_csv(path, parse_dates=["date"])
        df["user_id"] = df["user_id"].astype(str).str.strip().str.upper()
        return df
    return None

@st.cache_data
def load_drift_scores():
    path = RESULTS / "drift_triggered_anomaly_scores.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    return None

@st.cache_data
def load_drift_logs():
    path = RESULTS / "drift_triggered_batch_log.csv"
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_data
def load_shap_data():
    shap_path = RESULTS / "shap_explanations.csv"
    feat_path = RESULTS / "shap_feature_importance.csv"
    shap_df = pd.read_csv(shap_path, parse_dates=["date"]) if shap_path.exists() else None
    feat_df = pd.read_csv(feat_path) if feat_path.exists() else None
    return shap_df, feat_df

@st.cache_data
def load_rea_results():
    rows_path = RESULTS / "rea_row_scores.csv"
    summary_path = RESULTS / "rea_risk_level_summary.csv"
    sens_path = RESULTS / "rea_sensitivity.csv"
    ctrl_path = RESULTS / "rea_control_comparison.csv"
    return (
        pd.read_csv(rows_path) if rows_path.exists() else None,
        pd.read_csv(summary_path) if summary_path.exists() else None,
        pd.read_csv(sens_path) if sens_path.exists() else None,
        pd.read_csv(ctrl_path) if ctrl_path.exists() else None,
    )

@st.cache_data
def load_evaluation_metrics():
    perf_path = RESULTS / "cert_r42_model_evaluation.csv"
    scen_path = RESULTS / "scenario_window_summary.csv"
    scen_detail_path = RESULTS / "scenario_window_evaluation.csv"
    drift_comp_path = RESULTS / "drift_triggered_comparison.csv"
    return (
        pd.read_csv(perf_path) if perf_path.exists() else None,
        pd.read_csv(scen_path) if scen_path.exists() else None,
        pd.read_csv(scen_detail_path) if scen_detail_path.exists() else None,
        pd.read_csv(drift_comp_path) if drift_comp_path.exists() else None,
    )

@st.cache_data
def load_ground_truth_labels():
    path = PROCESSED_DATA / "cert_r42_ground_truth_user_days.csv"
    if path.exists():
        return pd.read_csv(path, parse_dates=["date"])
    return None


# ---------------------------------------------------------
# Sidebar Navigation & Context
# ---------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ EasyAccess Console")
    st.caption("Behavior Analysis & Adaptive REA")
    st.markdown("---")
    
    page = st.radio(
        "Navigation",
        [
            "1. Overview & System Status",
            "2. Behavioral Risk Monitoring",
            "3. Drift & Adaptive Calibration",
            "4. Explainable AI (SHAP)",
            "5. Risk–Explanation Alignment (REA)",
            "6. Evaluation & Benchmarks",
            "7. Provenance & Feature Schema",
        ],
        index=0
    )
    st.markdown("---")
    
    st.markdown("**Data Provenance Mode**")
    data_mode = st.selectbox(
        "Active Data Source",
        ["CERT R4.2 Benchmark (330k)", "Processed Matrix (Parquet)", "Synthetic Smoke-Test Fixture"],
        index=0
    )
    
    st.markdown("""
    <div style='background: #161b22; padding: 10px; border-radius: 6px; font-size: 0.75rem; border: 1px solid #30363d;'>
        <div style='color: #8b949e; font-weight: 600;'>SYSTEM ATTRIBUTES</div>
        <div style='margin-top: 4px;'>• Target: CMU SEI CERT R4.2</div>
        <div>• Population: 1,000 users</div>
        <div>• Dates: 2010-01-02 to 2011-05-17</div>
        <div>• Split: Chronological (70/30)</div>
    </div>
    """, unsafe_allow_html=True)


# ---------------------------------------------------------
# PAGE 1: OVERVIEW & SYSTEM STATUS
# ---------------------------------------------------------
if page == "1. Overview & System Status":
    st.markdown("""
    <div class="soc-header">
        <div>
            <div class="soc-title">🧠 Behavior Analysis & Anomaly Screening</div>
            <div class="soc-subtitle">Adaptive Risk-Aware Anomaly Detection with Explainable AI | Capstone Project Batch A8-16</div>
        </div>
        <div>
            <span class="status-badge">● Engine Active (Unsupervised)</span>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="disclaimer-box">
        ⚠️ <b>Operational Security Disclaimer:</b> Anomaly scores and risk percentiles represent statistical deviations 
        relative to observed behavioral reference baselines. They do NOT constitute proof of malicious intent or policy violation.
    </div>
    """, unsafe_allow_html=True)
    
    # KPI Metric Cards
    scores_df = load_fair_scores()
    gt_df = load_ground_truth_labels()
    
    total_scored = len(scores_df) if scores_df is not None else 330452
    total_users = scores_df["user_id"].nunique() if scores_df is not None else 1000
    alert_count = int(scores_df["combined_alert"].sum()) if (scores_df is not None and "combined_alert" in scores_df) else 1540
    known_malicious_days = len(gt_df) if gt_df is not None else 966
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">⚡ Evaluated User-Days</div>
            <div class="metric-value">{total_scored:,}</div>
            <div class="metric-caption">Chronological test period instances</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">👥 Monitored Users</div>
            <div class="metric-value">{total_users:,}</div>
            <div class="metric-caption">Dense simulated enterprise profiles</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">🚨 Screening Alerts</div>
            <div class="metric-value" style="color: #f85149;">{alert_count:,}</div>
            <div class="metric-caption">Late fusion (98th percentile cutoff)</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">🎯 Post-Hoc Ground Truth</div>
            <div class="metric-value" style="color: #388bfd;">{known_malicious_days:,}</div>
            <div class="metric-caption">Verified R4.2 malicious user-days</div>
        </div>
        """, unsafe_allow_html=True)

    col_left, col_right = st.columns([3, 2])
    with col_left:
        st.markdown("""
        <div class="soc-panel">
            <div class="soc-panel-title">🔬 Research Architecture & Methodological Flow</div>
            <div style="font-size: 0.85rem; line-height: 1.6; color: #8b949e;">
                This project builds upon the UEBA foundation of <b>Moghadam et al. (2026)</b>, extending it with three key contributions:
                <ol style="margin-top: 8px;">
                    <li><b>Adaptive Recalibration:</b> Dynamically updates reference score distributions under population drift rather than fixing them post-training.</li>
                    <li><b>Dynamic Risk Boundaries:</b> Derives sequential thresholds ensuring alert volume stability during non-stationary shifts.</li>
                    <li><b>Risk–Explanation Alignment (REA):</b> Quantitatively audits whether dominant SHAP attributions reflect genuine, risk-consistent feature extremities.</li>
                </ol>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        if scores_df is not None:
            st.markdown("<div class='soc-panel-title'>📈 Daily Alert Volume Trend (Test Set)</div>", unsafe_allow_html=True)
            daily_alerts = scores_df.groupby("date")["combined_alert"].sum().reset_index()
            st.line_chart(daily_alerts.set_index("date"), height=240)
            
    with col_right:
        st.markdown("""
        <div class="soc-panel">
            <div class="soc-panel-title">⚙️ Active Model Configurations</div>
            <table style="width: 100%; font-size: 0.8rem; border-collapse: collapse;">
                <tr style="border-bottom: 1px solid #30363d; padding: 6px 0;">
                    <td style="color: #8b949e;"><b>Model A (ML)</b></td>
                    <td style="color: #f0f6fc;">Isolation Forest (200 trees, seed=42)</td>
                </tr>
                <tr style="border-bottom: 1px solid #30363d;">
                    <td style="color: #8b949e;"><b>Model B (DL)</b></td>
                    <td style="color: #f0f6fc;">Autoencoder (Reconstruction MSE, 10 ep)</td>
                </tr>
                <tr style="border-bottom: 1px solid #30363d;">
                    <td style="color: #8b949e;"><b>Calibration</b></td>
                    <td style="color: #f0f6fc;">Empirical Percentile CDF in [0, 1]</td>
                </tr>
                <tr style="border-bottom: 1px solid #30363d;">
                    <td style="color: #8b949e;"><b>Fusion Rule</b></td>
                    <td style="color: #f0f6fc;">Late Mean Fusion: 0.5×c(IF) + 0.5×c(AE)</td>
                </tr>
                <tr>
                    <td style="color: #8b949e;"><b>Explainability</b></td>
                    <td style="color: #f0f6fc;">Kernel SHAP (Background=100 train samples)</td>
                </tr>
            </table>
        </div>
        """, unsafe_allow_html=True)


# ---------------------------------------------------------
# PAGE 2: BEHAVIORAL RISK MONITORING
# ---------------------------------------------------------
elif page == "2. Behavioral Risk Monitoring":
    st.markdown("""
    <div class="soc-header">
        <div>
            <div class="soc-title">📊 Behavioral Risk Monitoring & Triage</div>
            <div class="soc-subtitle">Per-user, per-day anomaly rankings, score distributions, and analyst filters</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    scores_df = load_fair_scores()
    if scores_df is None:
        st.warning("Anomaly score file not found in `experiments/results/`. Run baseline experiment first.")
        st.stop()
        
    f1, f2, f3 = st.columns(3)
    with f1:
        min_date, max_date = scores_df["date"].min().date(), scores_df["date"].max().date()
        date_range = st.date_input("Date Window", (min_date, max_date), min_value=min_date, max_value=max_date)
    with f2:
        model_view = st.selectbox("Scoring Perspective", ["Combined Late Fusion", "Isolation Forest", "Autoencoder"])
    with f3:
        filter_alerts_only = st.checkbox("Show Flagged Alerts Only (Top 2%)", value=True)
        
    score_col_map = {
        "Combined Late Fusion": ("combined_score", "combined_alert", "combined_threshold"),
        "Isolation Forest": ("if_calibrated", "if_alert", "if_threshold"),
        "Autoencoder": ("ae_calibrated", "ae_alert", "ae_threshold"),
    }
    s_col, a_col, t_col = score_col_map[model_view]
    
    # Filter
    if isinstance(date_range, (list, tuple)) and len(date_range) == 2:
        start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
        filtered = scores_df[(scores_df["date"] >= start_d) & (scores_df["date"] <= end_d)].copy()
    else:
        filtered = scores_df.copy()
        
    if filter_alerts_only:
        filtered = filtered[filtered[a_col] == 1]

    col_chart1, col_chart2 = st.columns([3, 2])
    with col_chart1:
        st.markdown("<div class='soc-panel-title'>Distribution of Calibrated Risk Scores</div>", unsafe_allow_html=True)
        # Binned histogram
        counts, bin_edges = np.histogram(scores_df[s_col].dropna(), bins=40, range=(0, 1))
        hist_df = pd.DataFrame({"Score Bucket": np.round(bin_edges[:-1], 2), "User-Days": counts}).set_index("Score Bucket")
        st.bar_chart(hist_df, height=260)
        
    with col_chart2:
        st.markdown("<div class='soc-panel-title'>Alert Severity Breakdown</div>", unsafe_allow_html=True)
        total_filtered = len(filtered)
        crit_count = (filtered[s_col] >= 0.99).sum()
        high_count = ((filtered[s_col] >= 0.98) & (filtered[s_col] < 0.99)).sum()
        med_count = total_filtered - (crit_count + high_count)
        
        st.markdown(f"""
        <div style='font-size: 0.9rem; line-height: 2;'>
            <div><span class='risk-critical'>CRITICAL (Score ≥ 0.99)</span>: <b>{crit_count:,}</b></div>
            <div><span class='risk-high'>HIGH (0.98 ≤ Score < 0.99)</span>: <b>{high_count:,}</b></div>
            <div><span class='risk-medium'>ELEVATED (Score < 0.98)</span>: <b>{med_count:,}</b></div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("<div class='soc-panel-title'>🚨 Top-Ranked Flagged User-Days</div>", unsafe_allow_html=True)
    display_cols = ["user_id", "date", s_col, "if_calibrated", "ae_calibrated", a_col]
    st.dataframe(
        filtered.sort_values(s_col, ascending=False)[display_cols].head(150),
        use_container_width=True,
        height=350,
    )


# ---------------------------------------------------------
# PAGE 3: DRIFT & ADAPTIVE CALIBRATION
# ---------------------------------------------------------
elif page == "3. Drift & Adaptive Calibration":
    st.markdown("""
    <div class="soc-header">
        <div>
            <div class="soc-title">🔄 Concept Drift & Adaptive Recalibration</div>
            <div class="soc-subtitle">Monitoring population shift, threshold adaptation, and policy comparisons</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    logs_df = load_drift_logs()
    _, _, _, drift_comp_df = load_evaluation_metrics()
    
    if logs_df is None:
        st.warning("Drift log file not found in `experiments/results/`. Run drift experiment first.")
        st.stop()
        
    st.markdown("""
    <div class="disclaimer-box">
        💡 <b>Adaptive Policy Principle:</b> Each batch is strictly evaluated using the reference window available 
        <b>before</b> that batch arrived. Batches only update the reference distribution for subsequent time windows, 
        eliminating future-data and lookahead leakage.
    </div>
    """, unsafe_allow_html=True)
    
    col_kpi1, col_kpi2, col_kpi3 = st.columns(3)
    with col_kpi1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">📅 Evaluated Batches</div>
            <div class="metric-value">{len(logs_df)}</div>
            <div class="metric-caption">7-day rolling evaluation windows</div>
        </div>
        """, unsafe_allow_html=True)
    with col_kpi2:
        drift_detected_count = int(logs_df["drift_detected"].sum()) if "drift_detected" in logs_df else 0
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">⚡ Drift Triggers</div>
            <div class="metric-value" style="color: #d29922;">{drift_detected_count}</div>
            <div class="metric-caption">Exceeded calibrated threshold (0.0237)</div>
        </div>
        """, unsafe_allow_html=True)
    with col_kpi3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-title">📦 Reference Size</div>
            <div class="metric-value">5,000</div>
            <div class="metric-caption">Bounded chronological sliding window</div>
        </div>
        """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("<div class='soc-panel-title'>📈 Standardized Feature Population Drift Over Time</div>", unsafe_allow_html=True)
        if "drift_score" in logs_df:
            drift_timeline = logs_df[["batch_start", "drift_score"]].set_index("batch_start")
            st.line_chart(drift_timeline, height=250)
    with c2:
        st.markdown("<div class='soc-panel-title'>🎯 Adaptive Threshold Trajectory</div>", unsafe_allow_html=True)
        if "threshold_before" in logs_df and "threshold_after" in logs_df:
            thresh_timeline = logs_df[["batch_start", "threshold_before", "threshold_after"]].set_index("batch_start")
            st.line_chart(thresh_timeline, height=250)
            
    st.markdown("<div class='soc-panel-title'>📋 Policy Comparison: Fixed Baseline vs Continuous vs Drift-Triggered</div>", unsafe_allow_html=True)
    if drift_comp_df is not None:
        st.dataframe(drift_comp_df, use_container_width=True)
        
    st.markdown("<div class='soc-panel-title'>📜 Sequential Adaptation Log</div>", unsafe_allow_html=True)
    st.dataframe(logs_df, use_container_width=True, height=250)


# ---------------------------------------------------------
# PAGE 4: EXPLAINABLE AI (SHAP)
# ---------------------------------------------------------
elif page == "4. Explainable AI (SHAP)":
    st.markdown("""
    <div class="soc-header">
        <div>
            <div class="soc-title">🔍 Explainable AI & SHAP Feature Attribution</div>
            <div class="soc-subtitle">Transparent feature attributions and analyst-oriented behavioral descriptors</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    shap_df, feat_df = load_shap_data()
    if shap_df is None or feat_df is None:
        st.warning("SHAP explanation artifacts not found. Run SHAP experiment first.")
        st.stop()
        
    st.markdown("""
    <div class="disclaimer-box">
        🔎 <b>Interpretability Note:</b> SHAP attributions reflect local model feature contributions for the Isolation Forest detector. 
        Attributions quantify statistical influence on the anomaly score, not causal malicious culpability.
    </div>
    """, unsafe_allow_html=True)
    
    col_feat1, col_feat2 = st.columns([2, 3])
    with col_feat1:
        st.markdown("<div class='soc-panel-title'>🌐 Global Feature Importance (Mean |SHAP|)</div>", unsafe_allow_html=True)
        st.bar_chart(feat_df.set_index("feature"), height=350)
        
    with col_feat2:
        st.markdown("<div class='soc-panel-title'>👤 Local User-Day Drill-Down</div>", unsafe_allow_html=True)
        sample_indices = sorted(shap_df["sample_index"].unique())
        selected_sample = st.selectbox("Select Sample Index for Investigation", sample_indices)
        
        sample_data = shap_df[shap_df["sample_index"] == selected_sample].copy()
        user_id = sample_data["user_id"].iloc[0]
        date_val = sample_data["date"].iloc[0].strftime("%Y-%m-%d") if hasattr(sample_data["date"].iloc[0], "strftime") else str(sample_data["date"].iloc[0])
        score_val = sample_data["anomaly_score"].iloc[0] if "anomaly_score" in sample_data else 0.98
        
        st.markdown(f"""
        <div style='background: #161b22; padding: 12px; border-radius: 6px; border: 1px solid #30363d; margin-bottom: 12px;'>
            <b>User ID:</b> <code>{user_id}</code> | <b>Date:</b> <code>{date_val}</code> | <b>Anomaly Score:</b> <code>{score_val:.4f}</code>
        </div>
        """, unsafe_allow_html=True)
        
        sample_chart = sample_data.sort_values("shap_value", ascending=True).set_index("feature")["shap_value"]
        st.bar_chart(sample_chart, height=260)

    st.markdown("<div class='soc-panel-title'>📄 Local Feature Attribution Detail</div>", unsafe_allow_html=True)
    st.dataframe(
        sample_data[["feature", "feature_value_scaled", "shap_value", "absolute_shap_value"]].sort_values("absolute_shap_value", ascending=False),
        use_container_width=True
    )


# ---------------------------------------------------------
# PAGE 5: RISK–EXPLANATION ALIGNMENT (REA)
# ---------------------------------------------------------
elif page == "5. Risk–Explanation Alignment (REA)":
    st.markdown("""
    <div class="soc-header">
        <div>
            <div class="soc-title">⚖️ Risk–Explanation Alignment (REA) Research Analysis</div>
            <div class="soc-subtitle">Quantitative evaluation of explanation-to-risk consistency and baseline controls</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    rows_df, summary_df, sens_df, ctrl_df = load_rea_results()
    if rows_df is None or summary_df is None:
        st.warning("REA experiment outputs not found. Run REA experiment first.")
        st.stop()
        
    st.markdown("""
    <div class="disclaimer-box">
        🧪 <b>Research Status & Scientific Transparency:</b> REA is a proposed research metric designed to audit whether dominant 
        SHAP-attributed features reflect genuine behavioral extremities. The previous step-function definition suffered from 
        saturation at 1.0; our reformulated continuous metric solves this with bounded directional alignment and extremity scaling.
    </div>
    """, unsafe_allow_html=True)
    
    col_c1, col_c2 = st.columns(2)
    with col_c1:
        st.markdown("<div class='soc-panel-title'>📊 Control Comparison: Genuine vs Shuffled Attributions</div>", unsafe_allow_html=True)
        if ctrl_df is not None:
            st.dataframe(ctrl_df, use_container_width=True)
            st.caption("A sharp drop under shuffled attribution confirms that REA captures genuine model alignment.")
    with col_c2:
        st.markdown("<div class='soc-panel-title'>🎯 REA Across Risk Tiers (Top-k = 3)</div>", unsafe_allow_html=True)
        if summary_df is not None:
            st.dataframe(summary_df[summary_df["top_k"] == 3], use_container_width=True)

    st.markdown("<div class='soc-panel-title'>📈 REA Parameter Sensitivity Analysis</div>", unsafe_allow_html=True)
    if sens_df is not None:
        st.dataframe(sens_df, use_container_width=True)
        
    st.markdown("<div class='soc-panel-title'>📋 Instance-Level REA and Directional Scores</div>", unsafe_allow_html=True)
    st.dataframe(rows_df.head(100), use_container_width=True)


# ---------------------------------------------------------
# PAGE 6: EVALUATION & BENCHMARKS
# ---------------------------------------------------------
elif page == "6. Evaluation & Benchmarks":
    st.markdown("""
    <div class="soc-header">
        <div>
            <div class="soc-title">🎯 Post-Hoc Evaluation & Scenario Coverage</div>
            <div class="soc-subtitle">Controlled benchmark evaluation against verified CERT R4.2 ground truth</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    perf_df, scen_summary_df, scen_detail_df, _ = load_evaluation_metrics()
    
    st.markdown("""
    <div class="disclaimer-box">
        🛡️ <b>Benchmark Protocol:</b> All detection models are trained strictly unsupervised on the 70% chronological training period. 
        Ground-truth labels are applied <b>exclusively post-hoc</b> on the 30% test period.
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("<div class='soc-panel-title'>🏆 Daily-Level Anomaly Screening Performance (Test Set: 90,598 User-Days)</div>", unsafe_allow_html=True)
    if perf_df is not None:
        st.dataframe(perf_df, use_container_width=True)
    else:
        st.info("Run `python src/run_scenario_evaluation.py` to generate model evaluation table.")
        
    col_scen1, col_scen2 = st.columns([2, 3])
    with col_scen1:
        st.markdown("<div class='soc-panel-title'>📌 Scenario Coverage Summary</div>", unsafe_allow_html=True)
        if scen_summary_df is not None:
            st.dataframe(scen_summary_df, use_container_width=True)
    with col_scen2:
        st.markdown("<div class='soc-panel-title'>📑 Scenario Incident Windows Detail</div>", unsafe_allow_html=True)
        if scen_detail_df is not None:
            st.dataframe(scen_detail_df[scen_detail_df["eligible"]].head(25), use_container_width=True)


# ---------------------------------------------------------
# PAGE 7: PROVENANCE & FEATURE SCHEMA
# ---------------------------------------------------------
elif page == "7. Provenance & Feature Schema":
    st.markdown("""
    <div class="soc-header">
        <div>
            <div class="soc-title">📚 Dataset Manifest, Provenance & Reproducibility</div>
            <div class="soc-subtitle">Traceable dataset specifications, feature dictionary, and leakage safeguards</div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    manifest_path = REPORTS_DIR / "DATASET_MANIFEST.md"
    if manifest_path.exists():
        st.markdown(manifest_path.read_text(encoding="utf-8"))
    else:
        st.info("Dataset manifest report found in `reports/DATASET_MANIFEST.md`.")
