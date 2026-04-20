"""
dashboard.py - Streamlit Frontend for Churn Prediction System
Two modes: Single Customer Prediction | Bulk Dashboard
"""
import streamlit as st
import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

API = "http://localhost:8000"

st.set_page_config(page_title="Churn Prediction & Retention", page_icon="📊", layout="wide", initial_sidebar_state="collapsed")

# -- CUSTOM CSS ---------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
.stApp { font-family: 'Inter', sans-serif; }

.main-header {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    padding: 2rem 2.5rem; border-radius: 16px; margin-bottom: 2rem;
    color: white; text-align: center;
}
.main-header h1 {
    font-size: 2rem; font-weight: 700; margin: 0;
    background: linear-gradient(90deg, #00d2ff, #7a5cfa, #ff6fd8);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.main-header p { color: #a0a0cc; margin: 0.5rem 0 0 0; font-size: 0.95rem; }

.kpi-card {
    background: linear-gradient(145deg, #1a1a2e, #16213e);
    border: 1px solid #2a2a4a; border-radius: 14px;
    padding: 1.4rem; text-align: center;
    transition: transform 0.2s, box-shadow 0.2s;
}
.kpi-card:hover { transform: translateY(-3px); box-shadow: 0 8px 25px rgba(122,92,250,0.15); }
.kpi-value { font-size: 2rem; font-weight: 700; margin: 0.3rem 0; }
.kpi-label { font-size: 0.8rem; color: #8888aa; text-transform: uppercase; letter-spacing: 1px; }

.risk-high { background: linear-gradient(135deg, #ff416c, #ff4b2b); color: white; padding: 6px 18px; border-radius: 20px; font-weight: 600; font-size: 0.85rem; display: inline-block; }
.risk-medium { background: linear-gradient(135deg, #f7971e, #ffd200); color: #1a1a2e; padding: 6px 18px; border-radius: 20px; font-weight: 600; font-size: 0.85rem; display: inline-block; }
.risk-low { background: linear-gradient(135deg, #11998e, #38ef7d); color: #1a1a2e; padding: 6px 18px; border-radius: 20px; font-weight: 600; font-size: 0.85rem; display: inline-block; }

.action-box {
    background: linear-gradient(145deg, #0d1b2a, #1b2838);
    border-left: 4px solid #7a5cfa; border-radius: 0 12px 12px 0;
    padding: 1.2rem 1.5rem; margin: 1rem 0; font-size: 1rem;
}

div[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1a1a2e, #16213e);
    border: 1px solid #2a2a4a; border-radius: 14px; padding: 1rem;
}
</style>
""", unsafe_allow_html=True)

# -- HEADER -------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>Customer Churn Prediction & Retention System</h1>
    <p>AI-powered churn prediction with explainability | XGBoost + SHAP | Telecom Dataset</p>
</div>
""", unsafe_allow_html=True)

tab1, tab2 = st.tabs(["Single Customer Prediction", "Bulk Dashboard"])

# ==============================================================================
# TAB 1: SINGLE CUSTOMER
# ==============================================================================
with tab1:
    col_form, col_result = st.columns([1, 1.2], gap="large")

    with col_form:
        st.markdown("### Customer Details")
        account_length = st.slider("Account Length (days)", 1, 250, 100)
        customer_service_calls = st.slider("Customer Service Calls", 0, 9, 1)

        st.markdown("#### Plan Info")
        pc1, pc2 = st.columns(2)
        intl_plan = pc1.selectbox("International Plan", [0, 1], format_func=lambda x: ["No", "Yes"][x])
        vmail_plan = pc2.selectbox("Voice Mail Plan", [0, 1], format_func=lambda x: ["No", "Yes"][x])
        vmail_msgs = st.number_input("Voicemail Messages", 0, 50, 0 if vmail_plan == 0 else 20)

        st.markdown("#### Usage & Charges")
        uc1, uc2 = st.columns(2)
        day_min = uc1.number_input("Day Minutes", 0.0, 400.0, 180.0, step=10.0)
        day_chg = uc2.number_input("Day Charge ($)", 0.0, 70.0, 30.0, step=1.0)
        uc3, uc4 = st.columns(2)
        eve_min = uc3.number_input("Evening Minutes", 0.0, 400.0, 200.0, step=10.0)
        eve_chg = uc4.number_input("Evening Charge ($)", 0.0, 35.0, 17.0, step=1.0)
        uc5, uc6 = st.columns(2)
        night_min = uc5.number_input("Night Minutes", 0.0, 400.0, 200.0, step=10.0)
        night_chg = uc6.number_input("Night Charge ($)", 0.0, 20.0, 9.0, step=1.0)
        uc7, uc8 = st.columns(2)
        intl_min = uc7.number_input("Intl Minutes", 0.0, 20.0, 10.0, step=1.0)
        intl_calls = uc8.number_input("Intl Calls", 0, 20, 3)
        intl_chg = st.number_input("Intl Charge ($)", 0.0, 6.0, 2.7, step=0.1)

        predict_btn = st.button("Predict Churn Risk", use_container_width=True, type="primary")

    with col_result:
        st.markdown("### Prediction Results")

        if predict_btn:
            payload = {
                "account_length": account_length,
                "international_plan": intl_plan,
                "voice_mail_plan": vmail_plan,
                "number_vmail_messages": vmail_msgs,
                "total_day_minutes": day_min,
                "total_day_charge": day_chg,
                "total_eve_minutes": eve_min,
                "total_eve_charge": eve_chg,
                "total_night_minutes": night_min,
                "total_night_charge": night_chg,
                "total_intl_minutes": intl_min,
                "total_intl_calls": intl_calls,
                "total_intl_charge": intl_chg,
                "customer_service_calls": customer_service_calls,
            }
            try:
                resp = requests.post(f"{API}/predict", json=payload, timeout=10)
                if resp.status_code == 200:
                    r = resp.json()
                    prob = r["churn_probability"]
                    risk = r["risk_level"]

                    badge_class = f"risk-{risk.lower()}"
                    st.markdown(f'<div style="text-align:center;margin:1rem 0;"><span class="{badge_class}">{risk} Risk - {prob}% Churn Probability</span></div>', unsafe_allow_html=True)

                    k1, k2, k3 = st.columns(3)
                    k1.metric("Churn Probability", f"{prob}%")
                    k2.metric("Risk Level", risk)
                    k3.metric("Est. ROI Saved", f"${r['estimated_roi']:,.0f}")

                    st.markdown(f"""<div class="action-box">
                        <strong>Recommended Action:</strong><br>
                        {r['recommended_action']}<br>
                        <small style="color:#8888aa;">Retention cost: ${r['retention_cost']:,} | Projected ROI: ${r['estimated_roi']:,.0f}</small>
                    </div>""", unsafe_allow_html=True)

                    st.markdown("#### Why is this customer at risk?")
                    drivers = r["top_churn_drivers"]
                    if drivers:
                        features = [d[0] for d in drivers]
                        values = [d[1] for d in drivers]
                        colors = ["#ff416c" if v > 0 else "#38ef7d" for v in values]

                        fig, ax = plt.subplots(figsize=(8, 3.5))
                        fig.patch.set_facecolor("#0e1117")
                        ax.set_facecolor("#0e1117")
                        bars = ax.barh(features[::-1], values[::-1], color=colors[::-1], height=0.6, edgecolor="none")
                        ax.axvline(x=0, color="#444", linewidth=0.8, linestyle="--")
                        ax.set_xlabel("SHAP Value (impact on churn prediction)", color="#aaa", fontsize=9)
                        ax.tick_params(colors="#ccc", labelsize=9)
                        for spine in ax.spines.values():
                            spine.set_visible(False)
                        ax.set_title("Top Churn Drivers", color="#fff", fontsize=12, fontweight="bold", pad=12)
                        for bar, val in zip(bars, values[::-1]):
                            x_pos = bar.get_width()
                            ax.text(x_pos + (0.005 if val >= 0 else -0.005), bar.get_y() + bar.get_height()/2,
                                    f"{val:+.3f}", va="center", ha="left" if val >= 0 else "right",
                                    color="#ccc", fontsize=8)
                        plt.tight_layout()
                        st.pyplot(fig)
                        plt.close()
                        st.caption("Red = pushes toward churn  |  Green = pushes away from churn")
                else:
                    st.error(f"Backend error: {resp.status_code} - {resp.text}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to FastAPI backend. Make sure uvicorn app:app --reload is running on port 8000.")
        else:
            st.info("Fill in customer details and click **Predict Churn Risk** to see results.")


# ==============================================================================
# TAB 2: BULK DASHBOARD
# ==============================================================================
with tab2:
    st.markdown("### Bulk Customer Churn Dashboard")
    st.markdown("Upload a spreadsheet containing customer data to run batch predictions.")

    uploaded_file = st.file_uploader("Upload Customer Data (CSV or Excel)", type=["csv", "xlsx"])
    
    if uploaded_file is not None:
        try:
            if uploaded_file.name.endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            else:
                df = pd.read_excel(uploaded_file)
            
            st.success(f"Successfully loaded {len(df)} customers from {uploaded_file.name}!")
            
            # Show a small preview
            with st.expander("Preview Uploaded Data"):
                st.dataframe(df.head(3), use_container_width=True)
                
        except Exception as e:
            st.error(f"Error reading file: {e}")
            st.stop()
    else:
        st.info("Please upload a file to continue. A mock dataset 'mock_bulk_data.xlsx' is available in your project folder.")
        st.stop()

    if st.button("Run Batch Predictions", use_container_width=True, type="primary"):
        with st.spinner("Running predictions for all customers..."):
            batch_payload = []
            for _, row in df.iterrows():
                batch_payload.append({
                    "account_length": int(row["Account length"]),
                    "international_plan": int(row["International plan"]),
                    "voice_mail_plan": int(row["Voice mail plan"]),
                    "number_vmail_messages": int(row["Number vmail messages"]),
                    "total_day_minutes": float(row["Total day minutes"]),
                    "total_day_charge": float(row["Total day charge"]),
                    "total_eve_minutes": float(row["Total eve minutes"]),
                    "total_eve_charge": float(row["Total eve charge"]),
                    "total_night_minutes": float(row["Total night minutes"]),
                    "total_night_charge": float(row["Total night charge"]),
                    "total_intl_minutes": float(row["Total intl minutes"]),
                    "total_intl_calls": int(row["Total intl calls"]),
                    "total_intl_charge": float(row["Total intl charge"]),
                    "customer_service_calls": int(row["Customer service calls"]),
                })
            try:
                resp = requests.post(f"{API}/predict-batch", json=batch_payload, timeout=120)
                if resp.status_code == 200:
                    results = resp.json()
                    res_df = pd.DataFrame(results)
                    display_df = df[["Account length", "International plan", "Customer service calls", "Total day charge", "Total eve charge"]].copy()
                    display_df["Churn Prob (%)"] = res_df["churn_probability"]
                    display_df["Risk Level"] = res_df["risk_level"]
                    display_df["Recommended Action"] = res_df["recommended_action"]
                    display_df["Est. ROI ($)"] = res_df["estimated_roi"]
                    st.session_state["batch_results"] = display_df
                    st.session_state["res_df"] = res_df
                else:
                    st.error(f"Backend error: {resp.status_code}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to FastAPI backend.")

    if "batch_results" in st.session_state:
        display_df = st.session_state["batch_results"]
        res_df = st.session_state["res_df"]

        total = len(display_df)
        high_risk = (res_df["risk_level"] == "High").sum()
        med_risk = (res_df["risk_level"] == "Medium").sum()
        low_risk = (res_df["risk_level"] == "Low").sum()
        total_roi = res_df["estimated_roi"].sum()
        total_cost = res_df["retention_cost"].sum()
        avg_prob = res_df["churn_probability"].mean()

        k1, k2, k3, k4 = st.columns(4)
        k1.markdown(f'<div class="kpi-card"><div class="kpi-label">Total Customers</div><div class="kpi-value" style="color:#7a5cfa;">{total}</div></div>', unsafe_allow_html=True)
        k2.markdown(f'<div class="kpi-card"><div class="kpi-label">High Risk</div><div class="kpi-value" style="color:#ff416c;">{high_risk}</div></div>', unsafe_allow_html=True)
        k3.markdown(f'<div class="kpi-card"><div class="kpi-label">Projected Revenue Saved</div><div class="kpi-value" style="color:#38ef7d;">${total_roi:,.0f}</div></div>', unsafe_allow_html=True)
        k4.markdown(f'<div class="kpi-card"><div class="kpi-label">Retention Spend</div><div class="kpi-value" style="color:#ffd200;">${total_cost:,.0f}</div></div>', unsafe_allow_html=True)

        st.markdown("<br>", unsafe_allow_html=True)
        s1, s2, s3 = st.columns(3)
        s1.metric("Avg Churn Probability", f"{avg_prob:.1f}%")
        s2.metric("Medium Risk", f"{med_risk}")
        s3.metric("Low Risk", f"{low_risk}")

        st.markdown("---")

        risk_filter = st.multiselect("Filter by Risk Level", ["High", "Medium", "Low"], default=["High", "Medium", "Low"])
        filtered = display_df[display_df["Risk Level"].isin(risk_filter)]

        def color_risk(val):
            if val == "High": return "background-color: #ff416c22; color: #ff416c; font-weight: 600"
            elif val == "Medium": return "background-color: #ffd20022; color: #ffd200; font-weight: 600"
            return "background-color: #38ef7d22; color: #38ef7d; font-weight: 600"

        styled = filtered.style.applymap(color_risk, subset=["Risk Level"])
        st.dataframe(styled, use_container_width=True, height=500)
        st.caption(f"Showing {len(filtered)} of {total} customers")
    else:
        st.info("Click **Run Batch Predictions** to analyze all customers.")
