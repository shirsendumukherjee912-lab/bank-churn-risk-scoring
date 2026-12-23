import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Bank Customer Churn Risk Scoring",
    page_icon="🏦",
    layout="wide"
)

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df_out = df.copy()
    drop_cols = [c for c in ['Year', 'CustomerId', 'Surname', 'Exited'] if c in df_out.columns]
    df_out = df_out.drop(columns=drop_cols, errors='ignore')
    df_out['BalanceToSalary'] = df_out['Balance'] / (df_out['EstimatedSalary'] + 1.0)
    df_out['ProductDensity'] = df_out['NumOfProducts'] / (df_out['Tenure'] + 1.0)
    df_out['EngagementProduct'] = df_out['IsActiveMember'] * df_out['NumOfProducts']
    df_out['AgeTenure'] = df_out['Age'] * df_out['Tenure']
    return df_out

@st.cache_resource
def load_assets():
    model = joblib.load('best_churn_model.pkl')
    df = pd.read_csv('European_Bank.csv')
    comp_df = pd.read_csv('model_comparison.csv')
    fi_df = pd.read_csv('feature_importances.csv')
    return model, df, comp_df, fi_df

try:
    model, df, comp_df, fi_df = load_assets()
except Exception as e:
    st.error(f"Missing required files. Make sure you ran `python train_model.py` first. Error: {e}")
    st.stop()

# Compute probabilities for entire portfolio
X_all = engineer_features(df)
df['Churn_Probability'] = model.predict_proba(X_all)[:, 1]
df['Risk_Tier'] = pd.cut(
    df['Churn_Probability'],
    bins=[-0.01, 0.30, 0.60, 1.0],
    labels=['Low Risk', 'Medium Risk', 'High Risk']
)

st.title("🏦 Predictive Modeling & Risk Scoring for Bank Customer Churn")
st.markdown("Interactive decision-intelligence dashboard powered by **Gradient Boosting** on the European Bank dataset.")

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Portfolio Overview",
    "🧮 Churn Risk Calculator",
    "🎛️ What-If Simulator",
    "🔍 Explainability & Models"
])

# --- TAB 1: OVERVIEW ---
with tab1:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Customers", f"{len(df):,}")
    c2.metric("Actual Churn Rate", f"{df['Exited'].mean()*100:.2f}%")
    c3.metric("Avg Predicted Risk", f"{df['Churn_Probability'].mean()*100:.2f}%")
    c4.metric("High-Risk Customers (>60%)", f"{(df['Risk_Tier'] == 'High Risk').sum():,}")

    st.subheader("Churn Probability Distribution")
    fig_dist = px.histogram(
        df, x="Churn_Probability", color="Risk_Tier", nbins=40,
        color_discrete_map={"Low Risk": "#2ecc71", "Medium Risk": "#f39c12", "High Risk": "#e74c3c"},
        labels={"Churn_Probability": "Predicted Churn Probability"},
        title="Customer Distribution by Predicted Churn Risk"
    )
    st.plotly_chart(fig_dist, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        geo_churn = df.groupby('Geography')['Exited'].mean().reset_index()
        geo_churn['Churn Rate (%)'] = geo_churn['Exited'] * 100
        fig_geo = px.bar(
            geo_churn, x='Geography', y='Churn Rate (%)', color='Geography',
            title="Churn Rate by Geography"
        )
        st.plotly_chart(fig_geo, use_container_width=True)
    with col_b:
        gen_churn = df.groupby('Gender')['Exited'].mean().reset_index()
        gen_churn['Churn Rate (%)'] = gen_churn['Exited'] * 100
        fig_gen = px.bar(
            gen_churn, x='Gender', y='Churn Rate (%)', color='Gender',
            title="Churn Rate by Gender"
        )
        st.plotly_chart(fig_gen, use_container_width=True)

# --- TAB 2: RISK CALCULATOR ---
with tab2:
    st.subheader("Individual Customer Churn Risk Calculator")
    with st.form("churn_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            credit_score = st.number_input("Credit Score", 300, 900, 650)
            geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
            gender = st.selectbox("Gender", ["Male", "Female"])
        with col2:
            age = st.slider("Age", 18, 92, 42)
            tenure = st.slider("Tenure (Years)", 0, 10, 5)
            num_products = st.selectbox("Number of Products", [1, 2, 3, 4], index=0)
        with col3:
            balance = st.number_input("Account Balance (€)", 0.0, 300000.0, 100000.0, step=1000.0)
            estimated_salary = st.number_input("Estimated Salary (€)", 0.0, 250000.0, 80000.0, step=1000.0)
            has_cr_card = st.selectbox("Has Credit Card?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
            is_active = st.selectbox("Is Active Member?", [1, 0], format_func=lambda x: "Yes" if x == 1 else "No")
        submitted = st.form_submit_button("Calculate Churn Risk")

    if submitted:
        input_df = pd.DataFrame([{
            'CreditScore': credit_score,
            'Geography': geography,
            'Gender': gender,
            'Age': age,
            'Tenure': tenure,
            'Balance': balance,
            'NumOfProducts': num_products,
            'HasCrCard': has_cr_card,
            'IsActiveMember': is_active,
            'EstimatedSalary': estimated_salary
        }])
        input_eng = engineer_features(input_df)
        prob = model.predict_proba(input_eng)[0][1]

        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            title={'text': "Churn Probability (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'bar': {'color': "#2c3e50"},
                'steps': [
                    {'range': [0, 30], 'color': "#2ecc71"},
                    {'range': [30, 60], 'color': "#f39c12"},
                    {'range': [60, 100], 'color': "#e74c3c"}
                ]
            }
        ))
        st.plotly_chart(fig_gauge, use_container_width=True)

        if prob >= 0.60:
            st.error(f"**High Risk ({prob*100:.1f}%)** — Prioritize immediate retention outreach.")
        elif prob >= 0.30:
            st.warning(f"**Medium Risk ({prob*100:.1f}%)** — Monitor engagement and consider targeted offers.")
        else:
            st.success(f"**Low Risk ({prob*100:.1f}%)** — Customer is likely to be retained.")

# --- TAB 3: WHAT-IF SIMULATOR ---
with tab3:
    st.subheader("What-If Scenario Simulator")
    st.write("Adjust engagement and product count to see how retention actions change churn probability in real time.")

    sc1, sc2 = st.columns(2)
    with sc1:
        sim_age = st.slider("Customer Age", 18, 92, 48, key="sim_age")
        sim_geo = st.selectbox("Geography", ["Germany", "France", "Spain"], key="sim_geo")
        sim_gender = st.selectbox("Gender", ["Female", "Male"], key="sim_gender")
        sim_balance = st.number_input("Balance (€)", 0.0, 250000.0, 120000.0, step=5000.0, key="sim_bal")
    with sc2:
        sim_products = st.slider("Number of Products (Adjust!)", 1, 4, 1, key="sim_prod")
        sim_active = st.radio("Active Member Status (Adjust!)", [0, 1], format_func=lambda x: "Active (1)" if x == 1 else "Inactive (0)", key="sim_act")
        sim_credit = st.slider("Credit Score", 350, 850, 620, key="sim_cred")
        sim_tenure = st.slider("Tenure (Years)", 0, 10, 4, key="sim_ten")

    sim_df = pd.DataFrame([{
        'CreditScore': sim_credit, 'Geography': sim_geo, 'Gender': sim_gender,
        'Age': sim_age, 'Tenure': sim_tenure, 'Balance': sim_balance,
        'NumOfProducts': sim_products, 'HasCrCard': 1, 'IsActiveMember': sim_active,
        'EstimatedSalary': 90000.0
    }])
    sim_prob = model.predict_proba(engineer_features(sim_df))[0][1]

    # Baseline comparison (Inactive, 1 product)
    base_df = sim_df.copy()
    base_df['IsActiveMember'] = 0
    base_df['NumOfProducts'] = 1
    base_prob = model.predict_proba(engineer_features(base_df))[0][1]

    m1, m2, m3 = st.columns(3)
    m1.metric("Baseline Risk (Inactive, 1 Product)", f"{base_prob*100:.1f}%")
    m2.metric("Simulated Risk", f"{sim_prob*100:.1f}%", delta=f"{(sim_prob - base_prob)*100:.1f}%", delta_color="inverse")
    m3.metric("Risk Reduction", f"{max(0, (base_prob - sim_prob)*100):.1f} pts")

# --- TAB 4: EXPLAINABILITY & MODELS ---
with tab4:
    st.subheader("Model Performance Comparison")
    st.dataframe(comp_df, use_container_width=True)

    st.subheader("Top Feature Importances (Gradient Boosting)")
    fig_fi = px.bar(
        fi_df.head(12).sort_values(by='Importance', ascending=True),
        x='Importance', y='Feature', orientation='h',
        title="Key Drivers of Bank Customer Churn"
    )
    st.plotly_chart(fig_fi, use_container_width=True)
