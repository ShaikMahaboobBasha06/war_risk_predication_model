"""
Conflict Risk Model — Streamlit app.

Predicts a country's conflict-risk category (ACLED-style: Low/Inactive,
Turbulent, High, Extreme) from its recent military spending behaviour.

Run locally:    streamlit run app.py
Deploy:         push this repo to GitHub, then deploy on share.streamlit.io
"""

import os

import joblib
import pandas as pd
import streamlit as st

from src.feature_engineering import FEATURE_COLUMNS

BASE_DIR = os.path.dirname(__file__)
MODEL_PATH = os.path.join(BASE_DIR, 'model', 'conflict_risk_model.joblib')
PREDICTIONS_PATH = os.path.join(BASE_DIR, 'data', 'predictions.csv')

RISK_COLORS = {
    'Low/Inactive': '#2E7D32',
    'Turbulent': '#F9A825',
    'High': '#EF6C00',
    'Extreme': '#C62828',
}

st.set_page_config(page_title="Conflict Risk Model", page_icon="🌍", layout="wide")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_predictions():
    return pd.read_csv(PREDICTIONS_PATH)


def main():
    st.title("🌍 Conflict Risk Model")
    st.caption(
        "Predicts a country's conflict-risk category from military spending "
        "behaviour (SIPRI) and compares it against ACLED's actual 2025 Conflict Index."
    )

    with st.expander("⚠️ What this model can and can't do", expanded=False):
        st.markdown(
            "- Trained on **military expenditure trends** (SIPRI, 1960–2025) "
            "and **ACLED's Conflict Index** (a 12-month risk snapshot, not event-level data).\n"
            "- This model estimates *relative risk category*, not a war's start date "
            "or which specific countries will fight — that needs dyadic, event-level "
            "conflict data this project does not have.\n"
            "- Cross-validated balanced accuracy is **~0.42** on 4 classes — real signal, "
            "far from perfect. Spearman rank correlation vs ACLED's actual ranking is **~0.49**.\n"
            "- High military spending signals militarization, not necessarily active conflict "
            "— false positives (e.g. heavily-armed but currently stable states) are expected."
        )

    model = load_model()
    preds = load_predictions()

    tab1, tab2, tab3 = st.tabs(["📊 Country Rankings", "🔍 Explore a Country", "🧮 Try Your Own Numbers"])

    # ---------------- Tab 1: rankings ----------------
    with tab1:
        col1, col2 = st.columns([1, 3])
        with col1:
            level_filter = st.multiselect(
                "Filter by predicted risk level",
                options=list(RISK_COLORS.keys()),
                default=list(RISK_COLORS.keys()),
            )
        filtered = preds[preds['predicted_risk_label'].isin(level_filter)]

        st.dataframe(
            filtered[['Country', 'Index Level', 'Index Ranking',
                      'predicted_risk_label', 'predicted_risk_score', 'our_predicted_rank']]
            .rename(columns={
                'Index Level': 'ACLED Actual Level',
                'Index Ranking': 'ACLED Actual Rank',
                'predicted_risk_label': 'Our Predicted Level',
                'predicted_risk_score': 'Our Risk Score (0-3)',
                'our_predicted_rank': 'Our Predicted Rank',
            })
            .sort_values('Our Predicted Rank'),
            use_container_width=True,
            height=500,
        )

        st.subheader("Top 20 Countries by Predicted Risk Score")
        top20 = (
            preds.sort_values('predicted_risk_score', ascending=False)
            .head(20)
            .set_index('Country')['predicted_risk_score']
            .sort_values()
        )
        st.bar_chart(top20, horizontal=True)

    # ---------------- Tab 2: single country ----------------
    with tab2:
        country = st.selectbox("Pick a country", sorted(preds['Country'].unique()))
        row = preds[preds['Country'] == country].iloc[0]

        c1, c2, c3 = st.columns(3)
        c1.metric("ACLED Actual Level", row['Index Level'])
        c2.metric("Our Predicted Level", row['predicted_risk_label'])
        c3.metric("ACLED Actual Rank (of 168)", int(row['Index Ranking']) if pd.notna(row['Index Ranking']) else "—")

        st.subheader("Spending features used by the model")
        feat_display = row[FEATURE_COLUMNS].rename({
            'latest_spend': 'Latest military spend (US$m)',
            'spend_cagr_5y': 'Spending CAGR (recent years)',
            'spend_volatility': 'Spending volatility (YoY std dev)',
            'spend_yoy_latest': 'Latest year-over-year change',
            'spend_trend_slope': 'Spending trend slope (normalized)',
            'spend_share_global': 'Share of global military spending',
            'spend_rank_global': 'Global spending rank',
            'spend_rank_percentile': 'Spending percentile',
            'cagr_rank_global': 'Spending growth rank',
        })
        st.dataframe(feat_display.to_frame('Value'), use_container_width=True)

    # ---------------- Tab 3: manual prediction ----------------
    with tab3:
        st.write("Enter hypothetical spending metrics to see what risk category the model predicts.")
        col1, col2, col3 = st.columns(3)
        with col1:
            latest_spend = st.number_input("Latest military spend (US$m)", min_value=0.0, value=5000.0, step=100.0)
            spend_share_global = st.number_input("Share of global military spending", min_value=0.0, max_value=1.0, value=0.01, step=0.001, format="%.4f")
            spend_rank_global = st.number_input("Approx. global spending rank (1=highest)", min_value=1, value=40)
        with col2:
            spend_cagr_5y = st.number_input("5-year spending CAGR", min_value=-1.0, max_value=2.0, value=0.05, step=0.01, format="%.2f")
            spend_yoy_latest = st.number_input("Latest year-over-year change", min_value=-1.0, max_value=3.0, value=0.05, step=0.01, format="%.2f")
            cagr_rank_global = st.number_input("Approx. spending-growth rank", min_value=1, value=80)
        with col3:
            spend_volatility = st.number_input("Spending volatility (std dev of YoY %)", min_value=0.0, max_value=2.0, value=0.1, step=0.01, format="%.2f")
            spend_trend_slope = st.number_input("Spending trend slope (normalized)", min_value=-1.0, max_value=1.0, value=0.05, step=0.01, format="%.2f")
            spend_rank_percentile = st.slider("Spending percentile (0=lowest, 1=highest)", 0.0, 1.0, 0.7)

        if st.button("Predict risk category", type="primary"):
            input_df = pd.DataFrame([{
                'latest_spend': latest_spend,
                'spend_cagr_5y': spend_cagr_5y,
                'spend_volatility': spend_volatility,
                'spend_yoy_latest': spend_yoy_latest,
                'spend_trend_slope': spend_trend_slope,
                'spend_share_global': spend_share_global,
                'spend_rank_global': spend_rank_global,
                'spend_rank_percentile': spend_rank_percentile,
                'cagr_rank_global': cagr_rank_global,
            }])[FEATURE_COLUMNS]

            pred = model.predict(input_df)[0]
            proba = model.predict_proba(input_df)[0]
            classes = model.named_steps['clf'].classes_

            st.success(f"Predicted risk category: **{pred}**")
            proba_df = pd.DataFrame({'Risk Level': classes, 'Probability': proba}).sort_values('Probability', ascending=False)
            st.bar_chart(proba_df.set_index('Risk Level'))

    st.divider()
    st.caption(
        "Data: SIPRI Military Expenditure Database (1960-2025) and ACLED Conflict Index "
        "(Dec 2024-Nov 2025). Model: Random Forest classifier. Not for operational or "
        "policy use — this is an educational/portfolio project."
    )


if __name__ == '__main__':
    main()
