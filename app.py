import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Shopper Spectrum Enterprise",
    page_icon="🛒",
    layout="wide"
)

# ===============================
# CUSTOM CSS
# ===============================
st.markdown("""
<style>
.main-header{
    text-align:center;
    padding:20px;
    border-radius:15px;
    background:linear-gradient(135deg,#1e3a8a,#0f172a);
    color:white;
    margin-bottom:20px;
}

.card{
    background:white;
    padding:20px;
    border-radius:15px;
    box-shadow:0px 4px 10px rgba(0,0,0,0.1);
    margin:10px;
}

.metric{
    color:#10b981;
    font-size:22px;
    font-weight:bold;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# LOAD MODELS
# ===============================
@st.cache_resource
def load_models():
    scaler = joblib.load("production_scaler.pkl")
    kmeans = joblib.load("production_kmeans_model.pkl")
    similarity_df = joblib.load("production_item_similarity.pkl")

    return scaler, kmeans, similarity_df

try:
    scaler, kmeans, similarity_df = load_models()

except Exception as e:
    st.error(f"Model Loading Error : {e}")
    st.stop()

# ===============================
# HEADER
# ===============================
st.markdown("""
<div class="main-header">
<h1>🛒 Shopper Spectrum Analytics Portal</h1>
<p>Customer Segmentation + Product Recommendation System</p>
</div>
""", unsafe_allow_html=True)

# ===============================
# SIDEBAR
# ===============================
module = st.sidebar.radio(
    "Choose Module",
    [
        "🛒 Product Recommendation",
        "🎯 Customer Segmentation"
    ]
)

# =====================================================
# PRODUCT RECOMMENDATION
# =====================================================
if module == "🛒 Product Recommendation":

    st.subheader("Product Recommendation Engine")

    products = sorted(similarity_df.index.tolist())

    selected_product = st.selectbox(
        "Select Product",
        products
    )

    if st.button("Get Recommendations"):

        recommendations = (
            similarity_df[selected_product]
            .sort_values(ascending=False)
            .iloc[1:6]
        )

        st.success(
            f"Top Recommendations for {selected_product}"
        )

        cols = st.columns(5)

        for i, (product, score) in enumerate(recommendations.items()):

            with cols[i]:

                st.markdown(
                    f"""
                    <div class="card">
                    <h4>#{i+1}</h4>
                    <p>{product}</p>
                    <hr>
                    <div class="metric">
                    {round(score*100,2)}%
                    </div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

# =====================================================
# CUSTOMER SEGMENTATION
# =====================================================
else:

    st.subheader("Customer Segmentation Engine")

    c1, c2, c3 = st.columns(3)

    with c1:
        recency = st.number_input(
            "Recency",
            min_value=1,
            value=30
        )

    with c2:
        frequency = st.number_input(
            "Frequency",
            min_value=1,
            value=10
        )

    with c3:
        monetary = st.number_input(
            "Monetary",
            min_value=1.0,
            value=500.0
        )

    if st.button("Predict Customer Segment"):

        data = np.array([
            [
                recency,
                frequency,
                monetary
            ]
        ])

        scaled = scaler.transform(data)

        cluster = kmeans.predict(scaled)[0]

        segment_names = {
            0: "💎 High Value Customer",
            1: "📈 Regular Customer",
            2: "⚠️ At Risk Customer",
            3: "🌱 Occasional Customer"
        }

        segment = segment_names.get(
            cluster,
            "Unknown Segment"
        )

        st.markdown(
            f"""
            <div class="card">
            <h2>{segment}</h2>
            <p>Predicted Cluster : {cluster}</p>
            </div>
            """,
            unsafe_allow_html=True
        )

import streamlit as st

st.title("🎉 Shopper Spectrum Working")
st.success("Streamlit Successfully Running")