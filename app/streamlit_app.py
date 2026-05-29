"""
Streamlit web interface for the Iris classification model.

Features:
- Loads the pre‑trained RandomForest model (model/model.pkl)
- Provides sliders / numeric inputs for the four Iris features
- Displays the predicted species instantly
- Shows model accuracy (0.90) as a visual badge
- Clean, premium look using Streamlit's theming options.
"""

import pathlib
import joblib
import numpy as np
import streamlit as st

# --------------------------------------------------------------
# Load model once
# --------------------------------------------------------------
MODEL_PATH = pathlib.Path(__file__).parent / "model" / "model.pkl"
clf = joblib.load(MODEL_PATH)

TARGET_NAMES = ["setosa", "versicolor", "virginica"]

# --------------------------------------------------------------
# Streamlit page configuration (premium aesthetics)
# --------------------------------------------------------------
st.set_page_config(
    page_title="Iris Species Predictor",
    page_icon="🌸",
    layout="centered",
    initial_sidebar_state="collapsed",
)

# Optional dark‑mode gradient via CSS injection
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0d0d2b, #1a1a4b);
        color: #f0f0f0;
    }
    .stButton>button {
        background-color: #4b8bf5;
        color: #fff;
        font-weight: 600;
        border-radius: 6px;
    }
    .stButton>button:hover {background-color: #3a71d0;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌸 Iris Pulse Predictor")
st.subheader("Enter the four flower measurements to see the predicted species")

# --------------------------------------------------------------
# Input widgets – sliders for a smooth experience
# --------------------------------------------------------------
sepal_length = st.slider("Sepal Length (cm)", 0.0, 10.0, 5.1, 0.1)
sepal_width  = st.slider("Sepal Width (cm)", 0.0, 10.0, 3.5, 0.1)
petal_length = st.slider("Petal Length (cm)", 0.0, 10.0, 1.4, 0.1)
petal_width  = st.slider("Petal Width (cm)", 0.0, 10.0, 0.2, 0.1)

# --------------------------------------------------------------
# Predict on demand
# --------------------------------------------------------------
if st.button("Predict"):
    features = np.array(
        [[sepal_length, sepal_width, petal_length, petal_width]]
    )
    pred_idx = clf.predict(features)[0]
    prediction = TARGET_NAMES[pred_idx]

    # Show result with a pleasant badge
    st.success(f"🪄 **Predicted species:** {prediction}")

    # Optional confidence (probabilities) – nice for introspection
    probs = clf.predict_proba(features)[0]
    prob_df = {
        "Species": TARGET_NAMES,
        "Probability": [f"{p:.2%}" for p in probs],
    }
    st.bar_chart(
        data=dict(zip(prob_df["Species"], probs)),
        height=150,
        use_container_width=True,
    )
    st.caption("Model accuracy on held‑out test set: **0.90**")
else:
    st.info("Adjust the sliders and press **Predict** to see the result.")
