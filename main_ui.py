import streamlit as st
import numpy as np
import pandas as pd
import time
import joblib
from sklearn.preprocessing import LabelEncoder


model_life = joblib.load("model/model_xgb.pkl")

# Initialize session state for count if it doesn't exist
if 'prediction_count' not in st.session_state:
    st.session_state.prediction_count = 0



# ────────────────────────────────────────────────
#   Page functions (each "page" is a function)
# ────────────────────────────────────────────────

def show_dashboard():
    st.title("🏠 Mark Exhaust System LTD Dashboard")
    st.markdown("Welcome to the **Exhaust System Life Predictor** dashboard")


    # Some quick stats / KPIs
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Predictions", st.session_state.prediction_count)
    col2.metric("Average Life", "2300 hours")
    col3.metric("Active Users", "8")


    st.markdown("---")
    st.caption("Last updated: " + time.strftime("%Y-%m-%d %H:%M IST"))


def show_predictions():
    left, right = st.columns([1, 4])
    left.image("data/Exhaust_System_Diagram.jpg", width=360, caption="Exhaust System Diagram")
    st.title("Mark Exhaust System Limited")
    st.header("Exhaust Life Predictor AI System")
    st.markdown("""
    This model estimates **Exhaust System** remaining useful life based on material, coating,  
    operating temperature, vibration level, and pressure.
    """)

    st.subheader("Predict Exhaust System Life in Hours")

    material_type = st.selectbox(label='Material_Type',
                                 options=['Steel_A', 'Steel_B', 'Alloy_X', 'Alloy_Y', 'Titanium_T1'])
    coating_type = st.selectbox(label='Coating_Type', options=['Ceramic', 'Anti_Corrosion', 'Heat_Shield'])
    temperature = st.number_input(
        "Temperature (°C)",
        min_value=400.0,
        max_value=1200.0,
        value=800.0,
        step=50.0,
        help="Operating temperature"
    )
    vibration = st.number_input(
        "Vibration (g RMS)",
        min_value=0.0,
        max_value=5.0,
        value=2.5,
        step=0.5,
        help="Vibration level"
    )
    pressure = st.number_input(
        "Pressure (bar)",
        min_value=1.0,
        max_value=20.0,
        value=10.0,
        step=1.0,
        help="Differential pressure"
    )

    le_material = LabelEncoder()
    le_coating = LabelEncoder()

    all_materials = ['Alloy_X', 'Steel_B', 'Alloy_Y', 'Steel_A', 'Titanium_T1']  # Your complete list
    le_material.fit(all_materials)
    material_type_encoded = le_material.transform([material_type])[0]

    all_coatings = ['Ceramic', 'Anti_Corrosion', 'Heat_Shield']  # Your complete list - added commas!
    le_coating.fit(all_coatings)
    coating_type_encoded = le_coating.transform([coating_type])[0]

    # st.write(Material_Type_encoded)
    # st.write(Coating_Type_encoded)

    #### Give features to model
    features = np.array([[material_type_encoded, coating_type_encoded, temperature, vibration, pressure]])
    count = 0
    if st.button("🔮 Predict Exhaust Life", type="primary"):
        st.session_state.prediction_count += 1
        try:
            hours = model_life.predict(features)[0]
            # Format result
            if hours < 0:
                st.error("⚠️ Negative life predicted — check input values or model")
            elif hours < 100:
                st.warning(f"⚠️ Very short predicted life: **{hours:.1f} hours**")
            else:
                st.success(f"**Estimated life: {hours:.1f} hours**")

        except Exception as e:
            st.error(f"Prediction failed: {str(e)}")
            st.info("Possible causes: wrong number of features, incompatible model, etc.")




def show_about():
    st.title("ℹ️ About")
    st.markdown("""
    ### Mark Exhaust System LTD 
    **Last update** : February 2026  
    **Developed by** : Jay Shekhavat (Delhi, India)

    This application predicts remaining useful life (RUL) of automotive exhaust components  
    based on material, coating, temperature, vibration, and pressure.

    ### Technologies
    - Streamlit (frontend & UI)
    - scikit-learn / XGBoost (model)
    - pandas, numpy, plotly
    """)

    st.markdown("---")

    st.subheader("Contact")
    st.write("Questions or suggestions? Reach out:")
    st.markdown("Mr. Jay Shekhavat **(AI Engineer)**")
    st.markdown("Mob No. : +91 8193049043")
    st.markdown("- Email: jayshekhavat25@gmail.com")
    st.markdown("- GitHub: https://github.com/JayShekhavat")
    st.markdown("- LinkedIn: https://www.linkedin.com/in/jay-shekhavat-datascientist/")

# ────────────────────────────────────────────────
#   Sidebar Navigation
# ────────────────────────────────────────────────

with st.sidebar:
    st.image("data/mesl_logo.jpg", width=160, caption="Mark Exhaust System LTD")
    st.title("Pages")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        options=["🏠 Dashboard", "📊 Predictions", "ℹ️ About"],
        index=0,
        label_visibility="collapsed"   # hides the "Navigation" label if you want cleaner look
    )

    st.markdown("---")
    st.caption("Delhi, India")

# ────────────────────────────────────────────────
#   Main area – render selected page
# ────────────────────────────────────────────────

# Simple router
if page == "🏠 Dashboard":
    show_dashboard()
elif page == "📊 Predictions":
    show_predictions()
elif page == "ℹ️ About":
    show_about()

# Optional: global footer
st.markdown("---")
st.caption("Mark Exhaust System Limited • Confidential • Internal Use")