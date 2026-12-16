
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="House Price Prediction",
    page_icon="🏠",
    layout="wide"
)

# Load trained model
MODEL_PATH = Path(__file__).parent / "models" / "house_price_pipeline (5).pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

st.title("🏠 House Price Prediction")
st.markdown("### Predict house prices using Machine Learning")
st.write("Enter the property details below to estimate its sale price.")

if not MODEL_PATH.exists():
    st.error("Trained model not found. Please add the model file to the models folder.")
    st.stop()

model = load_model()

st.divider()

with st.form("house_prediction_form"):

    st.subheader("🏡 Property Details")

    col1, col2 = st.columns(2)

    with col1:
        area_sqft = st.number_input("Area (sq ft)", 400, 20000, 1800)
        bedrooms = st.number_input("Bedrooms", 1, 6, 3)
        bathrooms = st.selectbox(
            "Bathrooms", [1, 1.5, 2, 2.5, 3, 3.5, 4], index=2
        )
        year_built = st.number_input("Year Built", 1950, 2024, 2010)
        garage_spaces = st.selectbox("Garage Spaces", [0, 1, 2, 3], index=2)
        lot_size = st.number_input("Lot Size (sq ft)", 1000, 25000, 7000)
        overall_qual = st.slider("Overall Quality", 1, 10, 7)

    with col2:
        distance_to_city_km = st.number_input(
            "Distance to City (km)", 0.5, 60.0, 8.0
        )

        neighborhood = st.selectbox(
            "Neighborhood",
            [
                "Downtown",
                "Suburb_North",
                "Suburb_South",
                "Suburb_East",
                "Suburb_West",
                "Rural",
                "Lakeside",
                "Hillside"
            ]
        )

        house_style = st.selectbox(
            "House Style",
            ["Single_Family", "Townhouse", "Condo", "Duplex"]
        )

        heating_type = st.selectbox(
            "Heating Type",
            ["Gas", "Electric", "Oil", "Solar"]
        )

        has_pool = st.selectbox("Swimming Pool", ["No", "Yes"])
        has_basement = st.selectbox("Basement", ["No", "Yes"])
        central_air = st.selectbox("Central Air", ["No", "Yes"])

    submitted = st.form_submit_button(
        "🔮 Predict House Price",
        use_container_width=True
    )

if submitted:

    house_data = pd.DataFrame([{
        "area_sqft": area_sqft,
        "bedrooms": bedrooms,
        "bathrooms": bathrooms,
        "year_built": year_built,
        "garage_spaces": garage_spaces,
        "lot_size": lot_size,
        "overall_qual": overall_qual,
        "distance_to_city_km": distance_to_city_km,
        "neighborhood": neighborhood,
        "house_style": house_style,
        "heating_type": heating_type,
        "has_pool": 1 if has_pool == "Yes" else 0,
        "has_basement": 1 if has_basement == "Yes" else 0,
        "central_air": 1 if central_air == "Yes" else 0
    }])

    try:
        prediction = model.predict(house_data)[0]

        st.divider()
        st.success("Prediction generated successfully!")

        st.subheader("Estimated House Price")

        st.metric(
            label="Predicted Sale Price",
            value=f"${prediction:,.2f}"
        )

        st.caption(
            "This is an estimate from a machine learning model "
            "trained on synthetic housing data, not a real property valuation."
        )

    except Exception as e:
        st.error(f"Prediction error: {e}")

st.divider()
st.caption("House Price Prediction | Machine Learning Project | Developed by Debaraj Patra")
