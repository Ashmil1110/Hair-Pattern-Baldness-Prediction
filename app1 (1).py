import joblib
import streamlit as st
import numpy as np


model = joblib.load(" Randomforest_model.pkl")

st.set_page_config(page_title="Baldness Prediction App", layout = "centered")
st.title("Male Pattern Baldness Prediction")

age = st.number_input("Age", min_value=15,max_value=60,value=30)
genetics_score = st.number_input("Genetics Score (0-1)", max_value=1.0,value=0.5)
stress_level = st.number_input("Stress Level (0-10)", 0, 10, 5)

smoking_input = st.selectbox("Smoking Habit", ["No","Yes"])
smoking = 1 if smoking_input == "Yes" else 0

testosterone = st.number_input("Testosterone level", value = 500.0)
humidity = st.number_input("Humidity", value=50.0)


stress_category = 1
diet_quality = 6
scalp_health = 6
work_hours = 8
exercise_freq = 3
hair_products = 2
sleep_quality = 6
pollution_exposure = 5

hair_type_straight = 1
hair_type_wavy = 0


diet_type_nonveg = 0
diet_type_unknown = 0
diet_type_veg = 1


if st.button("🔍 Predict"):
    input_data = np.array([[age,genetics_score,stress_level,stress_category,
                            testosterone,diet_quality,smoking,scalp_health,
                            work_hours,exercise_freq,exercise_freq,hair_products,
                            sleep_quality,pollution_exposure,humidity,hair_type_straight,
                            hair_type_wavy,diet_type_nonveg,diet_type_unknown,diet_type_veg]])
    
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]
    
    if prediction == 1:
        st.error(f"⚠️ High risk of male pattern baldness\n\nProbability: {probability:.2f}")
    else:
        st.success(f"✅ Low risk of male pattern baldness\n\nProbability: {probability:.2f}")
    
st.markdown("---")
    
    
    
    