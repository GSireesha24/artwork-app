import streamlit as st
import pandas as pd
from model import load_data, train_model

st.set_page_config(layout="wide")

df, le_style, le_medium = load_data()
model, features, acc = train_model(df)

st.title("🛒 Predict Artwork Sale")

# INPUT
col1, col2 = st.columns(2)

input_data = {}

with col1:
    input_data["views"] = st.number_input("Views", 0)
    input_data["likes"] = st.number_input("Likes", 0)
    input_data["comments"] = st.number_input("Comments", 0)
    input_data["shares"] = st.number_input("Shares", 0)

with col2:
    input_data["artist_experience_years"] = st.number_input("Artist Experience", 0)

    art_style = st.selectbox("Art Style", list(le_style.classes_))
    medium = st.selectbox("Medium", list(le_medium.classes_))

# Encode
input_data["art_style"] = le_style.transform([art_style])[0]
input_data["medium"] = le_medium.transform([medium])[0]

# Create DataFrame
input_df = pd.DataFrame([input_data])
input_df = input_df.reindex(columns=features, fill_value=0)

st.markdown("---")

# Prediction
if st.button("🚀 Predict Sale"):
    prediction = model.predict(input_df)[0]
    prob = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.success(f"🎉 Likely to SELL (Probability: {round(prob*100,1)}%)")
    else:
        st.warning(f"⚠️ Not likely to sell (Probability: {round(prob*100,1)}%)")

st.metric("📊 Model Accuracy", round(acc, 3))