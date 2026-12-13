# app.py - web interface for the demo
# Run:  streamlit run app.py

import streamlit as st
import pandas as pd
import joblib
from datetime import date
from tensorflow.keras.models import load_model
from helpers import festival_flag


# 1. LOAD THE SAVED MODELS AND DATA (cache = load only once, so the page stays fast)
@st.cache_resource
def load_everything():
    info = joblib.load("price_info.pkl")
    nn_model = load_model("price_nn.keras")
    history = pd.read_csv("data/clean_data.csv", parse_dates=["date"])
    return info, nn_model, history


info, nn_model, history = load_everything()

# 2. TITLE AND USER INPUTS
st.title("Kalimati Commodity Price Predictor")
st.write("Choose a commodity and a date to see the expected wholesale price (Rs per kg).")

commodity = st.selectbox("Commodity", info["commodities"])
chosen_date = st.date_input("Date", value=date(2021, 6, 15))

# 3. PREDICT WHEN THE BUTTON IS CLICKED
if st.button("Predict"):
    # make one row with the same columns that were used for training
    chosen_date = pd.Timestamp(chosen_date)
    row = pd.DataFrame([{
        "year": chosen_date.year,
        "month": chosen_date.month,
        "day_of_year": chosen_date.dayofyear,
        "weekday": chosen_date.weekday(),
        "festival_flag": festival_flag(chosen_date),
        "commodity": commodity,
    }])
    row = pd.get_dummies(row, columns=["commodity"], dtype=int)
    # reindex adds the missing commodity columns (as 0) and puts columns in the right order
    row = row.reindex(columns=info["feature_columns"], fill_value=0)

    forest_price = info["forest_model"].predict(row)[0]
    row_scaled = info["scaler"].transform(row)
    nn_price = nn_model.predict(row_scaled)[0][0]

    st.success("Random Forest: Rs " + str(round(forest_price)) + " per kg")
    st.success("Neural Network: Rs " + str(round(float(nn_price))) + " per kg")
    # st.caption("Typical error on test data: Random Forest about Rs " + str(round(info["forest_mae"]))
    #            + ", Neural Network about Rs " + str(round(info["nn_mae"])))

# 4. PRICE TREND (monthly average) OF THE CHOSEN COMMODITY
st.subheader("Price trend: " + commodity)
one_item = history[history["commodity"] == commodity]
monthly = one_item.set_index("date")["avg_price"].resample("MS").mean()
st.line_chart(monthly)
