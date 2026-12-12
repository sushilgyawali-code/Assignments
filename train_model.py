# step2_train_model.py
# Goal: train a Random Forest and a Neural Network, then compare them
# Run:  python step2_train_model.py

import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("data/clean_data.csv", parse_dates=["date"])

# 1. PREPARE X (inputs) AND Y (what we predict)
# commodity is text, so we change it into 0/1 columns (one column per commodity)
df_model = pd.get_dummies(df, columns=["commodity"], dtype=int)

feature_columns = ["year", "month", "day_of_year", "weekday", "festival_flag"]
for column in df_model.columns:
    if column.startswith("commodity_"):
        feature_columns.append(column)

X = df_model[feature_columns]
Y = df_model["avg_price"]

# 2. SPLIT INTO TRAINING AND TESTING DATA
# The data is sorted by date. shuffle=False means NO random mixing:
# the older 80% is used for training and the newest 20% is used for testing.
x_train, x_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, shuffle=False)
print("Training rows:", len(x_train))
print("Testing rows:", len(x_test))

# 3. SCALE THE INPUTS (needed for the neural network)
# fit on training data only, then use the same scaler for the test data
scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

# 4. TRAIN MODEL 1: RANDOM FOREST
forest_model = RandomForestRegressor(n_estimators=100, min_samples_leaf=5, random_state=42)
forest_model.fit(x_train, y_train)
forest_pred = forest_model.predict(x_test)

# 5. TRAIN MODEL 2: NEURAL NETWORK
nn_model = Sequential([
    Dense(32, activation="relu", input_shape=(x_train_scaled.shape[1],)),  # Input layer
    Dense(16, activation="relu"),                                           # Hidden layer
    Dense(1)                                                                # Output layer (one price)
])

nn_model.compile(
    optimizer="adam",
    loss="mean_squared_error"
)

history = nn_model.fit(
    x_train_scaled,
    y_train,
    epochs=30,
    batch_size=32,
    validation_data=(x_test_scaled, y_test)
)
nn_pred = nn_model.predict(x_test_scaled).flatten()

# 6. COMPARE THE TWO MODELS ON THE TEST DATA
forest_mae = mean_absolute_error(y_test, forest_pred)
forest_r2 = r2_score(y_test, forest_pred)
nn_mae = mean_absolute_error(y_test, nn_pred)
nn_r2 = r2_score(y_test, nn_pred)

print("Random Forest  -> average error: Rs", round(forest_mae, 1), "| R2:", round(forest_r2, 3))
print("Neural Network -> average error: Rs", round(nn_mae, 1), "| R2:", round(nn_r2, 3))

# 7. LOSS GRAPH OF THE NEURAL NETWORK (for the slides)
plt.figure(figsize=(8, 4))
plt.plot(history.history["loss"], label="Training Loss")
plt.plot(history.history["val_loss"], label="Validation Loss")
plt.title("Neural Network Loss Graph")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.savefig("loss_graph.png", dpi=150)

# 8. ACTUAL vs PREDICTED PRICE GRAPH FOR ONE COMMODITY (for the slides)
test_df = df.loc[x_test.index].copy()
test_df["forest_pred"] = forest_pred
test_df["nn_pred"] = nn_pred
example_item = test_df["commodity"].value_counts().index[0]
one_item = test_df[test_df["commodity"] == example_item]

plt.figure(figsize=(10, 4))
plt.plot(one_item["date"], one_item["avg_price"], label="Actual", color="blue")
plt.plot(one_item["date"], one_item["forest_pred"], label="Random Forest", color="red")
plt.plot(one_item["date"], one_item["nn_pred"], label="Neural Network", color="green")
plt.title(example_item + ": actual vs predicted price")
plt.xlabel("Date")
plt.ylabel("Price (Rs per kg)")
plt.grid(True)
plt.legend()
plt.savefig("actual_vs_predicted.png", dpi=150)

# 9. SAVE EVERYTHING THE WEB APP NEEDS
joblib.dump({
    "forest_model": forest_model,
    "scaler": scaler,
    "feature_columns": feature_columns,
    "commodities": sorted(df["commodity"].unique().tolist()),
    "forest_mae": forest_mae,
    "nn_mae": nn_mae,
}, "price_info.pkl", compress=3)
nn_model.save("price_nn.keras")
print("Saved: price_info.pkl and price_nn.keras")
