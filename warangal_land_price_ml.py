import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# ---------------------------------
# 1. Create outputs folder
# ---------------------------------
os.makedirs("outputs", exist_ok=True)

# ---------------------------------
# 2. Load dataset
# ---------------------------------
df = pd.read_csv("data/warangal_land_data.csv")

print("Dataset Loaded")
print(df.head())

# ---------------------------------
# 3. Feature selection
# ---------------------------------
features = [
    "plot_size_sqy",
    "distance_to_airport_km",
    "distance_to_city_center_km",
    "distance_to_highway_km",
    "distance_to_railway_station_km",
    "distance_to_hospital_km",
    "distance_to_school_km",
    "road_width_ft",
    "corner_plot",
    "months_since_airport_announcement",
    "kuda_approved",
    "emi_available",
    "post_announcement",
    "near_airport"
]

target = "price_per_sqy"

X = df[features]
y = df[target]

# ---------------------------------
# 4. Train-Test split
# ---------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------
# 5. Train model
# ---------------------------------
model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)


model.fit(X_train, y_train)

# ---------------------------------
# 6. Predictions
# ---------------------------------
y_pred = model.predict(X_test)

# ---------------------------------
# 7. Evaluation
# ---------------------------------
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"MAE: ₹{mae:.2f}")
print(f"R2 Score: {r2:.2f}")

# ---------------------------------
# 8. Plot: Price vs Distance to Airport
# ---------------------------------
plt.figure()
plt.scatter(
    df["distance_to_airport_km"],
    df["price_per_sqy"],
    alpha=0.6
)
plt.xlabel("Distance to Airport (km)")
plt.ylabel("Price per Sq Yard")
plt.title("Land Price vs Distance to Airport")

plt.savefig("outputs/price_vs_distance_airport.png")
plt.close()

# ---------------------------------
# 9. Plot: Feature Importance
# ---------------------------------
importances = model.feature_importances_

plt.figure(figsize=(8, 6))
plt.barh(features, importances)
plt.xlabel("Importance")
plt.title("Feature Importance - Land Price Prediction")

plt.savefig("outputs/feature_importance.png")
plt.close()

# ---------------------------------
# 10. Plot: Actual vs Predicted
# ---------------------------------
plt.figure()
plt.scatter(y_test, y_pred, alpha=0.6)
plt.xlabel("Actual Price per Sq Yard")
plt.ylabel("Predicted Price per Sq Yard")
plt.title("Actual vs Predicted Prices")

plt.savefig("outputs/actual_vs_predicted.png")
plt.close()

# ---------------------------------
# 11. Airport Price Premium Analysis
# ---------------------------------
near_airport = X_test.copy()
near_airport["distance_to_airport_km"] = 5
near_airport["near_airport"] = 1

far_airport = X_test.copy()
far_airport["distance_to_airport_km"] = 30
far_airport["near_airport"] = 0

price_near = model.predict(near_airport).mean()
price_far = model.predict(far_airport).mean()

premium = price_near - price_far

print("\n--- Airport Impact ---")
print(f"Avg price near airport: ₹{price_near:.2f}")
print(f"Avg price far from airport: ₹{price_far:.2f}")
print(f"Airport price premium: ₹{premium:.2f} per sq yard")

# ---------------------------------
# 12. Save summary
# ---------------------------------
summary_df = pd.DataFrame([{
    "MAE": mae,
    "R2_Score": r2,
    "Near_Airport_Price": price_near,
    "Far_Airport_Price": price_far,
    "Airport_Premium": premium
}])

summary_df.to_csv("outputs/model_summary.csv", index=False)

print("\nAll outputs saved inside outputs/ folder")
