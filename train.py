"""
train.py
--------
Trains the Random Forest car price prediction model and saves it
as car_price_model.pkl for use by app.py.

Dataset: Vehicle Dataset from CarDekho (Kaggle)
https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho

Run with:
    python train.py
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import pickle
import warnings
warnings.filterwarnings("ignore")


def download_dataset():
    """Downloads the CarDekho dataset from Kaggle if it isn't already present."""
    import opendatasets as od
    od.download("https://www.kaggle.com/datasets/nehalbirla/vehicle-dataset-from-cardekho")
    return pd.read_csv("vehicle-dataset-from-cardekho/car data.csv")


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Cleans and encodes the raw dataframe."""
    df = df.copy()

    # car age instead of raw year
    df["Car_Age"] = 2025 - df["Year"]

    # drop columns we don't need for the model
    df.drop(["Car_Name", "Year"], axis=1, inplace=True)

    # encode categorical columns
    df["Fuel_Type"] = df["Fuel_Type"].map({"Petrol": 0, "Diesel": 1, "CNG": 2})
    df["Seller_Type"] = df["Seller_Type"].map({"Dealer": 0, "Individual": 1})
    df["Transmission"] = df["Transmission"].map({"Manual": 0, "Automatic": 1})

    return df


def train_model():
    print("Loading dataset...")
    df = download_dataset()
    print("Shape:", df.shape)

    df = preprocess(df)

    X = df.drop("Selling_Price", axis=1)
    y = df["Selling_Price"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print("Training Random Forest Regressor...")
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = np.mean(np.abs(y_test - y_pred))

    print("=" * 40)
    print("   MODEL EVALUATION")
    print("=" * 40)
    print(f"  R2 Score : {r2:.4f}")
    print(f"  RMSE     : {rmse:.4f}")
    print(f"  MAE      : {mae:.4f}")
    print("=" * 40)

    feat_imp = pd.Series(model.feature_importances_, index=X.columns).sort_values(ascending=False)
    print("\nFeature importance:")
    print(feat_imp)

    with open("car_price_model.pkl", "wb") as f:
        pickle.dump(model, f)
    print("\nModel saved to car_price_model.pkl")


if __name__ == "__main__":
    train_model()
