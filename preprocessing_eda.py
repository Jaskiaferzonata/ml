import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

def load_and_prepare_data(csv_path="data.csv"):
    df = pd.read_csv(csv_path)
    # 1. Pembersihan anomali price == 0 (Pertemuan 3)
    df_clean = df[df["price"] > 0].copy()

    # 2. Pembentukan target klasifikasi biner berdasarkan median harga ($465.000)
    # 0 = Segmen Standar (<= $465.000), 1 = Segmen Premium (> $465.000)
    threshold_price = df_clean["price"].median()
    df_clean["segmen_harga"] = (df_clean["price"] > threshold_price).astype(int)

    # 3. Feature Engineering (Pertemuan 4)
    df_clean["date"] = pd.to_datetime(df_clean["date"])
    df_clean["sale_month"] = df_clean["date"].dt.month
    df_clean["sale_dayofweek"] = df_clean["date"].dt.dayofweek
    df_clean["house_age"] = 2014 - df_clean["yr_built"]
    df_clean["is_renovated"] = (df_clean["yr_renovated"] > 0).astype(int)
    df_clean["basement_ratio"] = df_clean["sqft_basement"] / df_clean["sqft_living"]

    drop_cols = ["price", "segmen_harga", "date", "street", "country", "yr_built", "yr_renovated"]
    X = df_clean.drop(columns=drop_cols)
    y = df_clean["segmen_harga"]
    return df, df_clean, X, y, threshold_price

def build_preprocessor():
    num_cols = [
        "bedrooms", "bathrooms", "sqft_living", "sqft_lot", "floors",
        "waterfront", "view", "condition", "sqft_above", "sqft_basement",
        "sale_month", "sale_dayofweek", "house_age", "is_renovated", "basement_ratio"
    ]
    cat_cols = ["city", "statezip"]

    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    df, df_clean, X, y, thresh = load_and_prepare_data(os.path.join(base_dir, "data.csv"))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    prep = build_preprocessor()
    X_train_p = prep.fit_transform(X_train)
    X_test_p = prep.transform(X_test)
    print(f"Threshold Median Harga : ${thresh:,.2f}")
    print(f"Data Bersih            : {df_clean.shape[0]} baris")
    print(f"X_train tertransformasi: {X_train_p.shape}")
    print(f"X_test tertransformasi : {X_test_p.shape}")
