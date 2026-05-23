"""
Extract, Transform, Load
Reads ai4i2020.csv, cleans it, engineers features, saves cleaned_data.csv

"""

import pandas as pd
import numpy as np
import os

# CONFIg
RAW_PATH     = "data/ai4i2020.csv"
OUTPUT_PATH  = "data/cleaned_data.csv"


# EXTRACT
def extract(path: str) -> pd.DataFrame:
    """Load raw CSV and do a basic audit."""
    print("\nExtracting raw data")
    df = pd.read_csv(path)
    print(f"  Shape        : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Columns      : {list(df.columns)}")
    print(f"  Missing vals : {df.isnull().sum().sum()}")
    return df



# TRANSFORM
def clean_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardise column names to snake_case."""
    df.columns = (
        df.columns
        .str.lower()
        .str.replace(r"[\[\]\(\)]", "", regex=True)
        .str.replace(" ", "_")
        .str.strip()
    )
    # Rename columns to short names
    rename_map = {
        "air_temperature_k"       : "air_temp_k",
        "process_temperature_k"   : "proc_temp_k",
        "rotational_speed_rpm"    : "rot_speed_rpm",
        "torque_nm"               : "torque_nm",
        "tool_wear_min"           : "tool_wear_min",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    return df


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Log and fill any missing values."""
    missing = df.isnull().sum()
    if missing.any():
        print(f"  Filling {missing.sum()} missing values with column medians")
        num_cols = df.select_dtypes(include=np.number).columns
        df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    else:
        print("  No missing values found")
    return df


def remove_outliers(df: pd.DataFrame, z_thresh: float = 4.0) -> pd.DataFrame:
    """
    Winsorise numeric sensor columns at ±z_thresh standard deviations.
    Uses a high threshold (4σ) to preserve real failure signals.
    """
    sensor_cols = ["air_temp_k", "proc_temp_k", "rot_speed_rpm", "torque_nm", "tool_wear_min"]
    sensor_cols = [c for c in sensor_cols if c in df.columns]

    capped = 0
    for col in sensor_cols:
        mean, std = df[col].mean(), df[col].std()
        lo, hi = mean - z_thresh * std, mean + z_thresh * std
        n = ((df[col] < lo) | (df[col] > hi)).sum()
        df[col] = df[col].clip(lo, hi)
        capped += n

    print(f"  Outlier capping (±{z_thresh}σ): {capped} values capped")
    return df


def encode_type(df: pd.DataFrame) -> pd.DataFrame:
    """Encode machine quality type: L=0, M=1, H=2."""
    if "type" in df.columns:
        mapping = {"L": 0, "M": 1, "H": 2}
        df["type_encoded"] = df["type"].map(mapping)
        print("  Encoded 'type': L→0, M→1, H→2")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-relevant features from raw sensor readings.

    logic

    temp_diff        : thermal stress = process temp − air temp
    power_estimate   : mechanical power proxy = speed × torque
    efficiency_ratio : how much speed you get per unit of torque
    wear_rate        : tool wear relative to torque load
    heat_dissipation : combined cooling gap × speed (failure indicator from paper)
    """
    df["temp_diff"]        = df["proc_temp_k"]  - df["air_temp_k"]
    df["power_estimate"]   = df["rot_speed_rpm"] * df["torque_nm"]
    df["efficiency_ratio"] = df["rot_speed_rpm"] / (df["torque_nm"] + 1e-6)
    df["wear_rate"]        = df["tool_wear_min"] / (df["torque_nm"] + 1e-6)
    df["heat_dissipation"] = (df["proc_temp_k"] - df["air_temp_k"]) * df["rot_speed_rpm"]

    # Cost proxy: energy cost + failure penalty
    df["cost_estimate"]    = (df["power_estimate"] * 0.001) + (df["machine_failure"] * 50)

    print("  [FEATURES] Engineered: temp_diff, power_estimate, efficiency_ratio,")
    print("             wear_rate, heat_dissipation, cost_estimate")
    return df


def drop_id_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Drop non-informative ID columns."""
    to_drop = [c for c in ["udi", "product_id"] if c in df.columns]
    if to_drop:
        df = df.drop(columns=to_drop)
        print(f"  Dropped ID columns: {to_drop}")
    return df


def transform(df: pd.DataFrame) -> pd.DataFrame:
    print("\n Cleaning and feature engineering...")
    df = clean_columns(df)
    df = handle_missing(df)
    df = remove_outliers(df)
    df = encode_type(df)
    df = engineer_features(df)
    df = drop_id_columns(df)

    failure_rate = df["machine_failure"].mean()
    print(f"\n  Final shape   : {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  Failure rate  : {failure_rate:.2%}  ({df['machine_failure'].sum()} failures)")
    return df


# LOAD
def load(df: pd.DataFrame, path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"\n Cleaned data saved to {path}")


# MAIN
if __name__ == "__main__":
    df = extract(RAW_PATH)
    df = transform(df)
    load(df, OUTPUT_PATH)
    print("\n ETL complete.")
