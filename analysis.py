
#Exploratory Data Analysis


import pandas as pd
import numpy as np

DATA_PATH = "data/cleaned_data.csv"


def section(title: str):
    #print(f"\n{'='*55}")
    print(f" \n {title}")
    #print(f"{'='*55}")


def load():
    df = pd.read_csv(DATA_PATH)
    print(f"Loaded {len(df):,} rows × {df.shape[1]} columns")
    return df


def overview(df):
    section("DATASET OVERVIEW")
    print(df.describe().round(2).to_string())


def failure_rate(df):
    section("FAILURE RATE")
    counts = df["machine_failure"].value_counts()
    rate   = df["machine_failure"].mean()
    print(f"  No failure : {counts.get(0, 0):,}  ({1 - rate:.1%})")
    print(f"  Failure    : {counts.get(1, 0):,}  ({rate:.1%})")
    print(f"\n Class imbalance ratio: {counts.get(0,0) / counts.get(1,1):.1f}:1")


def failure_by_type(df):
    section("FAILURE RATE BY MACHINE TYPE  (L=Low, M=Medium, H=High quality)")
    if "type" not in df.columns:
        print("  'type' column not found")
        return
    summary = df.groupby("type").agg(
        total        = ("machine_failure", "count"),
        failures     = ("machine_failure", "sum"),
        failure_rate = ("machine_failure", "mean"),
    )
    summary["failure_rate"] = summary["failure_rate"].map("{:.2%}".format)
    print(summary.to_string())


def sensor_stats_by_failure(df):
    section("MEAN SENSOR VALUES: FAILURE vs NO-FAILURE")
    sensor_cols = [
        "air_temp_k", "proc_temp_k", "rot_speed_rpm",
        "torque_nm", "tool_wear_min", "temp_diff",
        "power_estimate", "wear_rate",
    ]
    cols = [c for c in sensor_cols if c in df.columns]
    comparison = df.groupby("machine_failure")[cols].mean().round(2)
    comparison.index = ["No Failure", "Failure"]
    print(comparison.T.to_string())


def top_failure_conditions(df):
    section("TOP 10 HIGHEST RISK OBSERVATIONS")
    cols = ["type", "rot_speed_rpm", "torque_nm", "tool_wear_min",
            "temp_diff", "wear_rate", "machine_failure"]
    cols = [c for c in cols if c in df.columns]
    top = df[df["machine_failure"] == 1][cols].head(10)
    print(top.to_string(index=False))


def failure_mode_breakdown(df):
    section("FAILURE MODE BREAKDOWN  (TWF/HDF/PWF/OSF/RNF)")
    modes = ["twf", "hdf", "pwf", "osf", "rnf"]
    modes = [m for m in modes if m in df.columns]
    if not modes:
        print("  Failure mode columns not found in cleaned data")
        return
    for mode in modes:
        count = df[mode].sum()
        pct   = df[mode].mean()
        label = {
            "twf": "Tool Wear Failure",
            "hdf": "Heat Dissipation Failure",
            "pwf": "Power Failure",
            "osf": "Overstrain Failure",
            "rnf": "Random Failure",
        }.get(mode, mode.upper())
        print(f"  {label:<28}: {count:>4} cases  ({pct:.2%})")


def correlation_with_failure(df):
    section("FEATURE CORRELATION WITH MACHINE FAILURE")
    num_cols = df.select_dtypes(include=np.number).columns.tolist()
    if "machine_failure" not in num_cols:
        return
    corr = df[num_cols].corr()["machine_failure"].drop("machine_failure")
    corr = corr.abs().sort_values(ascending=False).head(10)
    print("  Top 10 features by absolute correlation:")
    for feat, val in corr.items():
        bar = "█" * int(val * 30)
        print(f"    {feat:<25} {val:.4f}  {bar}")


if __name__ == "__main__":
    df = load()
    overview(df)
    failure_rate(df)
    failure_by_type(df)
    sensor_stats_by_failure(df)
    failure_mode_breakdown(df)
    correlation_with_failure(df)
    top_failure_conditions(df)
    print("\n Complete")
