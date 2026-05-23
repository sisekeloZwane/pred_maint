"""
visuals.py — Generate and Save All Charts
==========================================
Saves PNG charts to outputs/. Uses matplotlib only — no seaborn needed.
Lightweight enough for 4GB RAM.

Run:  python visuals.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

DATA_PATH  = "data/cleaned_data.csv"
OUTPUT_DIR = "outputs"

# Clean, minimal style
plt.rcParams.update({
    "figure.figsize"  : (7, 4),
    "axes.spines.top" : False,
    "axes.spines.right": False,
    "axes.grid"       : True,
    "grid.alpha"      : 0.3,
    "font.size"       : 10,
})

COLORS = {"ok": "#2196F3", "fail": "#F44336", "neutral": "#607D8B"}


def save(filename: str):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.clf()
    print(f"  Saved → {path}")


# ─────────────────────────────────────────
# 1. Failure distribution (bar, not pie)
# ─────────────────────────────────────────
def plot_failure_distribution(df):
    counts = df["machine_failure"].value_counts().sort_index()
    labels = ["No Failure", "Failure"]
    colors = [COLORS["ok"], COLORS["fail"]]

    plt.bar(labels, counts.values, color=colors, width=0.4, edgecolor="white")
    for i, v in enumerate(counts.values):
        plt.text(i, v + 30, f"{v:,}\n({v/len(df):.1%})", ha="center", fontsize=9)

    plt.title("Failure Distribution")
    plt.ylabel("Count")
    plt.ylim(0, counts.max() * 1.15)
    save("1_failure_distribution.png")


# ─────────────────────────────────────────
# 2. Failure rate by machine type
# ─────────────────────────────────────────
def plot_failure_by_type(df):
    if "type" not in df.columns:
        return
    rates = df.groupby("type")["machine_failure"].mean().reindex(["L", "M", "H"])

    bars = plt.bar(
        ["Low (L)", "Medium (M)", "High (H)"],
        rates.values * 100,
        color=[COLORS["fail"], COLORS["neutral"], COLORS["ok"]],
        width=0.4, edgecolor="white"
    )
    for bar, val in zip(bars, rates.values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f"{val:.1%}", ha="center", fontsize=9)

    plt.title("Failure Rate by Machine Quality Type")
    plt.ylabel("Failure Rate (%)")
    plt.xlabel("Machine Type")
    save("2_failure_by_type.png")


# ─────────────────────────────────────────
# 3. Sensor distributions: failure vs ok
# ─────────────────────────────────────────
def plot_sensor_distributions(df):
    sensors = [
        ("torque_nm",      "Torque (Nm)"),
        ("tool_wear_min",  "Tool Wear (min)"),
        ("rot_speed_rpm",  "Rotational Speed (rpm)"),
        ("temp_diff",      "Temp Difference (K)"),
    ]
    sensors = [(col, lbl) for col, lbl in sensors if col in df.columns]

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    axes = axes.flatten()

    for ax, (col, label) in zip(axes, sensors):
        ok   = df[df["machine_failure"] == 0][col]
        fail = df[df["machine_failure"] == 1][col]

        ax.hist(ok,   bins=40, alpha=0.6, color=COLORS["ok"],   label="No Failure", density=True)
        ax.hist(fail, bins=40, alpha=0.7, color=COLORS["fail"],  label="Failure",    density=True)
        ax.set_title(label)
        ax.set_ylabel("Density")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    plt.suptitle("Sensor Value Distributions: Failure vs No Failure", fontsize=12, y=1.01)
    plt.tight_layout()
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    plt.savefig(os.path.join(OUTPUT_DIR, "3_sensor_distributions.png"), dpi=120, bbox_inches="tight")
    plt.clf()
    print(f"  Saved → outputs/3_sensor_distributions.png")


# ─────────────────────────────────────────
# 4. Tool wear vs torque — coloured by failure
# ─────────────────────────────────────────
def plot_wear_vs_torque(df):
    ok   = df[df["machine_failure"] == 0]
    fail = df[df["machine_failure"] == 1]

    plt.scatter(ok["tool_wear_min"],   ok["torque_nm"],
                s=4, alpha=0.3, color=COLORS["ok"],   label="No Failure")
    plt.scatter(fail["tool_wear_min"], fail["torque_nm"],
                s=12, alpha=0.7, color=COLORS["fail"], label="Failure", zorder=3)

    plt.title("Tool Wear vs Torque  (coloured by failure)")
    plt.xlabel("Tool Wear (min)")
    plt.ylabel("Torque (Nm)")
    plt.legend()
    save("4_wear_vs_torque.png")


# ─────────────────────────────────────────
# 5. Feature importance (from saved metrics)
# ─────────────────────────────────────────
def plot_feature_importance():
    import json
    metrics_path = os.path.join(OUTPUT_DIR, "metrics.json")
    if not os.path.exists(metrics_path):
        print("  ⚠ metrics.json not found — run model.py first")
        return

    with open(metrics_path) as f:
        metrics = json.load(f)

    importances = metrics.get("feature_importances", {})
    if not importances:
        return

    series = pd.Series(importances).nlargest(10).sort_values()
    colors_list = [COLORS["fail"] if v == series.max() else COLORS["neutral"] for v in series]

    series.plot(kind="barh", color=colors_list, edgecolor="white")
    plt.title("Top 10 Feature Importances")
    plt.xlabel("Importance Score")
    plt.ylabel("")
    save("5_feature_importance.png")


# ─────────────────────────────────────────
# 6. Failure mode breakdown
# ─────────────────────────────────────────
def plot_failure_modes(df):
    modes = {
        "twf": "Tool Wear",
        "hdf": "Heat Dissipation",
        "pwf": "Power",
        "osf": "Overstrain",
        "rnf": "Random",
    }
    present = {k: v for k, v in modes.items() if k in df.columns}
    if not present:
        print("  ⚠ Failure mode columns not in cleaned data (ETL may have dropped them)")
        return

    counts = {label: df[col].sum() for col, label in present.items()}
    series = pd.Series(counts).sort_values(ascending=True)

    series.plot(kind="barh", color=COLORS["fail"], alpha=0.8, edgecolor="white")
    plt.title("Failure Cases by Failure Mode")
    plt.xlabel("Number of Failures")
    for i, val in enumerate(series.values):
        plt.text(val + 0.5, i, str(val), va="center", fontsize=9)

    save("6_failure_modes.png")


# ─────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("\n[VISUALS] Generating charts...")
    df = pd.read_csv(DATA_PATH)

    plot_failure_distribution(df)
    plot_failure_by_type(df)
    plot_sensor_distributions(df)
    plot_wear_vs_torque(df)
    plot_feature_importance()
    plot_failure_modes(df)

    print("\n✅ All charts saved to outputs/")
