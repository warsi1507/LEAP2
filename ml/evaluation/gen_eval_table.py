#!/usr/bin/env python3
"""
Generate evaluation tables from mapping CSV results.

Input:  results_no_ml.csv  (ABC Original)
        results_ml.csv     (LEAP)
Output: two formatted tables printed to stdout (or copy‑paste into Overleaf/Excel)
"""

import pandas as pd
import numpy as np
from io import StringIO

# ---------- Configuration ----------
# Adjust these paths to your actual CSV locations
NO_ML_CSV  = "ml/evaluation/data/results_no_ml.csv"
ML_CSV     = "ml/evaluation/data/results_ml.csv"

# ---------- Helper functions ----------
def geometric_mean(series):
    """Return geometric mean of a pandas Series (ignoring non‑positive values)."""
    vals = series.dropna().values
    vals = vals[vals > 0]
    if len(vals) == 0:
        return np.nan
    return np.exp(np.mean(np.log(vals)))

# ---------- Load data ----------
df_orig = pd.read_csv(NO_ML_CSV)          # ABC Original (no ML)
df_ml   = pd.read_csv(ML_CSV)             # LEAP (with ML)

# Ensure both dataframes are aligned by design name
df_orig.set_index("design", inplace=True)
df_ml.set_index("design", inplace=True)

# ---- Table 1: Ratios (LEAP / ABC Original) ----
ratio_df = pd.DataFrame(index=df_orig.index)

# Compute ratios; if a design is missing in one set, ratio will be NaN
ratio_df["Area"]   = df_ml["area"]   / df_orig["area"]
ratio_df["Delay"]  = df_ml["delay"]  / df_orig["delay"]
ratio_df["Cuts"]   = df_ml["cuts"]   / df_orig["cuts"]

# Ensure the order of designs matches the original paper (image-2)
desired_order = [
    "adder", "bar", "max", "sin", "square", "multiplier", "div",
    "rc64b", "rc256b", "c3540", "c6288", "c7552", "arbiter",
    "cavlc", "ctrl", "i2c", "int2float", "memctrl", "priority",
    "router", "voter"
]
# Keep only designs that exist in the data
designs = [d for d in desired_order if d in ratio_df.index]
ratio_df = ratio_df.loc[designs]

# Compute overall geometric mean
geomean = ratio_df.apply(geometric_mean)

# Print Table 1 (like image-2)
print("=" * 60)
print("Table 1: LEAP / ABC Original Ratios")
print("-" * 60)
print(f"{'Circuit':<15} {'Area':>8} {'Delay':>8} {'Cuts':>10}")
print("-" * 60)

for design in designs:
    row = ratio_df.loc[design]
    # Format with 2 decimals
    area_str  = f"{row['Area']:.2f}"  if not pd.isna(row['Area'])  else "N/A"
    delay_str = f"{row['Delay']:.2f}" if not pd.isna(row['Delay'])  else "N/A"
    cuts_str  = f"{row['Cuts']:.2f}"  if not pd.isna(row['Cuts'])  else "N/A"
    print(f"{design:<15} {area_str:>8} {delay_str:>8} {cuts_str:>10}")

print("-" * 60)
print(f"{'Geomean (overall)':<15} {geomean['Area']:.2f} {geomean['Delay']:.2f} {geomean['Cuts']:.2f}")
print("=" * 60)

# ---- Table 2: Full comparison (like image-3) ----
# Prepare dataframes with only the designs we have
df_orig_sel = df_orig.loc[designs].copy()
df_ml_sel   = df_ml.loc[designs].copy()

# Combine into one table
full_table = pd.DataFrame(index=designs)
# ABC Original columns
full_table["Area_orig"]   = df_orig_sel["area"]
full_table["Delay_orig"]  = df_orig_sel["delay"]
full_table["Cuts_orig"]   = df_orig_sel["cuts"]
# LEAP columns
full_table["Area_ml"]     = df_ml_sel["area"]
full_table["Delay_ml"]    = df_ml_sel["delay"]
full_table["Cuts_ml"]     = df_ml_sel["cuts"]

# Print Table 2
print("\n" + "=" * 70)
print("Table 2: Full Comparison (ABC Original vs. LEAP)")
print("-" * 70)
header = f"{'Circuit':<15} {'Area Orig':>10} {'Delay Orig':>10} {'Cuts Orig':>10} {'Area LEAP':>10} {'Delay LEAP':>10} {'Cuts LEAP':>10}"
print(header)
print("-" * 70)

for design in designs:
    row = full_table.loc[design]
    # Format numbers: area and delay with 2 decimals, cuts as integer or float
    a_orig = f"{row['Area_orig']:.2f}"  if not pd.isna(row['Area_orig']) else "N/A"
    d_orig = f"{row['Delay_orig']:.2f}" if not pd.isna(row['Delay_orig']) else "N/A"
    c_orig = f"{int(row['Cuts_orig'])}"   if not pd.isna(row['Cuts_orig']) else "N/A"
    a_ml   = f"{row['Area_ml']:.2f}"    if not pd.isna(row['Area_ml']) else "N/A"
    d_ml   = f"{row['Delay_ml']:.2f}"   if not pd.isna(row['Delay_ml']) else "N/A"
    c_ml   = f"{int(row['Cuts_ml'])}"   if not pd.isna(row['Cuts_ml']) else "N/A"

    print(f"{design:<15} {a_orig:>10} {d_orig:>10} {c_orig:>10} {a_ml:>10} {d_ml:>10} {c_ml:>10}")

# Overall geometric means
orig_geomean = df_orig_sel.apply(geometric_mean)
ml_geomean   = df_ml_sel.apply(geometric_mean)

print("-" * 70)
print(f"{'Geomean':<15} {orig_geomean['area']:.2f} {orig_geomean['delay']:.2f} {orig_geomean['cuts']:.0f} {ml_geomean['area']:.2f} {ml_geomean['delay']:.2f} {ml_geomean['cuts']:.0f}")
print("=" * 70)