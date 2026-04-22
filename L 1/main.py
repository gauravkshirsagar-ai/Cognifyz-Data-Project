# ============================================================
#   Cognifyz Technologies - Data Science Internship
#   Level 1: Task 1 + Task 2 + Task 3
#   File: main.py
#   Dataset: Dataset_.csv  (same folder madhe theva)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ── Color theme ──────────────────────────────────────────────
sns.set_theme(style="whitegrid")
COLORS = sns.color_palette("Set2")

# ── CSV load karto ───────────────────────────────────────────
# Dataset file same folder madhe asavi (Dataset_.csv)
try:
    df = pd.read_csv("Dataset_.csv", encoding="utf-8-sig")
except FileNotFoundError:
   df = pd.read_csv("Dataset .csv", encoding="utf-8-sig")
print("=" * 60)
print("       COGNIFYZ TECHNOLOGIES - DATA SCIENCE INTERNSHIP")
print("=" * 60)


# ============================================================
# LEVEL 1 - TASK 1 : Data Exploration and Preprocessing
# ============================================================
print("\n" + "=" * 60)
print("  LEVEL 1 | TASK 1 : Data Exploration & Preprocessing")
print("=" * 60)

# 1a) Shape
rows, cols = df.shape
print(f"\n📊 Dataset Shape  : {rows} rows  x  {cols} columns")

# 1b) Column names
print(f"\n📋 Columns ({cols}):")
for i, col in enumerate(df.columns, 1):
    print(f"   {i:2}. {col}")

# 1c) Missing values
print("\n🔍 Missing Values per Column:")
missing = df.isnull().sum()
missing_pct = (missing / rows * 100).round(2)
missing_df = pd.DataFrame({"Missing Count": missing, "Missing %": missing_pct})
missing_df = missing_df[missing_df["Missing Count"] > 0]
if missing_df.empty:
    print("   ✅ No missing values found!")
else:
    print(missing_df.to_string())

# 1d) Handle missing values
#    - Cuisines: fill with 'Unknown'
#    - Numerical: fill with median
if "Cuisines" in df.columns:
    before = df["Cuisines"].isnull().sum()
    df["Cuisines"].fillna("Unknown", inplace=True)
    print(f"\n   ✔ 'Cuisines' missing filled with 'Unknown'  ({before} rows)")

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in num_cols:
    if df[col].isnull().sum() > 0:
        med = df[col].median()
        df[col].fillna(med, inplace=True)
        print(f"   ✔ '{col}' missing filled with median ({med})")

print("\n   After handling - Missing Values:")
remaining = df.isnull().sum().sum()
print(f"   Total remaining missing: {remaining}")

# 1e) Data types
print("\n🔢 Data Types:")
print(df.dtypes.to_string())

# 1f) Type conversion - ensure numeric columns are correct
for col in ["Aggregate rating", "Votes", "Average Cost for two", "Price range"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
print("\n   ✔ Numeric conversions applied.")

# 1g) Target variable distribution - Aggregate rating
print("\n📈 'Aggregate rating' Distribution:")
rating = df["Aggregate rating"]
print(f"   Min     : {rating.min()}")
print(f"   Max     : {rating.max()}")
print(f"   Mean    : {rating.mean():.2f}")
print(f"   Median  : {rating.median()}")
print(f"   Std Dev : {rating.std():.2f}")

# Rating bins for class imbalance check
bins = [0, 1, 2, 3, 4, 5]
labels = ["0-1", "1-2", "2-3", "3-4", "4-5"]
df["Rating Bin"] = pd.cut(rating, bins=bins, labels=labels, include_lowest=True)
bin_counts = df["Rating Bin"].value_counts().sort_index()
print("\n   Rating Bin Counts (Class Imbalance check):")
print(bin_counts.to_string())

# Plot - Rating distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Level 1 | Task 1 – Aggregate Rating Distribution", fontsize=14, fontweight="bold")

axes[0].hist(df["Aggregate rating"], bins=20, color=COLORS[0], edgecolor="white")
axes[0].set_title("Histogram – Aggregate Rating")
axes[0].set_xlabel("Rating")
axes[0].set_ylabel("Count")

bin_counts.plot(kind="bar", ax=axes[1], color=COLORS[1], edgecolor="white")
axes[1].set_title("Rating Bins – Class Distribution")
axes[1].set_xlabel("Rating Range")
axes[1].set_ylabel("Count")
axes[1].tick_params(axis="x", rotation=0)

plt.tight_layout()
plt.savefig("task1_rating_distribution.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n   💾 Chart saved: task1_rating_distribution.png")


# ============================================================
# LEVEL 1 - TASK 2 : Descriptive Analysis
# ============================================================
print("\n" + "=" * 60)
print("  LEVEL 1 | TASK 2 : Descriptive Analysis")
print("=" * 60)

# 2a) Basic stats for numerical columns
print("\n📊 Basic Statistical Measures (Numerical Columns):")
print(df[num_cols].describe().round(2).to_string())

# 2b) Categorical distribution
print("\n🌍 Country Code – Value Counts (Top 10):")
print(df["Country Code"].value_counts().head(10).to_string())

print("\n🏙️  City – Value Counts (Top 10):")
print(df["City"].value_counts().head(10).to_string())

print("\n🍽️  Cuisines – Top 15 (single cuisines):")
# Explode multi-cuisine entries
cuisine_series = df["Cuisines"].str.split(", ").explode().str.strip()
print(cuisine_series.value_counts().head(15).to_string())

# 2c) Top cuisines & cities with most restaurants
top_cuisines = cuisine_series.value_counts().head(10)
top_cities   = df["City"].value_counts().head(10)

print(f"\n🏆 Top 10 Cuisines (by restaurant count):")
print(top_cuisines.to_string())

print(f"\n🏆 Top 10 Cities (by restaurant count):")
print(top_cities.to_string())

# Plots
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Level 1 | Task 2 – Descriptive Analysis", fontsize=14, fontweight="bold")

top_cuisines.sort_values().plot(kind="barh", ax=axes[0], color=COLORS[2], edgecolor="white")
axes[0].set_title("Top 10 Cuisines")
axes[0].set_xlabel("Number of Restaurants")

top_cities.sort_values().plot(kind="barh", ax=axes[1], color=COLORS[3], edgecolor="white")
axes[1].set_title("Top 10 Cities")
axes[1].set_xlabel("Number of Restaurants")

plt.tight_layout()
plt.savefig("task2_descriptive.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n   💾 Chart saved: task2_descriptive.png")


# ============================================================
# LEVEL 1 - TASK 3 : Geospatial Analysis
# ============================================================
print("\n" + "=" * 60)
print("  LEVEL 1 | TASK 3 : Geospatial Analysis")
print("=" * 60)

# Drop rows with missing lat/lon
geo_df = df.dropna(subset=["Latitude", "Longitude"]).copy()
geo_df = geo_df[(geo_df["Latitude"] != 0) & (geo_df["Longitude"] != 0)]
print(f"\n🗺️  Valid geo points : {len(geo_df)} restaurants")

# 3a) Scatter map
fig, ax = plt.subplots(figsize=(14, 7))
scatter = ax.scatter(
    geo_df["Longitude"], geo_df["Latitude"],
    c=geo_df["Aggregate rating"], cmap="RdYlGn",
    alpha=0.5, s=10
)
plt.colorbar(scatter, ax=ax, label="Aggregate Rating")
ax.set_title("Level 1 | Task 3 – Restaurant Locations (Color = Rating)", fontsize=13, fontweight="bold")
ax.set_xlabel("Longitude")
ax.set_ylabel("Latitude")
plt.tight_layout()
plt.savefig("task3_map.png", dpi=150, bbox_inches="tight")
plt.show()
print("   💾 Map saved: task3_map.png")

# 3b) Distribution across cities / countries
print("\n🌐 Restaurant count by Country Code (Top 10):")
print(geo_df["Country Code"].value_counts().head(10).to_string())

# 3c) Correlation – location vs rating
print("\n🔗 Correlation: Location vs Aggregate Rating")
corr_lat  = geo_df["Latitude"].corr(geo_df["Aggregate rating"])
corr_lon  = geo_df["Longitude"].corr(geo_df["Aggregate rating"])
print(f"   Latitude  ↔ Rating : {corr_lat:.4f}")
print(f"   Longitude ↔ Rating : {corr_lon:.4f}")
if abs(corr_lat) < 0.1 and abs(corr_lon) < 0.1:
    print("   ➡ Very weak / no correlation between location and rating.")
else:
    print("   ➡ Some correlation exists between location and rating.")

# City-wise avg rating
city_avg_rating = geo_df.groupby("City")["Aggregate rating"].mean().sort_values(ascending=False)
print("\n🏙️  Top 10 Cities by Average Rating:")
print(city_avg_rating.head(10).to_string())

# Plot – city rating + correlation heatmap
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Level 1 | Task 3 – Geospatial Analysis", fontsize=14, fontweight="bold")

city_avg_rating.head(10).sort_values().plot(kind="barh", ax=axes[0], color=COLORS[4], edgecolor="white")
axes[0].set_title("Top 10 Cities – Avg Rating")
axes[0].set_xlabel("Average Rating")

corr_data = geo_df[["Latitude", "Longitude", "Aggregate rating", "Votes", "Average Cost for two"]].corr()
sns.heatmap(corr_data, annot=True, fmt=".2f", cmap="coolwarm", ax=axes[1], linewidths=0.5)
axes[1].set_title("Correlation Heatmap")

plt.tight_layout()
plt.savefig("task3_geo_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("   💾 Chart saved: task3_geo_analysis.png")


# ============================================================
print("\n" + "=" * 60)
print("  ✅  LEVEL 1 – ALL 3 TASKS COMPLETED SUCCESSFULLY!")
print("  📁  4 PNG charts saved in same folder.")
print("=" * 60)
