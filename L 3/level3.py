# ============================================================
#   Cognifyz Technologies - Data Science Internship
#   Level 3: Task 1 + Task 2 + Task 3
#   File: level3.py
#   Dataset: Dataset .csv  (same folder madhe asavi)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import LabelEncoder

sns.set_theme(style="whitegrid")
COLORS = sns.color_palette("Set2")

# ── CSV load ─────────────────────────────────────────────────
df = pd.read_csv("Dataset .csv", encoding="utf-8-sig")

# ── Preprocessing ────────────────────────────────────────────
if "Cuisines" in df.columns:
    df["Cuisines"].fillna("Unknown", inplace=True)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)

# Feature Engineering (Level 2 features reuse)
df["Restaurant Name Length"] = df["Restaurant Name"].astype(str).apply(len)
df["Address Length"]         = df["Address"].astype(str).apply(len)
df["Has Table Booking"]      = (df["Has Table booking"] == "Yes").astype(int)
df["Has Online Delivery"]    = (df["Has Online delivery"] == "Yes").astype(int)
df["Cuisine Count"]          = df["Cuisines"].apply(
    lambda x: len(str(x).split(",")) if x != "Unknown" else 0)

print("=" * 60)
print("       COGNIFYZ TECHNOLOGIES - DATA SCIENCE INTERNSHIP")
print("=" * 60)


# ============================================================
# LEVEL 3 - TASK 1 : Predictive Modeling
# ============================================================
print("\n" + "=" * 60)
print("  LEVEL 3 | TASK 1 : Predictive Modeling")
print("=" * 60)

# Features for model
features = [
    "Average Cost for two", "Price range", "Votes",
    "Has Table Booking", "Has Online Delivery",
    "Restaurant Name Length", "Address Length", "Cuisine Count"
]

X = df[features]
y = df["Aggregate rating"]

# Remove rows where rating = 0 (unrated)
mask = y > 0
X = X[mask]
y = y[mask]

print(f"\n📊 Dataset for modeling: {len(X)} rows  |  {len(features)} features")
print(f"   Features used: {features}")

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)
print(f"\n✂️  Train size: {len(X_train)}  |  Test size: {len(X_test)}")

# Helper function
def evaluate(name, model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    mae  = mean_absolute_error(y_te, pred)
    mse  = mean_squared_error(y_te, pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_te, pred)
    print(f"\n   🔹 {name}")
    print(f"      MAE  : {mae:.4f}")
    print(f"      RMSE : {rmse:.4f}")
    print(f"      R²   : {r2:.4f}")
    return pred, {"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2}

print("\n📈 Model Training & Evaluation:")

# 1) Linear Regression
lr_model = LinearRegression()
lr_pred, lr_scores = evaluate("Linear Regression", lr_model,
                               X_train, X_test, y_train, y_test)

# 2) Decision Tree
dt_model = DecisionTreeRegressor(max_depth=10, random_state=42)
dt_pred, dt_scores = evaluate("Decision Tree", dt_model,
                               X_train, X_test, y_train, y_test)

# 3) Random Forest
rf_model = RandomForestRegressor(n_estimators=100, max_depth=10, random_state=42)
rf_pred, rf_scores = evaluate("Random Forest", rf_model,
                               X_train, X_test, y_train, y_test)

# Compare
results_df = pd.DataFrame([lr_scores, dt_scores, rf_scores])
print("\n📊 Model Comparison:")
print(results_df.to_string(index=False))

best_model = results_df.loc[results_df["R2"].idxmax(), "Model"]
print(f"\n   🏆 Best Model : {best_model}")

# Feature importance (Random Forest)
feat_imp = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=False)
print(f"\n🌲 Random Forest Feature Importance:")
print(feat_imp.round(4).to_string())

# Plots
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Level 3 | Task 1 – Predictive Modeling", fontsize=14, fontweight="bold")

# Actual vs Predicted - Random Forest
axes[0].scatter(y_test, rf_pred, alpha=0.3, color=COLORS[0], s=10)
axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=1.5)
axes[0].set_title("Random Forest: Actual vs Predicted")
axes[0].set_xlabel("Actual Rating")
axes[0].set_ylabel("Predicted Rating")

# Model comparison bar
x_pos = np.arange(3)
r2_vals = [lr_scores["R2"], dt_scores["R2"], rf_scores["R2"]]
bars = axes[1].bar(["Linear\nRegression", "Decision\nTree", "Random\nForest"],
                   r2_vals, color=COLORS[:3], edgecolor="white")
axes[1].set_title("R² Score Comparison")
axes[1].set_ylabel("R² Score")
axes[1].set_ylim(0, 1)
for bar, val in zip(bars, r2_vals):
    axes[1].text(bar.get_x() + bar.get_width()/2, val + 0.01,
                 f"{val:.3f}", ha="center", fontweight="bold")

# Feature importance
feat_imp.plot(kind="barh", ax=axes[2], color=COLORS[3], edgecolor="white")
axes[2].set_title("Feature Importance (Random Forest)")
axes[2].set_xlabel("Importance")

plt.tight_layout()
plt.savefig("level3_task1_predictive_modeling.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n   💾 Chart saved: level3_task1_predictive_modeling.png")


# ============================================================
# LEVEL 3 - TASK 2 : Customer Preference Analysis
# ============================================================
print("\n" + "=" * 60)
print("  LEVEL 3 | TASK 2 : Customer Preference Analysis")
print("=" * 60)

# Explode cuisines
cuisine_df = df.assign(Cuisine=df["Cuisines"].str.split(", ")).explode("Cuisine")
cuisine_df["Cuisine"] = cuisine_df["Cuisine"].str.strip()

# 2a) Cuisine vs Rating
cuisine_rating = cuisine_df.groupby("Cuisine")["Aggregate rating"].mean()
cuisine_count  = cuisine_df.groupby("Cuisine").size()

# Filter cuisines with at least 50 restaurants
popular = cuisine_count[cuisine_count >= 50].index
cuisine_rating_filtered = cuisine_rating[popular].sort_values(ascending=False)

print(f"\n⭐ Top 10 Cuisines by Average Rating (min 50 restaurants):")
print(cuisine_rating_filtered.head(10).round(3).to_string())

print(f"\n⬇️  Bottom 5 Cuisines by Average Rating:")
print(cuisine_rating_filtered.tail(5).round(3).to_string())

# 2b) Most popular cuisines by votes
cuisine_votes = cuisine_df.groupby("Cuisine")["Votes"].sum().sort_values(ascending=False)
print(f"\n🗳️  Top 10 Most Popular Cuisines (by total votes):")
print(cuisine_votes.head(10).to_string())

# 2c) Cuisines with higher ratings
top_rated_cuisines = cuisine_rating_filtered.head(10)
print(f"\n🏆 Cuisines with Highest Avg Ratings:")
print(top_rated_cuisines.round(3).to_string())

# Plots
fig, axes = plt.subplots(1, 3, figsize=(20, 7))
fig.suptitle("Level 3 | Task 2 – Customer Preference Analysis", fontsize=14, fontweight="bold")

# Top cuisines by avg rating
cuisine_rating_filtered.head(10).sort_values().plot(
    kind="barh", ax=axes[0], color=COLORS[0], edgecolor="white")
axes[0].set_title("Top 10 Cuisines by Avg Rating")
axes[0].set_xlabel("Average Rating")

# Top cuisines by votes
cuisine_votes.head(10).sort_values().plot(
    kind="barh", ax=axes[1], color=COLORS[1], edgecolor="white")
axes[1].set_title("Top 10 Cuisines by Total Votes")
axes[1].set_xlabel("Total Votes")

# Box plot - top 8 cuisines rating distribution
top8 = cuisine_rating_filtered.head(8).index.tolist()
top8_data = cuisine_df[cuisine_df["Cuisine"].isin(top8)]
top8_data.boxplot(column="Aggregate rating", by="Cuisine", ax=axes[2],
                  patch_artist=True)
axes[2].set_title("Rating Distribution – Top 8 Cuisines")
axes[2].set_xlabel("Cuisine")
axes[2].set_ylabel("Aggregate Rating")
plt.sca(axes[2])
plt.xticks(rotation=45, ha="right")

plt.tight_layout()
plt.savefig("level3_task2_customer_preference.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n   💾 Chart saved: level3_task2_customer_preference.png")


# ============================================================
# LEVEL 3 - TASK 3 : Data Visualization
# ============================================================
print("\n" + "=" * 60)
print("  LEVEL 3 | TASK 3 : Data Visualization")
print("=" * 60)

# 3a) Rating distribution - histogram + KDE
fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle("Level 3 | Task 3 – Data Visualization", fontsize=15, fontweight="bold")

# Plot 1: Histogram of ratings
axes[0][0].hist(df[df["Aggregate rating"] > 0]["Aggregate rating"],
                bins=20, color=COLORS[0], edgecolor="white", density=True)
axes[0][0].set_title("Rating Distribution (Histogram)")
axes[0][0].set_xlabel("Aggregate Rating")
axes[0][0].set_ylabel("Density")

# Plot 2: Bar plot - avg rating by cuisine (top 10)
top10_cuisine_rating = cuisine_rating_filtered.head(10)
axes[0][1].barh(top10_cuisine_rating.index, top10_cuisine_rating.values,
                color=COLORS[1], edgecolor="white")
axes[0][1].set_title("Avg Rating – Top 10 Cuisines")
axes[0][1].set_xlabel("Average Rating")

# Plot 3: Avg rating by city (top 10)
city_avg = df[df["Aggregate rating"] > 0].groupby("City")["Aggregate rating"].mean()
city_count = df.groupby("City").size()
city_avg_filtered = city_avg[city_count >= 50].sort_values(ascending=False).head(10)
axes[0][2].barh(city_avg_filtered.index, city_avg_filtered.values,
                color=COLORS[2], edgecolor="white")
axes[0][2].set_title("Avg Rating – Top 10 Cities (min 50 restaurants)")
axes[0][2].set_xlabel("Average Rating")

# Plot 4: Votes vs Rating scatter
sample = df[df["Aggregate rating"] > 0].sample(min(2000, len(df)), random_state=42)
axes[1][0].scatter(sample["Votes"], sample["Aggregate rating"],
                   alpha=0.3, color=COLORS[3], s=10)
axes[1][0].set_title("Votes vs Aggregate Rating")
axes[1][0].set_xlabel("Votes")
axes[1][0].set_ylabel("Rating")

# Plot 5: Avg cost vs Rating scatter
axes[1][1].scatter(sample["Average Cost for two"], sample["Aggregate rating"],
                   alpha=0.3, color=COLORS[4], s=10)
axes[1][1].set_title("Avg Cost for Two vs Rating")
axes[1][1].set_xlabel("Average Cost for Two")
axes[1][1].set_ylabel("Rating")
axes[1][1].set_xlim(0, sample["Average Cost for two"].quantile(0.95))

# Plot 6: Correlation heatmap
corr_features = ["Aggregate rating", "Votes", "Average Cost for two",
                 "Price range", "Has Table Booking", "Has Online Delivery", "Cuisine Count"]
corr_matrix = df[corr_features].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            ax=axes[1][2], linewidths=0.5, annot_kws={"size": 8})
axes[1][2].set_title("Feature Correlation Heatmap")

plt.tight_layout()
plt.savefig("level3_task3_visualization.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n   💾 Chart saved: level3_task3_visualization.png")

print("\n   📊 Key Insights:")
print(f"   • Votes vs Rating correlation     : {df['Votes'].corr(df['Aggregate rating']):.4f}")
print(f"   • Cost vs Rating correlation      : {df['Average Cost for two'].corr(df['Aggregate rating']):.4f}")
print(f"   • Price range vs Rating corr      : {df['Price range'].corr(df['Aggregate rating']):.4f}")
print(f"   • Table Booking vs Rating corr    : {df['Has Table Booking'].corr(df['Aggregate rating']):.4f}")
print(f"   • Online Delivery vs Rating corr  : {df['Has Online Delivery'].corr(df['Aggregate rating']):.4f}")

# ============================================================
print("\n" + "=" * 60)
print("  ✅  LEVEL 3 – ALL 3 TASKS COMPLETED SUCCESSFULLY!")
print("  📁  3 PNG charts saved in L 3 folder.")
print("=" * 60)
