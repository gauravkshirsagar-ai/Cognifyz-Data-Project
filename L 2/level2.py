# ============================================================
#   Cognifyz Technologies - Data Science Internship
#   Level 2: Task 1 + Task 2 + Task 3
#   File: level2.py
#   Dataset: Dataset .csv  (same folder madhe asavi)
# ============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

sns.set_theme(style="whitegrid")
COLORS = sns.color_palette("Set2")

# ── CSV load ─────────────────────────────────────────────────
df = pd.read_csv("Dataset .csv", encoding="utf-8-sig")

# Missing values handle
if "Cuisines" in df.columns:
    df["Cuisines"].fillna("Unknown", inplace=True)

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
for col in num_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].median(), inplace=True)

print("=" * 60)
print("       COGNIFYZ TECHNOLOGIES - DATA SCIENCE INTERNSHIP")
print("=" * 60)


# ============================================================
# LEVEL 2 - TASK 1 : Table Booking and Online Delivery
# ============================================================
print("\n" + "=" * 60)
print("  LEVEL 2 | TASK 1 : Table Booking & Online Delivery")
print("=" * 60)

total = len(df)

# 1a) Percentage with table booking & online delivery
table_yes = (df["Has Table booking"] == "Yes").sum()
delivery_yes = (df["Has Online delivery"] == "Yes").sum()

table_pct    = round(table_yes / total * 100, 2)
delivery_pct = round(delivery_yes / total * 100, 2)

print(f"\n📋 Table Booking:")
print(f"   Restaurants WITH    table booking : {table_yes}  ({table_pct}%)")
print(f"   Restaurants WITHOUT table booking : {total - table_yes}  ({100 - table_pct}%)")

print(f"\n🛵 Online Delivery:")
print(f"   Restaurants WITH    online delivery : {delivery_yes}  ({delivery_pct}%)")
print(f"   Restaurants WITHOUT online delivery : {total - delivery_yes}  ({100 - delivery_pct}%)")

# 1b) Average rating - with vs without table booking
avg_with    = df[df["Has Table booking"] == "Yes"]["Aggregate rating"].mean()
avg_without = df[df["Has Table booking"] == "No"]["Aggregate rating"].mean()

print(f"\n⭐ Avg Rating WITH    table booking : {avg_with:.3f}")
print(f"⭐ Avg Rating WITHOUT table booking : {avg_without:.3f}")
print(f"   ➡ Restaurants with table booking have {'higher' if avg_with > avg_without else 'lower'} avg rating.")

# 1c) Online delivery availability by price range
print("\n💰 Online Delivery by Price Range:")
price_delivery = df.groupby("Price range")["Has Online delivery"].apply(
    lambda x: round((x == "Yes").sum() / len(x) * 100, 2)
).reset_index()
price_delivery.columns = ["Price Range", "Online Delivery %"]
print(price_delivery.to_string(index=False))

# Plots
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Level 2 | Task 1 – Table Booking & Online Delivery", fontsize=14, fontweight="bold")

# Pie - Table booking
axes[0].pie(
    [table_yes, total - table_yes],
    labels=["Has Booking", "No Booking"],
    autopct="%1.1f%%", colors=[COLORS[0], COLORS[1]],
    startangle=90, wedgeprops=dict(edgecolor="white")
)
axes[0].set_title("Table Booking %")

# Bar - Avg rating comparison
axes[1].bar(["With Table\nBooking", "Without Table\nBooking"],
            [avg_with, avg_without], color=[COLORS[2], COLORS[3]], edgecolor="white", width=0.5)
axes[1].set_title("Avg Rating: Table Booking vs Not")
axes[1].set_ylabel("Average Rating")
axes[1].set_ylim(0, 5)
for i, v in enumerate([avg_with, avg_without]):
    axes[1].text(i, v + 0.05, f"{v:.2f}", ha="center", fontweight="bold")

# Bar - Online delivery by price range
axes[2].bar(price_delivery["Price Range"].astype(str),
            price_delivery["Online Delivery %"], color=COLORS[4], edgecolor="white")
axes[2].set_title("Online Delivery % by Price Range")
axes[2].set_xlabel("Price Range")
axes[2].set_ylabel("Online Delivery (%)")

plt.tight_layout()
plt.savefig("level2_task1_booking_delivery.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n   💾 Chart saved: level2_task1_booking_delivery.png")


# ============================================================
# LEVEL 2 - TASK 2 : Price Range Analysis
# ============================================================
print("\n" + "=" * 60)
print("  LEVEL 2 | TASK 2 : Price Range Analysis")
print("=" * 60)

# 2a) Most common price range
most_common_price = df["Price range"].value_counts().idxmax()
print(f"\n💰 Most Common Price Range : {most_common_price}")
print(f"\n   Price Range Distribution:")
print(df["Price range"].value_counts().sort_index().to_string())

# 2b) Average rating per price range
avg_rating_price = df.groupby("Price range")["Aggregate rating"].mean().round(3)
print(f"\n⭐ Average Rating per Price Range:")
print(avg_rating_price.to_string())

# 2c) Color that represents highest avg rating
# Rating color is already in dataset
color_rating = df.groupby("Rating color")["Aggregate rating"].mean().sort_values(ascending=False)
best_color = color_rating.idxmax()
print(f"\n🎨 Average Rating by Rating Color:")
print(color_rating.round(3).to_string())
print(f"\n   ✅ Color with HIGHEST avg rating : '{best_color}'")

# Price range vs rating color
price_color = df.groupby(["Price range", "Rating color"]).size().unstack(fill_value=0)
print(f"\n   Price Range vs Rating Color distribution:")
print(price_color.to_string())

# Plots
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Level 2 | Task 2 – Price Range Analysis", fontsize=14, fontweight="bold")

# Bar - price range count
df["Price range"].value_counts().sort_index().plot(
    kind="bar", ax=axes[0], color=COLORS[0], edgecolor="white")
axes[0].set_title("Restaurant Count by Price Range")
axes[0].set_xlabel("Price Range")
axes[0].set_ylabel("Count")
axes[0].tick_params(axis="x", rotation=0)

# Bar - avg rating per price range
avg_rating_price.plot(kind="bar", ax=axes[1], color=COLORS[1], edgecolor="white")
axes[1].set_title("Avg Rating per Price Range")
axes[1].set_xlabel("Price Range")
axes[1].set_ylabel("Average Rating")
axes[1].tick_params(axis="x", rotation=0)
axes[1].set_ylim(0, 5)
for i, v in enumerate(avg_rating_price):
    axes[1].text(i, v + 0.05, f"{v:.2f}", ha="center", fontsize=9, fontweight="bold")

# Bar - avg rating by color
color_map = {
    "Dark Green": "darkgreen", "Green": "green", "Yellow": "gold",
    "Orange": "orange", "Red": "red", "White": "lightgray"
}
bar_colors = [color_map.get(c, "steelblue") for c in color_rating.index]
color_rating.plot(kind="bar", ax=axes[2], color=bar_colors, edgecolor="white")
axes[2].set_title("Avg Rating by Rating Color")
axes[2].set_xlabel("Rating Color")
axes[2].set_ylabel("Average Rating")
axes[2].tick_params(axis="x", rotation=30)

plt.tight_layout()
plt.savefig("level2_task2_price_range.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n   💾 Chart saved: level2_task2_price_range.png")


# ============================================================
# LEVEL 2 - TASK 3 : Feature Engineering
# ============================================================
print("\n" + "=" * 60)
print("  LEVEL 2 | TASK 3 : Feature Engineering")
print("=" * 60)

# 3a) Extract length features
df["Restaurant Name Length"] = df["Restaurant Name"].astype(str).apply(len)
df["Address Length"]         = df["Address"].astype(str).apply(len)

print(f"\n📏 New Feature – 'Restaurant Name Length':")
print(f"   Min: {df['Restaurant Name Length'].min()}  |  Max: {df['Restaurant Name Length'].max()}  |  Mean: {df['Restaurant Name Length'].mean():.2f}")

print(f"\n📏 New Feature – 'Address Length':")
print(f"   Min: {df['Address Length'].min()}  |  Max: {df['Address Length'].max()}  |  Mean: {df['Address Length'].mean():.2f}")

# 3b) Encode categorical columns → binary features
df["Has Table Booking"]   = (df["Has Table booking"] == "Yes").astype(int)
df["Has Online Delivery"] = (df["Has Online delivery"] == "Yes").astype(int)

print(f"\n✅ New Feature – 'Has Table Booking' (0/1):")
print(df["Has Table Booking"].value_counts().to_string())

print(f"\n✅ New Feature – 'Has Online Delivery' (0/1):")
print(df["Has Online Delivery"].value_counts().to_string())

# 3c) Cuisine count feature
df["Cuisine Count"] = df["Cuisines"].apply(
    lambda x: len(str(x).split(",")) if x != "Unknown" else 0
)
print(f"\n🍽️  New Feature – 'Cuisine Count' (cuisines per restaurant):")
print(df["Cuisine Count"].value_counts().sort_index().to_string())

# Show new features sample
print(f"\n📋 Sample of Engineered Features (first 5 rows):")
new_cols = ["Restaurant Name", "Restaurant Name Length", "Address Length",
            "Has Table Booking", "Has Online Delivery", "Cuisine Count"]
print(df[new_cols].head().to_string(index=False))

# Correlation of new features with rating
print(f"\n🔗 Correlation of New Features with Aggregate Rating:")
feat_cols = ["Restaurant Name Length", "Address Length",
             "Has Table Booking", "Has Online Delivery", "Cuisine Count"]
corr_new = df[feat_cols + ["Aggregate rating"]].corr()["Aggregate rating"].drop("Aggregate rating")
print(corr_new.round(4).to_string())

# Plots
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Level 2 | Task 3 – Feature Engineering", fontsize=14, fontweight="bold")

# Hist - name length
axes[0].hist(df["Restaurant Name Length"], bins=20, color=COLORS[0], edgecolor="white")
axes[0].set_title("Restaurant Name Length Distribution")
axes[0].set_xlabel("Name Length (chars)")
axes[0].set_ylabel("Count")

# Bar - cuisine count
df["Cuisine Count"].value_counts().sort_index().plot(
    kind="bar", ax=axes[1], color=COLORS[2], edgecolor="white")
axes[1].set_title("Cuisine Count per Restaurant")
axes[1].set_xlabel("Number of Cuisines")
axes[1].set_ylabel("Count")
axes[1].tick_params(axis="x", rotation=0)

# Bar - correlation with rating
corr_new.sort_values().plot(kind="barh", ax=axes[2], color=COLORS[3], edgecolor="white")
axes[2].set_title("Feature Correlation with Rating")
axes[2].set_xlabel("Correlation")
axes[2].axvline(0, color="gray", linestyle="--", linewidth=0.8)

plt.tight_layout()
plt.savefig("level2_task3_feature_engineering.png", dpi=150, bbox_inches="tight")
plt.show()
print("\n   💾 Chart saved: level2_task3_feature_engineering.png")

# Save enriched dataset
df.to_csv("Dataset_Level2_Engineered.csv", index=False)
print("   💾 Enriched dataset saved: Dataset_Level2_Engineered.csv")

# ============================================================
print("\n" + "=" * 60)
print("  ✅  LEVEL 2 – ALL 3 TASKS COMPLETED SUCCESSFULLY!")
print("  📁  3 PNG charts + 1 enriched CSV saved in folder.")
print("=" * 60)
