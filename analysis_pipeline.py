"""
Sales Analytics Pipeline
Tools: pandas, numpy, matplotlib, seaborn, scikit-learn
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ─── Style ───────────────────────────────────────────────────────────────────
PALETTE = ["#2D6A9F","#F4A261","#2A9D8F","#E76F51","#8338EC","#06D6A0","#FFB703"]
sns.set_theme(style="whitegrid", palette=PALETTE)
plt.rcParams.update({"figure.dpi": 150, "font.family": "DejaVu Sans"})

OUT = "/home/claude/sales_analytics/outputs/"

# ─── 1. LOAD & CLEAN ─────────────────────────────────────────────────────────
print("=" * 60)
print("STEP 1 – LOAD & CLEAN")
print("=" * 60)

df = pd.read_csv("/home/claude/sales_analytics/data/sales_data.csv", parse_dates=["order_date"])

print(f"\nShape: {df.shape}")
print(f"Date range: {df.order_date.min().date()} → {df.order_date.max().date()}")
print(f"\nMissing values:\n{df.isnull().sum()}")
print(f"\nDtypes:\n{df.dtypes}")

# Feature engineering
df["year"]          = df.order_date.dt.year
df["month"]         = df.order_date.dt.month
df["quarter"]       = df.order_date.dt.quarter
df["month_name"]    = df.order_date.dt.strftime("%b")
df["week_of_year"]  = df.order_date.dt.isocalendar().week.astype(int)
df["day_of_week"]   = df.order_date.dt.day_name()
df["profit_margin"] = (df.profit / df.revenue * 100).round(2)
df["revenue_per_unit"] = (df.revenue / df.quantity).round(2)

print("\nSample enriched data:")
print(df[["order_date","category","revenue","profit","profit_margin"]].head())

# ─── 2. SUMMARY STATISTICS ───────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 2 – SUMMARY STATISTICS")
print("=" * 60)

total_rev   = df.revenue.sum()
total_profit = df.profit.sum()
avg_order   = df.revenue.mean()
total_orders = len(df)
unique_customers = df.customer_id.nunique()
avg_margin  = df.profit_margin.mean()

print(f"\n  Total Revenue      : ${total_rev:>15,.2f}")
print(f"  Total Profit       : ${total_profit:>15,.2f}")
print(f"  Avg Order Value    : ${avg_order:>15,.2f}")
print(f"  Total Orders       : {total_orders:>15,}")
print(f"  Unique Customers   : {unique_customers:>15,}")
print(f"  Avg Profit Margin  : {avg_margin:>14.1f}%")

# ─── 3. TIME SERIES ANALYSIS ─────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 3 – TIME SERIES ANALYSIS")
print("=" * 60)

monthly = df.groupby(["year","month"]).agg(
    revenue=("revenue","sum"),
    profit=("profit","sum"),
    orders=("order_id","count")
).reset_index()
monthly["date"] = pd.to_datetime(monthly[["year","month"]].assign(day=1))
monthly = monthly.sort_values("date")

# MoM growth
monthly["rev_mom_pct"] = monthly.revenue.pct_change() * 100
monthly["rolling_3m"]  = monthly.revenue.rolling(3).mean()

print("\nMonthly Revenue (last 6 months):")
print(monthly[["date","revenue","profit","rev_mom_pct"]].tail(6).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Time Series Analysis", fontsize=16, fontweight="bold", y=1.01)

# Revenue over time
ax = axes[0,0]
ax.plot(monthly.date, monthly.revenue/1000, color=PALETTE[0], linewidth=2, label="Revenue")
ax.plot(monthly.date, monthly.rolling_3m/1000, color=PALETTE[2], linewidth=1.5, linestyle="--", label="3M Rolling Avg")
ax.fill_between(monthly.date, monthly.revenue/1000, alpha=0.15, color=PALETTE[0])
ax.set_title("Monthly Revenue (K$)")
ax.set_ylabel("Revenue ($K)")
ax.legend()
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)

# Revenue by quarter
q = df.groupby(["year","quarter"]).revenue.sum().reset_index()
q["label"] = q.year.astype(str) + " Q" + q.quarter.astype(str)
axes[0,1].bar(q.label, q.revenue/1000, color=PALETTE[:len(q)])
axes[0,1].set_title("Revenue by Quarter (K$)")
axes[0,1].set_ylabel("Revenue ($K)")
plt.setp(axes[0,1].xaxis.get_majorticklabels(), rotation=45)

# Monthly profit margin
axes[1,0].plot(monthly.date, monthly.profit/monthly.revenue*100, color=PALETTE[3], linewidth=2)
axes[1,0].axhline(avg_margin, linestyle="--", color="gray", alpha=0.7, label=f"Avg {avg_margin:.1f}%")
axes[1,0].set_title("Monthly Profit Margin %")
axes[1,0].set_ylabel("Margin %")
axes[1,0].legend()
plt.setp(axes[1,0].xaxis.get_majorticklabels(), rotation=30)
axes[1,0].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))

# YoY comparison
yoy = df.groupby(["year","month"]).revenue.sum().unstack(level=0)
for i, yr in enumerate(yoy.columns):
    axes[1,1].plot(range(1,13), yoy[yr]/1000, marker="o", markersize=4, label=str(yr), color=PALETTE[i])
axes[1,1].set_title("Year-over-Year Revenue Comparison")
axes[1,1].set_xticks(range(1,13))
axes[1,1].set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"])
axes[1,1].set_ylabel("Revenue ($K)")
axes[1,1].legend(title="Year")

plt.tight_layout()
plt.savefig(OUT + "01_time_series.png", bbox_inches="tight")
plt.close()
print("  → Saved 01_time_series.png")

# ─── 4. CATEGORY & PRODUCT ANALYSIS ─────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 4 – CATEGORY & PRODUCT ANALYSIS")
print("=" * 60)

cat_df = df.groupby("category").agg(
    revenue=("revenue","sum"),
    profit=("profit","sum"),
    orders=("order_id","count"),
    avg_margin=("profit_margin","mean")
).sort_values("revenue", ascending=False).reset_index()
cat_df["rev_share"] = (cat_df.revenue / cat_df.revenue.sum() * 100).round(1)

print("\nCategory Performance:")
print(cat_df.to_string(index=False))

fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.suptitle("Category & Product Performance", fontsize=14, fontweight="bold")

# Revenue by category
bars = axes[0].barh(cat_df.category, cat_df.revenue/1000, color=PALETTE[:len(cat_df)])
axes[0].set_title("Revenue by Category ($K)")
axes[0].set_xlabel("Revenue ($K)")
for bar, val in zip(bars, cat_df.rev_share):
    axes[0].text(bar.get_width()+5, bar.get_y()+bar.get_height()/2, f"{val}%", va="center", fontsize=9)

# Profit margin by category
colors = [PALETTE[2] if m >= avg_margin else PALETTE[3] for m in cat_df.avg_margin]
axes[1].barh(cat_df.category, cat_df.avg_margin, color=colors)
axes[1].axvline(avg_margin, linestyle="--", color="gray", alpha=0.7)
axes[1].set_title("Avg Profit Margin % by Category")
axes[1].set_xlabel("Margin %")

# Top 10 products by revenue
top_prod = df.groupby("product").revenue.sum().nlargest(10).reset_index()
top_prod.columns = ["prod_name","prod_rev"]
top_prod = top_prod.sort_values("prod_rev", ascending=True)
axes[2].barh(list(top_prod["prod_name"]), list(top_prod["prod_rev"]/1000), color=PALETTE[0])
axes[2].set_title("Top 10 Products by Revenue ($K)")
axes[2].set_xlabel("Revenue ($K)")

plt.tight_layout()
plt.savefig(OUT + "02_category_product.png", bbox_inches="tight")
plt.close()
print("  → Saved 02_category_product.png")

# ─── 5. REGIONAL & CHANNEL ANALYSIS ─────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 5 – REGIONAL & CHANNEL ANALYSIS")
print("=" * 60)

region_df = df.groupby("region").agg(
    revenue=("revenue","sum"), profit=("profit","sum"), orders=("order_id","count")
).reset_index()
channel_df = df.groupby("channel").agg(
    revenue=("revenue","sum"), orders=("order_id","count"), avg_order=("revenue","mean")
).reset_index()

print("\nRegion Performance:")
print(region_df.sort_values("revenue",ascending=False).to_string(index=False))
print("\nChannel Performance:")
print(channel_df.sort_values("revenue",ascending=False).to_string(index=False))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Regional & Channel Analysis", fontsize=14, fontweight="bold")

# Region revenue
axes[0,0].bar(region_df.region, region_df.revenue/1000, color=PALETTE[:len(region_df)])
axes[0,0].set_title("Revenue by Region ($K)")
axes[0,0].set_ylabel("Revenue ($K)")

# Region heatmap - category x region
pivot = df.pivot_table(values="revenue", index="category", columns="region", aggfunc="sum")
sns.heatmap(pivot/1000, annot=True, fmt=".0f", cmap="Blues", ax=axes[0,1], linewidths=0.5)
axes[0,1].set_title("Revenue Heatmap: Category × Region ($K)")

# Channel pie
axes[1,0].pie(channel_df.revenue, labels=channel_df.channel, autopct="%1.1f%%",
              colors=PALETTE[:len(channel_df)], startangle=90)
axes[1,0].set_title("Revenue Share by Channel")

# Channel avg order value
axes[1,1].bar(channel_df.channel, channel_df.avg_order, color=PALETTE[1:1+len(channel_df)])
axes[1,1].set_title("Avg Order Value by Channel ($)")
axes[1,1].set_ylabel("Avg Order ($)")

plt.tight_layout()
plt.savefig(OUT + "03_region_channel.png", bbox_inches="tight")
plt.close()
print("  → Saved 03_region_channel.png")

# ─── 6. CUSTOMER SEGMENT & SALESPERSON ───────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 6 – CUSTOMER SEGMENT & SALESPERSON")
print("=" * 60)

seg_df = df.groupby("customer_segment").agg(
    revenue=("revenue","sum"), profit=("profit","sum"),
    avg_margin=("profit_margin","mean"), orders=("order_id","count")
).sort_values("revenue", ascending=False).reset_index()

sales_df = df.groupby("salesperson").agg(
    revenue=("revenue","sum"), orders=("order_id","count"),
    avg_order=("revenue","mean"), avg_margin=("profit_margin","mean")
).sort_values("revenue",ascending=False).reset_index()

print("\nCustomer Segment:")
print(seg_df.to_string(index=False))
print("\nTop Salespeople:")
print(sales_df.head(5).to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Customer Segments & Salespeople", fontsize=14, fontweight="bold")

# Segment revenue vs margin scatter
scatter = axes[0].scatter(seg_df.revenue/1000, seg_df.avg_margin,
    s=seg_df.orders/5, c=PALETTE[:len(seg_df)], alpha=0.85, zorder=3)
for _, row in seg_df.iterrows():
    axes[0].annotate(row.customer_segment, (row.revenue/1000, row.avg_margin),
                     fontsize=9, ha="center", va="bottom")
axes[0].set_title("Segment: Revenue vs Margin\n(bubble = order count)")
axes[0].set_xlabel("Revenue ($K)")
axes[0].set_ylabel("Avg Margin %")

# Salesperson performance
axes[1].barh(sales_df.salesperson, sales_df.revenue/1000, color=PALETTE[0])
axes[1].set_title("Revenue by Salesperson ($K)")
axes[1].set_xlabel("Revenue ($K)")
axes[1].invert_yaxis()

plt.tight_layout()
plt.savefig(OUT + "04_segment_salesperson.png", bbox_inches="tight")
plt.close()
print("  → Saved 04_segment_salesperson.png")

# ─── 7. DISCOUNT IMPACT ANALYSIS ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 7 – DISCOUNT IMPACT")
print("=" * 60)

disc_df = df.groupby("discount_pct").agg(
    revenue=("revenue","sum"), profit=("profit","sum"),
    orders=("order_id","count"), avg_margin=("profit_margin","mean")
).reset_index()

print(disc_df.to_string(index=False))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Discount Impact Analysis", fontsize=14, fontweight="bold")

axes[0].bar(disc_df.discount_pct.astype(str)+"%", disc_df.revenue/1000, color=PALETTE[0])
ax2 = axes[0].twinx()
ax2.plot(range(len(disc_df)), disc_df.avg_margin, color=PALETTE[3], marker="o", linewidth=2)
ax2.set_ylabel("Avg Margin %", color=PALETTE[3])
axes[0].set_title("Revenue & Margin by Discount Level")
axes[0].set_xlabel("Discount %")
axes[0].set_ylabel("Revenue ($K)")

# Box plot of profit margin by discount
df_box = df[df.discount_pct.isin([0,5,10,15,20,25])]
groups = [df_box[df_box.discount_pct==d].profit_margin.values for d in sorted(df_box.discount_pct.unique())]
labels = [f"{d}%" for d in sorted(df_box.discount_pct.unique())]
bp = axes[1].boxplot(groups, labels=labels, patch_artist=True,
                     boxprops=dict(facecolor=PALETTE[0], alpha=0.6))
axes[1].set_title("Profit Margin Distribution by Discount")
axes[1].set_xlabel("Discount %")
axes[1].set_ylabel("Profit Margin %")

plt.tight_layout()
plt.savefig(OUT + "05_discount_analysis.png", bbox_inches="tight")
plt.close()
print("  → Saved 05_discount_analysis.png")

# ─── 8. CUSTOMER RFM ANALYSIS ────────────────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 8 – RFM CUSTOMER SEGMENTATION")
print("=" * 60)

snapshot_date = df.order_date.max() + pd.Timedelta(days=1)
rfm = df.groupby("customer_id").agg(
    recency=("order_date", lambda x: (snapshot_date - x.max()).days),
    frequency=("order_id", "count"),
    monetary=("revenue", "sum")
).reset_index()

# Score 1-5
for col, ascending in [("recency", False), ("frequency", True), ("monetary", True)]:
    rfm[col+"_score"] = pd.qcut(rfm[col], q=5, duplicates="drop",
        labels=False).fillna(0).astype(int) + 1
    if not ascending:
        rfm[col+"_score"] = 6 - rfm[col+"_score"]
rfm["rfm_score"] = rfm.recency_score + rfm.frequency_score + rfm.monetary_score
rfm["segment"] = pd.cut(rfm.rfm_score, bins=[2,6,9,12,15],
    labels=["At Risk","Needs Attention","Loyal","Champions"])

seg_counts = rfm.segment.value_counts()
print("\nRFM Segment Counts:")
print(seg_counts)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("RFM Customer Segmentation", fontsize=14, fontweight="bold")

# Segment distribution
axes[0].pie(seg_counts, labels=seg_counts.index, autopct="%1.1f%%",
            colors=PALETTE[:len(seg_counts)], startangle=90)
axes[0].set_title("Customer Segments (RFM)")

# Recency vs Monetary scatter colored by segment
seg_colors = {"At Risk": PALETTE[3], "Needs Attention": PALETTE[1],
              "Loyal": PALETTE[0], "Champions": PALETTE[2]}
for seg, grp in rfm.groupby("segment"):
    axes[1].scatter(grp.recency, grp.monetary/1000, alpha=0.5,
                    s=grp.frequency*2, label=seg, color=seg_colors.get(str(seg), "gray"))
axes[1].set_title("Recency vs Monetary Value\n(bubble = frequency)")
axes[1].set_xlabel("Recency (days)")
axes[1].set_ylabel("Total Spend ($K)")
axes[1].legend()

plt.tight_layout()
plt.savefig(OUT + "06_rfm_analysis.png", bbox_inches="tight")
plt.close()
print("  → Saved 06_rfm_analysis.png")

# ─── 9. MACHINE LEARNING – Revenue Prediction ─────────────────────────────
print("\n" + "=" * 60)
print("STEP 9 – ML: REVENUE PREDICTION (Random Forest)")
print("=" * 60)

le = LabelEncoder()
ml_df = df.copy()
for col in ["category","region","channel","customer_segment","salesperson","day_of_week"]:
    ml_df[col+"_enc"] = le.fit_transform(ml_df[col].astype(str))

features = ["quantity","unit_price","discount_pct","month","quarter","day_of_week_enc",
            "category_enc","region_enc","channel_enc","customer_segment_enc","salesperson_enc"]
target = "revenue"

X = ml_df[features]
y = ml_df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest":     RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2  = r2_score(y_test, preds)
    results[name] = {"MAE": mae, "R2": r2, "model": model, "preds": preds}
    print(f"  {name:<22} MAE: ${mae:,.2f}  R²: {r2:.4f}")

best_name = max(results, key=lambda k: results[k]["R2"])
best = results[best_name]
print(f"\n  Best model: {best_name} (R²={best['R2']:.4f})")

# Feature importance
rf_model = results["Random Forest"]["model"]
fi = pd.Series(rf_model.feature_importances_, index=features).sort_values(ascending=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("ML Revenue Prediction", fontsize=14, fontweight="bold")

# Feature importance
fi.plot(kind="barh", ax=axes[0], color=PALETTE[0])
axes[0].set_title("Random Forest Feature Importance")
axes[0].set_xlabel("Importance Score")

# Actual vs Predicted
axes[1].scatter(y_test[:500], best["preds"][:500], alpha=0.4, color=PALETTE[0], s=20)
lim = max(y_test.max(), best["preds"].max())
axes[1].plot([0, lim], [0, lim], "r--", linewidth=1.5)
axes[1].set_title(f"{best_name}: Actual vs Predicted\n(R²={best['R2']:.4f})")
axes[1].set_xlabel("Actual Revenue ($)")
axes[1].set_ylabel("Predicted Revenue ($)")

plt.tight_layout()
plt.savefig(OUT + "07_ml_prediction.png", bbox_inches="tight")
plt.close()
print("  → Saved 07_ml_prediction.png")

# ─── 10. SALES FORECASTING (NAIVE TREND) ─────────────────────────────────────
print("\n" + "=" * 60)
print("STEP 10 – FORECASTING: NEXT 3 MONTHS")
print("=" * 60)

# Simple linear trend forecast
from sklearn.linear_model import LinearRegression as LR
monthly["t"] = range(len(monthly))
lr = LR().fit(monthly[["t"]], monthly["revenue"])

last_t = monthly.t.max()
future_t = pd.DataFrame({"t": [last_t+1, last_t+2, last_t+3]})
forecast_rev = lr.predict(future_t)
last_date = monthly.date.max()
future_dates = [last_date + pd.DateOffset(months=i+1) for i in range(3)]

print("  Forecasted Revenue (next 3 months):")
for d, r in zip(future_dates, forecast_rev):
    print(f"    {d.strftime('%b %Y')}: ${r:,.0f}")

fig, ax = plt.subplots(figsize=(12, 5))
ax.plot(monthly.date, monthly.revenue/1000, color=PALETTE[0], linewidth=2, label="Historical")
ax.plot(future_dates, forecast_rev/1000, color=PALETTE[3], linewidth=2,
        linestyle="--", marker="o", markersize=8, label="Forecast")
ax.fill_between(future_dates, (forecast_rev*0.88)/1000, (forecast_rev*1.12)/1000,
                alpha=0.2, color=PALETTE[3], label="±12% CI")
ax.axvline(monthly.date.max(), color="gray", linestyle=":", alpha=0.7)
ax.set_title("Revenue Forecast – Next 3 Months", fontsize=13, fontweight="bold")
ax.set_ylabel("Revenue ($K)")
ax.legend()
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y"))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30)
plt.tight_layout()
plt.savefig(OUT + "08_forecast.png", bbox_inches="tight")
plt.close()
print("  → Saved 08_forecast.png")

# ─── FINAL: EXPORT ENRICHED DATA ─────────────────────────────────────────────
df.to_csv(OUT + "sales_enriched.csv", index=False)
rfm.to_csv(OUT + "rfm_segments.csv", index=False)
cat_df.to_csv(OUT + "category_summary.csv", index=False)
monthly.to_csv(OUT + "monthly_summary.csv", index=False)

print("\n" + "=" * 60)
print("ALL ANALYSIS COMPLETE")
print("=" * 60)
print(f"\nOutputs saved to: {OUT}")
