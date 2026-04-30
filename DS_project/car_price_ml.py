"""
=============================================================
  CAR PRICE PREDICTION — Full Machine Learning Pipeline
  Dataset: Used Cars (Kaggle schema recreation)
=============================================================
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score)
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# 1. LOAD & EXPLORE
# ─────────────────────────────────────────────────────────────
df = pd.read_csv('/home/claude/car_data.csv')

print("=" * 60)
print("         CAR PRICE PREDICTION — ML PIPELINE")
print("=" * 60)
print(f"\n Shape          : {df.shape}")
print(f" Columns        : {list(df.columns)}")
print(f"\n Missing values :\n{df.isnull().sum().to_string()}")
print(f"\n Data types     :\n{df.dtypes.to_string()}")
print(f"\n First 5 rows   :\n{df.head().to_string()}")
print(f"\n Statistical Summary:\n{df.describe().round(2).to_string()}")

# ─────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────
df['Car_Age']          = 2024 - df['Year']
df['Price_Diff']       = df['Present_Price'] - df['Selling_Price']
df['Depreciation_Pct'] = (df['Price_Diff'] / df['Present_Price'] * 100).round(2)
df['Kms_Per_Year']     = (df['Kms_Driven'] / df['Car_Age'].replace(0, 1)).round(0)
df['Brand']            = df['Car_Name'].str.split().str[0]

print("\n Feature Engineering — new columns added:")
print("  Car_Age, Price_Diff, Depreciation_Pct, Kms_Per_Year, Brand")

# ─────────────────────────────────────────────────────────────
# 3. ENCODING
# ─────────────────────────────────────────────────────────────
le = LabelEncoder()
cat_cols = ['Fuel_Type', 'Seller_Type', 'Transmission', 'Brand']
df_enc = df.copy()
for col in cat_cols:
    df_enc[col] = le.fit_transform(df_enc[col])

# ─────────────────────────────────────────────────────────────
# 4. FEATURE SELECTION & SPLIT
# ─────────────────────────────────────────────────────────────
features = ['Present_Price', 'Kms_Driven', 'Car_Age', 'Owner',
            'Fuel_Type', 'Seller_Type', 'Transmission', 'Brand',
            'Kms_Per_Year', 'Depreciation_Pct']
target   = 'Selling_Price'

X = df_enc[features]
y = df_enc[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler   = StandardScaler()
X_tr_sc  = scaler.fit_transform(X_train)
X_te_sc  = scaler.transform(X_test)

print(f"\n Train set : {X_train.shape[0]} samples")
print(f" Test  set : {X_test.shape[0]}  samples")

# ─────────────────────────────────────────────────────────────
# 5. TRAIN MULTIPLE MODELS
# ─────────────────────────────────────────────────────────────
models = {
    'Linear Regression'   : LinearRegression(),
    'Ridge Regression'    : Ridge(alpha=1.0),
    'Lasso Regression'    : Lasso(alpha=0.1),
    'Decision Tree'       : DecisionTreeRegressor(max_depth=6, random_state=42),
    'Random Forest'       : RandomForestRegressor(n_estimators=200, random_state=42),
    'Gradient Boosting'   : GradientBoostingRegressor(n_estimators=200, random_state=42),
}

kf = KFold(n_splits=5, shuffle=True, random_state=42)
cv_results = {}

print("\n" + "=" * 60)
print("  MODEL COMPARISON (5-Fold CV — R² Score)")
print("=" * 60)
for name, model in models.items():
    scores = cross_val_score(model, X_tr_sc, y_train,
                             cv=kf, scoring='r2')
    cv_results[name] = scores
    print(f"  {name:<22} R²={scores.mean():.4f}  ±{scores.std():.4f}")

# ─────────────────────────────────────────────────────────────
# 6. BEST MODEL EVALUATION — GRADIENT BOOSTING
# ─────────────────────────────────────────────────────────────
best = GradientBoostingRegressor(n_estimators=200, random_state=42)
best.fit(X_tr_sc, y_train)
y_pred = best.predict(X_te_sc)

mae  = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2   = r2_score(y_test, y_pred)

print(f"\n{'=' * 60}")
print(f"  BEST MODEL : Gradient Boosting")
print(f"  MAE  : {mae:.4f} Lakhs")
print(f"  RMSE : {rmse:.4f} Lakhs")
print(f"  R²   : {r2:.4f}  ({r2*100:.2f}% variance explained)")
print(f"{'=' * 60}")

# Feature importance
fi = pd.DataFrame({
    'Feature'   : features,
    'Importance': best.feature_importances_
}).sort_values('Importance', ascending=False)

print("\n  Feature Importances (Gradient Boosting):")
for _, row in fi.iterrows():
    bar = '█' * int(row['Importance'] * 50)
    print(f"  {row['Feature']:<22} {bar:<25} {row['Importance']:.4f}")

# ─────────────────────────────────────────────────────────────
# 7. ALL-IN-ONE VISUALIZATION DASHBOARD
# ─────────────────────────────────────────────────────────────
PALETTE = ['#2E86AB','#A23B72','#F18F01','#C73E1D','#3B1F2B','#44BBA4']
FIG_BG  = '#F4F6F9'
CARD_BG = '#FFFFFF'

fig = plt.figure(figsize=(22, 18), facecolor=FIG_BG)
fig.suptitle('🚗  Car Price Prediction — ML Dashboard',
             fontsize=22, fontweight='bold', y=0.99, color='#1A1A2E')
gs = gridspec.GridSpec(3, 4, figure=fig,
                        hspace=0.42, wspace=0.38,
                        left=0.05, right=0.97,
                        top=0.95, bottom=0.04)

# ── A: Selling Price Distribution ──────────────────────────
ax_a = fig.add_subplot(gs[0, 0])
ax_a.set_facecolor(CARD_BG)
ax_a.hist(df['Selling_Price'], bins=30, color=PALETTE[0],
          edgecolor='white', linewidth=0.6, alpha=0.85)
ax_a.axvline(df['Selling_Price'].median(), color=PALETTE[2],
             linestyle='--', linewidth=1.8, label=f"Median={df['Selling_Price'].median():.1f}")
ax_a.set_title('Selling Price Distribution', fontweight='bold', fontsize=11)
ax_a.set_xlabel('Price (Lakhs)'); ax_a.set_ylabel('Count')
ax_a.legend(fontsize=8)

# ── B: Price by Fuel Type ───────────────────────────────────
ax_b = fig.add_subplot(gs[0, 1])
ax_b.set_facecolor(CARD_BG)
fuel_grp = df.groupby('Fuel_Type')['Selling_Price'].mean().sort_values(ascending=False)
bars = ax_b.bar(fuel_grp.index, fuel_grp.values, color=PALETTE[:3],
                edgecolor='white', linewidth=0.8)
for bar in bars:
    ax_b.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
              f'{bar.get_height():.1f}', ha='center', va='bottom', fontsize=9)
ax_b.set_title('Avg Price by Fuel Type', fontweight='bold', fontsize=11)
ax_b.set_ylabel('Avg Price (Lakhs)')

# ── C: Transmission Pie ─────────────────────────────────────
ax_c = fig.add_subplot(gs[0, 2])
ax_c.set_facecolor(CARD_BG)
trans_cnt = df['Transmission'].value_counts()
ax_c.pie(trans_cnt.values, labels=trans_cnt.index,
         colors=[PALETTE[0], PALETTE[1]],
         autopct='%1.1f%%', startangle=90,
         wedgeprops={'edgecolor': 'white', 'linewidth': 1.5})
ax_c.set_title('Transmission Split', fontweight='bold', fontsize=11)

# ── D: Price vs Present Price scatter ──────────────────────
ax_d = fig.add_subplot(gs[0, 3])
ax_d.set_facecolor(CARD_BG)
fuel_colors = {'Petrol': PALETTE[0], 'Diesel': PALETTE[1], 'CNG': PALETTE[2]}
for fuel, grp in df.groupby('Fuel_Type'):
    ax_d.scatter(grp['Present_Price'], grp['Selling_Price'],
                 c=fuel_colors[fuel], label=fuel, alpha=0.65,
                 edgecolors='white', s=45, linewidth=0.5)
ax_d.set_xlabel('Present Price (Lakhs)')
ax_d.set_ylabel('Selling Price (Lakhs)')
ax_d.set_title('Selling vs Present Price', fontweight='bold', fontsize=11)
ax_d.legend(fontsize=8)

# ── E: Correlation Heatmap ──────────────────────────────────
ax_e = fig.add_subplot(gs[1, 0:2])
ax_e.set_facecolor(CARD_BG)
num_cols = ['Selling_Price','Present_Price','Kms_Driven',
            'Car_Age','Owner','Kms_Per_Year','Depreciation_Pct']
corr_df = df_enc[num_cols].corr()
mask = np.triu(np.ones_like(corr_df, dtype=bool))
sns.heatmap(corr_df, ax=ax_e, mask=mask, annot=True, fmt='.2f',
            cmap='RdYlGn', linewidths=0.4, square=False,
            annot_kws={'size': 8}, vmin=-1, vmax=1)
ax_e.set_title('Feature Correlation Matrix', fontweight='bold', fontsize=11)

# ── F: Model Comparison ─────────────────────────────────────
ax_f = fig.add_subplot(gs[1, 2:4])
ax_f.set_facecolor(CARD_BG)
model_names = [k.replace(' Regression','').replace(' ','_') for k in cv_results]
short = ['Linear','Ridge','Lasso','Dtree','RF','GBM']
means = [v.mean() for v in cv_results.values()]
stds  = [v.std()  for v in cv_results.values()]
bars2 = ax_f.bar(short, means, yerr=stds, capsize=5,
                 color=PALETTE, edgecolor='white', linewidth=0.8)
ax_f.set_ylim(0, 1.1); ax_f.set_ylabel('R² Score (CV)')
ax_f.set_title('Model Comparison — Cross-Validation R²', fontweight='bold', fontsize=11)
ax_f.axhline(0.9, color='gray', linestyle=':', linewidth=1)
for bar, mean in zip(bars2, means):
    ax_f.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
              f'{mean:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')

# ── G: Actual vs Predicted ──────────────────────────────────
ax_g = fig.add_subplot(gs[2, 0])
ax_g.set_facecolor(CARD_BG)
mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
ax_g.scatter(y_test, y_pred, c=PALETTE[0], alpha=0.65,
             edgecolors='white', s=40, linewidth=0.5)
ax_g.plot([mn, mx], [mn, mx], 'r--', linewidth=1.8, label='Perfect fit')
ax_g.set_xlabel('Actual Price (Lakhs)')
ax_g.set_ylabel('Predicted Price (Lakhs)')
ax_g.set_title('Actual vs Predicted', fontweight='bold', fontsize=11)
ax_g.legend(fontsize=8)
ax_g.text(0.05, 0.93, f'R²={r2:.3f}', transform=ax_g.transAxes,
          fontsize=9, color=PALETTE[2], fontweight='bold')

# ── H: Residual Plot ────────────────────────────────────────
ax_h = fig.add_subplot(gs[2, 1])
ax_h.set_facecolor(CARD_BG)
residuals = y_test.values - y_pred
ax_h.scatter(y_pred, residuals, c=PALETTE[1], alpha=0.65,
             edgecolors='white', s=40, linewidth=0.5)
ax_h.axhline(0, color='red', linestyle='--', linewidth=1.8)
ax_h.set_xlabel('Predicted Price (Lakhs)')
ax_h.set_ylabel('Residuals')
ax_h.set_title('Residual Plot', fontweight='bold', fontsize=11)

# ── I: Feature Importance ───────────────────────────────────
ax_i = fig.add_subplot(gs[2, 2])
ax_i.set_facecolor(CARD_BG)
ax_i.barh(fi['Feature'], fi['Importance'],
          color=[PALETTE[i % len(PALETTE)] for i in range(len(fi))],
          edgecolor='white', linewidth=0.6)
ax_i.set_xlabel('Importance Score')
ax_i.set_title('Feature Importances\n(Gradient Boosting)', fontweight='bold', fontsize=11)
for i, val in enumerate(fi['Importance']):
    ax_i.text(val+0.002, i, f'{val:.3f}', va='center', fontsize=8)

# ── J: Summary Card ─────────────────────────────────────────
ax_j = fig.add_subplot(gs[2, 3])
ax_j.set_facecolor(CARD_BG)
ax_j.axis('off')
summary = (
    "  SUMMARY REPORT\n"
    "  " + "─"*28 + "\n"
    f"  Dataset     : 301 used cars\n"
    f"  Features    : {len(features)} (after engineering)\n"
    f"  Train/Test  : 240 / 61 samples\n\n"
    "  BEST MODEL  : Gradient Boosting\n\n"
    f"  R²   Score  : {r2:.4f}\n"
    f"  MAE         : {mae:.4f} Lakhs\n"
    f"  RMSE        : {rmse:.4f} Lakhs\n\n"
    "  Top Predictors:\n"
)
for _, row in fi.head(4).iterrows():
    summary += f"   • {row['Feature']:<20} {row['Importance']:.3f}\n"
ax_j.text(0.04, 0.97, summary, transform=ax_j.transAxes,
          fontsize=9.5, verticalalignment='top', fontfamily='monospace',
          bbox=dict(boxstyle='round,pad=0.7', facecolor='#EBF5FB',
                    edgecolor='#2E86AB', linewidth=1.8))

plt.savefig('/mnt/user-data/outputs/car_price_prediction_report.png',
            dpi=150, bbox_inches='tight', facecolor=FIG_BG)
plt.close()
print("\nDashboard saved successfully.")
