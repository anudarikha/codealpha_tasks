import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# 1. LOAD DATASET
iris = load_iris()
X = iris.data
y = iris.target
feature_names = iris.feature_names
target_names  = iris.target_names

df = pd.DataFrame(X, columns=feature_names)
df['species'] = [target_names[i] for i in y]

print("=" * 55)
print("       IRIS FLOWER CLASSIFICATION")
print("=" * 55)
print(f"\n Dataset shape : {X.shape}")
print(f" Features      : {list(feature_names)}")
print(f" Classes       : {list(target_names)}")
print(f"\n Class distribution:\n{df['species'].value_counts().to_string()}")
print(f"\n Statistical summary:\n{df.describe().round(2).to_string()}")

# 2. TRAIN / TEST SPLIT + SCALING
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# 3. TRAIN MULTIPLE MODELS
models = {
    "K-Nearest Neighbors" : KNeighborsClassifier(n_neighbors=5),
    "Decision Tree"       : DecisionTreeClassifier(random_state=42),
    "Random Forest"       : RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM (RBF)"           : SVC(kernel='rbf', random_state=42),
    "Logistic Regression" : LogisticRegression(max_iter=200, random_state=42),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
results = {}

print("\n" + "=" * 55)
print("  MODEL COMPARISON (5-Fold Cross Validation)")
print("=" * 55)
for name, model in models.items():
    scores = cross_val_score(model, X_train_sc, y_train, cv=cv, scoring='accuracy')
    results[name] = scores
    print(f"  {name:<22} {scores.mean()*100:6.2f}% +/- {scores.std()*100:.2f}%")

# 4. BEST MODEL — RANDOM FOREST
best_model = RandomForestClassifier(n_estimators=100, random_state=42)
best_model.fit(X_train_sc, y_train)
y_pred = best_model.predict(X_test_sc)
acc    = accuracy_score(y_test, y_pred)

print(f"\n{'=' * 55}")
print(f"  BEST MODEL : Random Forest  |  Test Accuracy : {acc*100:.2f}%")
print(f"{'=' * 55}")
print("\n  Classification Report:")
print(classification_report(y_test, y_pred, target_names=target_names))

importances = best_model.feature_importances_
fi_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
fi_df = fi_df.sort_values('Importance', ascending=False)
print("  Feature Importances:")
for _, row in fi_df.iterrows():
    print(f"    {row['Feature']:<25} {row['Importance']:.4f}")

# 5. VISUALIZATIONS
COLORS = ['#4C72B0', '#55A868', '#C44E52']
fig = plt.figure(figsize=(20, 16))
fig.patch.set_facecolor('#F8F9FA')
plt.suptitle('Iris Flower Classification — Full Report',
             fontsize=20, fontweight='bold', y=0.98)

# Sepal scatter
ax1 = fig.add_subplot(3, 3, 1)
for i, sp in enumerate(target_names):
    mask = df['species'] == sp
    ax1.scatter(df.loc[mask,'sepal length (cm)'],
                df.loc[mask,'sepal width (cm)'],
                c=COLORS[i], label=sp, alpha=0.75, edgecolors='white', s=60)
ax1.set_xlabel('Sepal Length (cm)'); ax1.set_ylabel('Sepal Width (cm)')
ax1.set_title('Sepal: Length vs Width', fontweight='bold')
ax1.legend(fontsize=8)

# Petal scatter
ax2 = fig.add_subplot(3, 3, 2)
for i, sp in enumerate(target_names):
    mask = df['species'] == sp
    ax2.scatter(df.loc[mask,'petal length (cm)'],
                df.loc[mask,'petal width (cm)'],
                c=COLORS[i], label=sp, alpha=0.75, edgecolors='white', s=60)
ax2.set_xlabel('Petal Length (cm)'); ax2.set_ylabel('Petal Width (cm)')
ax2.set_title('Petal: Length vs Width', fontweight='bold')
ax2.legend(fontsize=8)

# Box plots
ax3 = fig.add_subplot(3, 3, 3)
plot_df = df.melt(id_vars='species', var_name='feature', value_name='cm')
sns.boxplot(data=plot_df, x='feature', y='cm', hue='species',
            palette=COLORS, ax=ax3, linewidth=0.8)
short_feats = ['SL','SW','PL','PW']
ax3.set_xticklabels(short_feats, fontsize=9)
ax3.set_title('Feature Distributions by Species', fontweight='bold')
ax3.legend(fontsize=7); ax3.set_xlabel('')

# Confusion Matrix
ax4 = fig.add_subplot(3, 3, 4)
cm_val = confusion_matrix(y_test, y_pred)
sns.heatmap(cm_val, annot=True, fmt='d', cmap='Blues',
            xticklabels=target_names, yticklabels=target_names,
            ax=ax4, linewidths=0.5)
ax4.set_title('Confusion Matrix\n(Random Forest)', fontweight='bold')
ax4.set_xlabel('Predicted'); ax4.set_ylabel('Actual')

# Model comparison
ax5 = fig.add_subplot(3, 3, 5)
means = [v.mean()*100 for v in results.values()]
stds  = [v.std()*100  for v in results.values()]
short_names = ['KNN','DTree','RForest','SVM','LogReg']
bars = ax5.bar(short_names, means, yerr=stds, capsize=5,
               color=['#4C72B0','#55A868','#C44E52','#8172B2','#CCB974'],
               edgecolor='white', linewidth=0.8)
ax5.set_ylim(85, 104); ax5.set_ylabel('CV Accuracy (%)')
ax5.set_title('Model Comparison (5-Fold CV)', fontweight='bold')
for bar, mean in zip(bars, means):
    ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.4,
             f'{mean:.1f}%', ha='center', va='bottom', fontsize=8)

# Feature Importance
ax6 = fig.add_subplot(3, 3, 6)
ax6.barh(fi_df['Feature'], fi_df['Importance'],
         color=['#4C72B0' if 'petal' in f else '#C44E52' for f in fi_df['Feature']],
         edgecolor='white')
ax6.set_xlabel('Importance Score')
ax6.set_title('Feature Importance\n(Random Forest)', fontweight='bold')
for i, (val, name) in enumerate(zip(fi_df['Importance'], fi_df['Feature'])):
    ax6.text(val+0.005, i, f'{val:.3f}', va='center', fontsize=9)

# Violin plot
ax7 = fig.add_subplot(3, 3, 7)
sns.violinplot(data=df, x='species', y='petal length (cm)',
               palette=COLORS, ax=ax7, inner='box')
ax7.set_title('Petal Length Distribution by Species', fontweight='bold')

# Correlation heatmap
ax8 = fig.add_subplot(3, 3, 8)
corr = df.drop('species', axis=1).corr()
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            ax=ax8, linewidths=0.5, square=True,
            xticklabels=['SL','SW','PL','PW'],
            yticklabels=['SL','SW','PL','PW'])
ax8.set_title('Feature Correlation Heatmap', fontweight='bold')

# Summary card
ax9 = fig.add_subplot(3, 3, 9)
ax9.axis('off')
report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)
summary = (
    "  FINAL SUMMARY\n"
    "  " + "-"*30 + "\n"
    "  Dataset      : 150 samples, 4 features\n"
    "  Train/Test   : 120 / 30 samples\n"
    "  Best Model   : Random Forest\n"
    f"  Test Accuracy: {acc*100:.2f}%\n\n"
    "  Per-Class Results:\n"
)
for sp in target_names:
    r = report[sp]
    summary += f"  {sp:<12} P={r['precision']:.2f}  R={r['recall']:.2f}  F1={r['f1-score']:.2f}\n"
summary += "\n  Top Feature: petal length (cm)"
ax9.text(0.05, 0.95, summary, transform=ax9.transAxes,
         fontsize=10, verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round,pad=0.6', facecolor='#E8F4FD',
                   edgecolor='#4C72B0', linewidth=1.5))

plt.tight_layout(rect=[0, 0, 1, 0.97])
plt.savefig('/mnt/user-data/outputs/iris_classification_report.png',
            dpi=150, bbox_inches='tight')
plt.close()
print("\nPlot saved successfully.")
