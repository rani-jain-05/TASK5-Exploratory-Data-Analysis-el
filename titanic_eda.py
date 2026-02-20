"""
Titanic EDA — Standalone Python Script
Task 5: Exploratory Data Analysis
Tools: Pandas, Matplotlib, Seaborn
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Remove this line when running interactively
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.dpi'] = 120
IMGDIR = 'images/'
os.makedirs(IMGDIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1. LOAD & OVERVIEW
# ─────────────────────────────────────────────
df = pd.read_csv('titanic.csv')

print("=" * 60)
print("TITANIC EDA — DATASET OVERVIEW")
print("=" * 60)
print(f"\nShape: {df.shape[0]} rows × {df.shape[1]} columns\n")

print("--- df.info() ---")
df.info()

print("\n--- df.describe() ---")
print(df.describe().round(2))

print("\n--- Missing Values ---")
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
print(pd.DataFrame({'Count': missing, 'Pct (%)': missing_pct})[missing > 0])

print("\n--- Value Counts: Survived ---")
print(df['Survived'].value_counts())
print(f"Survival Rate: {df['Survived'].mean():.1%}")

print("\n--- Value Counts: Pclass ---")
print(df['Pclass'].value_counts().sort_index())

print("\n--- Value Counts: Sex ---")
print(df['Sex'].value_counts())

print("\n--- Value Counts: Embarked ---")
print(df['Embarked'].value_counts())

# ─────────────────────────────────────────────
# 2. UNIVARIATE ANALYSIS
# ─────────────────────────────────────────────
print("\n[2] Generating univariate plots...")

# Survival distribution
fig, ax = plt.subplots(figsize=(6, 4))
counts = df['Survived'].value_counts()
ax.bar(['Did Not Survive', 'Survived'], counts.values,
       color=['#e74c3c', '#2ecc71'], edgecolor='black', linewidth=0.5)
for i, v in enumerate(counts.values):
    ax.text(i, v + 5, str(v), ha='center', fontweight='bold')
ax.set_title('Survival Distribution', fontsize=13, fontweight='bold')
ax.set_ylabel('Count')
plt.tight_layout()
plt.savefig(IMGDIR + '01_survival_dist.png')
plt.close()

# Age histogram
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(df['Age'].dropna(), bins=30, color='#3498db',
        edgecolor='black', linewidth=0.4, alpha=0.85)
ax.axvline(df['Age'].median(), color='red', linestyle='--',
           linewidth=1.5, label=f'Median: {df["Age"].median():.1f}')
ax.set_title('Age Distribution', fontsize=13, fontweight='bold')
ax.set_xlabel('Age')
ax.set_ylabel('Count')
ax.legend()
plt.tight_layout()
plt.savefig(IMGDIR + '04_age_dist.png')
plt.close()

# Fare histogram (log)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(np.log1p(df['Fare']), bins=30, color='#9b59b6',
        edgecolor='black', linewidth=0.4, alpha=0.85)
ax.set_title('Fare Distribution (Log Scale)', fontsize=13, fontweight='bold')
ax.set_xlabel('Log(Fare + 1)')
ax.set_ylabel('Count')
plt.tight_layout()
plt.savefig(IMGDIR + '06_fare_dist.png')
plt.close()

# ─────────────────────────────────────────────
# 3. BIVARIATE ANALYSIS
# ─────────────────────────────────────────────
print("[3] Generating bivariate plots...")

# Survival by Sex
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df, x='Sex', hue='Survived',
              palette={0: '#e74c3c', 1: '#2ecc71'}, ax=ax,
              edgecolor='black', linewidth=0.4)
ax.set_title('Survival by Sex', fontsize=13, fontweight='bold')
ax.legend(['Did Not Survive', 'Survived'])
plt.tight_layout()
plt.savefig(IMGDIR + '02_survival_sex.png')
plt.close()

# Survival by Pclass
fig, ax = plt.subplots(figsize=(6, 4))
sns.countplot(data=df, x='Pclass', hue='Survived',
              palette={0: '#e74c3c', 1: '#2ecc71'}, ax=ax,
              edgecolor='black', linewidth=0.4)
ax.set_title('Survival by Passenger Class', fontsize=13, fontweight='bold')
ax.set_xlabel('Passenger Class')
ax.legend(['Did Not Survive', 'Survived'])
plt.tight_layout()
plt.savefig(IMGDIR + '03_survival_class.png')
plt.close()

# Age boxplot by survival
fig, ax = plt.subplots(figsize=(6, 4))
df2 = df.copy()
df2['S'] = df2['Survived'].map({0: 'Did Not Survive', 1: 'Survived'})
sns.boxplot(data=df2, x='S', y='Age',
            palette={'Did Not Survive': '#e74c3c', 'Survived': '#2ecc71'}, ax=ax)
ax.set_title('Age vs Survival', fontsize=13, fontweight='bold')
ax.set_xlabel('')
plt.tight_layout()
plt.savefig(IMGDIR + '05_age_survival_box.png')
plt.close()

# Fare by class
fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=df, x='Pclass', y='Fare', palette='Set2', ax=ax)
ax.set_title('Fare by Passenger Class', fontsize=13, fontweight='bold')
ax.set_xlabel('Passenger Class')
plt.tight_layout()
plt.savefig(IMGDIR + '07_fare_class_box.png')
plt.close()

# Survival by embarkation
fig, ax = plt.subplots(figsize=(6, 4))
emb_rate = df.groupby('Embarked')['Survived'].mean().reset_index()
bars = ax.bar(emb_rate['Embarked'], emb_rate['Survived'],
              color=['#1abc9c', '#e67e22', '#3498db'], edgecolor='black', linewidth=0.4)
for bar, val in zip(bars, emb_rate['Survived']):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.01,
            f'{val:.1%}', ha='center', fontweight='bold')
ax.set_title('Survival Rate by Embarkation Port', fontsize=13, fontweight='bold')
ax.set_ylabel('Survival Rate')
ax.set_ylim(0, 1)
ax.set_xticklabels(['Cherbourg (C)', 'Queenstown (Q)', 'Southampton (S)'])
plt.tight_layout()
plt.savefig(IMGDIR + '10_survival_embarked.png')
plt.close()

# ─────────────────────────────────────────────
# 4. MULTIVARIATE ANALYSIS
# ─────────────────────────────────────────────
print("[4] Generating multivariate plots...")

# Pairplot
pair_df = df[['Age', 'Fare', 'Pclass', 'Survived']].dropna()
pair_df['Survived'] = pair_df['Survived'].map({0: 'No', 1: 'Yes'})
g = sns.pairplot(pair_df, hue='Survived',
                 palette={'No': '#e74c3c', 'Yes': '#2ecc71'},
                 plot_kws={'alpha': 0.5, 's': 20}, diag_kind='kde')
g.fig.suptitle('Pairplot: Age, Fare, Pclass by Survival', y=1.02,
               fontsize=13, fontweight='bold')
g.fig.savefig(IMGDIR + '09_pairplot.png', bbox_inches='tight')
plt.close()

# ─────────────────────────────────────────────
# 5. CORRELATION HEATMAP
# ─────────────────────────────────────────────
print("[5] Generating correlation heatmap...")

num_cols = ['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']
corr = df[num_cols].corr()

fig, ax = plt.subplots(figsize=(7, 5))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
            center=0, ax=ax, linewidths=0.5, square=True)
ax.set_title('Correlation Heatmap', fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(IMGDIR + '08_heatmap.png')
plt.close()

# ─────────────────────────────────────────────
# 6. SUMMARY
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("SUMMARY OF FINDINGS")
print("=" * 60)

print("\nSurvival Rate by Sex:")
print(df.groupby('Sex')['Survived'].mean().map('{:.1%}'.format))

print("\nSurvival Rate by Class:")
print(df.groupby('Pclass')['Survived'].mean().map('{:.1%}'.format))

print("\nSurvival Rate by Embarkation:")
print(df.groupby('Embarked')['Survived'].mean().map('{:.1%}'.format))

print("\nCorrelation with Survived (numeric):")
print(corr['Survived'].drop('Survived').sort_values(ascending=False).round(3))

print("""
KEY TAKEAWAYS:
  1. Sex is the dominant predictor — females survived 74% vs 19% males
  2. Passenger class strongly influences survival (1st > 2nd > 3rd)
  3. Fare has the highest positive numeric correlation with survival
  4. Age has a mild negative effect — children slightly favored
  5. Cherbourg's higher survival is driven by 1st-class passenger share
  6. Age requires imputation (20% missing) before predictive modeling
""")

print(f"[Done] All charts saved to '{IMGDIR}'")
