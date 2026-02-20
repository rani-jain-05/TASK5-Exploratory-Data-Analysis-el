# Titanic Dataset — Exploratory Data Analysis (EDA)

> **Task 5** | Tools: Python · Pandas · Matplotlib · Seaborn

---

## Project Overview

This project performs a complete Exploratory Data Analysis (EDA) on the Titanic passenger dataset to uncover patterns, trends, and anomalies that influenced survival outcomes.

## Repository Structure

```
titanic-eda/
├── titanic_eda.ipynb          # Jupyter Notebook — full EDA with code + observations
├── titanic_eda.py             # Standalone Python analysis script
├── titanic.csv                # Dataset (891 passengers, 9 features)
├── Titanic_EDA_Report.pdf     # PDF report with all visualizations & findings
├── images/                    # All generated charts
│   ├── 01_survival_dist.png
│   ├── 02_survival_sex.png
│   ├── 03_survival_class.png
│   ├── 04_age_dist.png
│   ├── 05_age_survival_box.png
│   ├── 06_fare_dist.png
│   ├── 07_fare_class_box.png
│   ├── 08_heatmap.png
│   ├── 09_pairplot.png
│   └── 10_survival_embarked.png
└── README.md
```

## Dataset Description

| Column | Type | Description |
|--------|------|-------------|
| PassengerId | int | Unique passenger ID |
| Survived | int | 0 = No, 1 = Yes |
| Pclass | int | Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd) |
| Sex | str | male / female |
| Age | float | Age in years (177 missing values) |
| SibSp | int | # siblings/spouses aboard |
| Parch | int | # parents/children aboard |
| Fare | float | Passenger fare (GBP) |
| Embarked | str | Port: C=Cherbourg, Q=Queenstown, S=Southampton |

## EDA Steps Performed

1. **Dataset Overview** — `.info()`, `.describe()`, `.value_counts()`, missing value analysis
2. **Univariate Analysis** — Histograms and bar plots for individual features
3. **Bivariate Analysis** — Survival breakdown by Sex, Pclass, Age, Fare, Embarked
4. **Multivariate Analysis** — `sns.pairplot()`, Class × Sex survival heatmap
5. **Correlation Analysis** — `sns.heatmap()` on numeric features
6. **Summary of Findings** — Written observations for every chart

## Key Findings

| Factor | Insight |
|--------|---------|
| **Sex** | Strongest predictor — females ~74% vs males ~19% survival |
| **Class** | 1st class passengers dramatically outperformed 3rd class |
| **Fare** | Highest positive numeric correlation with survival (proxy for class) |
| **Age** | Children had slight advantage; weak predictor overall |
| **Embarkation** | Cherbourg best — explained by higher 1st-class passenger share |
| **Missing Data** | Age has ~20% missing — requires imputation before modeling |

## Visualizations

| # | Chart | Key Insight |
|---|-------|-------------|
| 1 | Survival Distribution | 61.6% did not survive |
| 2 | Survival by Sex | Huge gender gap in survival |
| 3 | Survival by Class | Class 1 > Class 2 > Class 3 |
| 4 | Age Histogram | Right-skewed, median ~28 |
| 5 | Age Boxplot by Survival | Survivors slightly younger |
| 6 | Fare Distribution (log) | Bimodal — distinct price tiers |
| 7 | Fare by Class | 1st class fares are extreme outliers |
| 8 | Correlation Heatmap | Fare+, Pclass− most correlated with survival |
| 9 | Pairplot | High fare + low class cluster with survivors |
| 10 | Survival by Embarkation | Cherbourg 55%, Southampton 37% |

## How to Run

### Prerequisites

```bash
pip install pandas matplotlib seaborn jupyter
```

### Run the Notebook

```bash
jupyter notebook titanic_eda.ipynb
```

### Run the Python Script

```bash
python titanic_eda.py
```

## Skills Demonstrated

- Data loading and inspection with **Pandas**
- Statistical summaries using `.describe()`, `.info()`, `.value_counts()`
- Visualization using **Matplotlib** and **Seaborn**
- Pattern identification: survival by gender, class, fare, age
- Anomaly detection: missing values, outliers in Fare
- Written observations for every visualization
- Professional PDF report generation

---

*Task 5 — EDA Assignment | February 2026*
