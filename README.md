<div align="center">

<!-- Header Banner -->
<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:0D2B4E,100:008E9B&height=200&section=header&text=Cancer%20Data%20Analysis&fontSize=48&fontColor=ffffff&fontAlignY=38&desc=Global%20Cancer%20Patients%20Dataset%20%7C%202015–2024&descAlignY=58&descSize=18" />

<br/>

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white)](https://jupyter.org)
[![Pandas](https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white)](https://pandas.pydata.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)

<br/>

> **A comprehensive exploratory and predictive analysis of 50,000 global cancer patients, covering demographics, risk factors, treatment economics, and machine learning-based severity prediction.**

</div>

---

## 📌 Table of Contents

- [Overview](#-overview)
- [Dataset](#-dataset)
- [Project Structure](#-project-structure)
- [Analysis Modules](#-analysis-modules)
- [Key Findings](#-key-findings)
- [ML Models](#-ml-models)
- [Installation](#-installation)
- [Usage](#-usage)
- [Technologies Used](#-technologies-used)
- [Results Summary](#-results-summary)
- [Contributing](#-contributing)
- [License](#-license)

---

## 🔬 Overview

This project performs a full-stack data analysis pipeline on a global cancer patient dataset spanning **2015–2024**. The analysis covers:

- 📊 **Descriptive statistics** across age, gender, country, cancer type, and stage
- 🔗 **Correlation analysis** between risk factors and cancer severity
- 🩺 **Early-stage diagnosis rates** across 8 cancer types
- 💰 **Economic burden analysis** by demographics and geography
- 🤖 **Machine learning models** (Random Forest) for severity prediction
- 🧪 **Hypothesis testing** (Pearson, Spearman, Kruskal-Wallis, OLS) on clinical outcomes

---

## 📂 Dataset

| Property | Details |
|---|---|
| **Source** | `global_cancer_patients_2015_2024.csv` |
| **Records** | 50,000 patient entries |
| **Features** | 15 variables |
| **Period** | 2015 – 2024 |
| **Countries** | 10 (Australia, Brazil, Canada, China, Germany, India, Japan, Pakistan, UK, USA) |
| **Missing Values** | None |
| **Duplicates** | None |

### Feature Description

| Feature | Type | Description |
|---|---|---|
| `Patient_ID` | object | Unique patient identifier |
| `Age` | int | Patient age (20–89 years) |
| `Gender` | object | Male / Female / Other |
| `Country_Region` | object | Country of patient origin |
| `Year` | int | Year of diagnosis (2015–2024) |
| `Genetic_Risk` | float | Genetic predisposition score (0–10) |
| `Air_Pollution` | float | Environmental exposure score (0–10) |
| `Alcohol_Use` | float | Alcohol consumption score (0–10) |
| `Smoking` | float | Smoking intensity score (0–10) |
| `Obesity_Level` | float | BMI-based obesity score (0–10) |
| `Cancer_Type` | object | Type of cancer (8 types) |
| `Cancer_Stage` | object | Stage 0, I, II, III, or IV |
| `Treatment_Cost_USD` | float | Total treatment cost in USD |
| `Survival_Years` | float | Years survived post-diagnosis |
| `Target_Severity_Score` | float | Composite cancer severity score |

---

## 📁 Project Structure

```
cancer-data-analysis/
│
├── 📓 Cancer data Analysis.ipynb     # Main analysis notebook
├── 📄 global_cancer_patients_2015_2024.csv  # Dataset
├── 📋 README.md                      # Project documentation
├── 📊 report/                        # Generated plots and figures
│   ├── age_distribution.png
│   ├── risk_factor_correlations.png
│   ├── feature_importance.png
│   └── ...
└── 📦 requirements.txt               # Python dependencies
```

---

## 🧩 Analysis Modules

### 1. 📈 Descriptive Analysis
- Age distribution (KDE + Histogram) — Mean: **54.4 years**, Range: 20–89
- Gender distribution — Male (16,796) / Female (16,709) / Other (16,495)
- Country/Region distribution — ~5,000 patients per country (balanced)
- Cancer type & stage distribution — 8 types, 5 stages (~equal representation)
- Treatment cost distribution — Mean: **$52,467**, Range: $5K–$100K (uniform, no skewness)

### 2. 🔬 Risk Factor vs Severity Analysis
Linear regression analysis of 5 risk factors against `Target_Severity_Score`:

| Risk Factor | R² Value | Slope | Interpretation |
|---|---|---|---|
| Smoking | 0.23 | 0.20 | Strong positive link |
| Genetic Risk | 0.23 | 0.20 | Near-equal to smoking |
| Alcohol Use | 0.13 | 0.15 | Moderate contributor |
| Air Pollution | 0.13 | 0.15 | Environmental impact |
| Obesity Level | 0.06 | 0.10 | Weakest predictor |

> All risk factors show **positive slopes** — higher risk consistently maps to higher severity.

### 3. 🏥 Early-Stage Diagnosis Proportion
Proportion of patients diagnosed at Stage 0 or Stage I, by cancer type:

| Cancer Type | Early Diagnosis (%) |
|---|---|
| Liver | 40.61% (**highest**) |
| Colon | 40.42% |
| Skin | 40.41% |
| Prostate | 40.19% |
| Cervical | 39.86% |
| Leukemia | 39.53% |
| Breast | 39.47% |
| Lung | 38.43% (**lowest**) |

### 4. 💰 Economic Burden Analysis
- Mean treatment cost by country ranges only from **$51,568 (Pakistan)** to **$52,899 (China)**, a spread of about 2.5%. A one-way ANOVA finds no significant difference between countries (p = 0.40; Kruskal-Wallis p = 0.40)
- No significant gender-based cost differences (Female $52,091, Male $52,564, Other $52,749; ANOVA p = 0.08)
- No significant age effect on cost: mean cost is $52,128-$52,764 across the four age bands, and age vs cost has r = 0.004 (p = 0.42). Within the five highest-cost countries, patients over 60 average $52,814 versus $52,468 for the rest (p = 0.32)
- The charts in the notebook show small bar-to-bar differences; they are not statistically meaningful, which is typical of a synthetic or uniformly generated dataset

### 5. 🧪 Hypothesis Testing

| Test | Variables | Method | Result |
|---|---|---|---|
| Cost vs Survival | Treatment Cost ↔ Survival Years | Pearson + Spearman | No significant correlation |
| Stage vs Cost | Cancer Stage ↔ Treatment Cost | Kruskal-Wallis (p=0.4254) | No significant difference |
| Stage vs Survival | Cancer Stage ↔ Survival Years | Kruskal-Wallis (p=0.6033) | No significant difference |
| Interaction Effect | Genetic Risk × Smoking → Severity | OLS Regression (p=0.628) | No amplification effect |

---

## 🤖 ML Models

### Random Forest — Target Severity Score Prediction

```
Model        : RandomForestRegressor
n_estimators : 200
max_depth    : None
Train R²     : 0.969
Test R²      : 0.775
```

**Feature Importances** (the model above, with `Treatment_Cost_USD`, `Survival_Years` and `Patient_ID` excluded from the features):

```
Smoking          ████████████████████  25.7%
Genetic Risk     ████████████████████  25.4%
Air Pollution    ████████████          15.9%
Alcohol Use      ████████████          15.8%
Obesity Level    ██████                 8.5%
Age              ██                     2.4%
Other features   each ≤ 1.5%  (Country, Year, Cancer Type, Cancer Stage, Gender)
```

> The model explains **77.5%** of variance in severity score on unseen test data. For context, a plain linear regression on just the five risk factors (Genetic Risk, Air Pollution, Alcohol Use, Smoking, Obesity Level) reaches test R² = 0.79 on the same split, so the severity score looks close to a linear combination of those factors. In this dataset `Target_Severity_Score` is an exact linear function of those five factors plus `Treatment_Cost_USD` (linear R² = 1.000 when cost is included, and cost correlates -0.47 with severity). Adding cost as a feature therefore lifts the random forest's test R² to 0.98 by leakage, so it is excluded from the model on purpose.

### Validity check: is the model learning medicine? (`validity_check.py`)

Short answer: **no.** The severity score is almost a fixed formula of five numbers, and it is unrelated to the clinical variables in the table.
Everything below is reproduced by `python validity_check.py` and pinned by `pytest tests`.

| Check | Result |
|---|---|
| Linear regression on the 5 risk factors, 5-fold CV R² | **0.792** (mean baseline 0.000) |
| The formula it finds | severity = 0.93 + 0.20 Genetic Risk + 0.15 Air Pollution + 0.15 Alcohol + 0.20 Smoking + 0.10 Obesity (+ noise, sd 0.55) |
| Random Forest, train / test R² | 0.969 / 0.775: it **overfits** and still scores below the 5-number formula |
| Random Forest limited to 50 samples per leaf, train / test R² | 0.791 / 0.763: the overfit gap closes, but the score does not improve |
| Severity vs cancer stage / survival / age | ρ = -0.0005 / r = 0.004 / r = -0.002: no relationship |
| Stage vs survival | ρ = -0.003: no relationship |
| Mean smoking score, lung vs other cancers | 4.92 vs 4.94 to 5.08: lung patients do not smoke more |
| Early-stage share by cancer type | 38.4% to 40.6%, chi-square p = 0.23: not significantly different |

The risk factors are also uniform random numbers (0 to 10). The data therefore look synthetic: the "model" recovers the generating formula, and
the "drivers" in the feature-importance chart are that formula's weights, not biology. **Do not use this model or these findings for any
clinical or public-health decision**, and it is deliberately not packaged as a prediction service.

---

## 💡 Key Findings

1. **🚬 Smoking & Genetic Risk carry the largest weights in this dataset's severity score** (0.20 each in the fitted formula; 25.7% + 25.4% of RF importance). This describes how the score was generated, not a clinical effect: the score is unrelated to stage, survival or age (see the validity check).
2. **💰 Treatment costs are NOT correlated with survival** — higher spending doesn't equal longer survival (Pearson r = -0.0004, p = 0.92).
3. **🌍 Costs are essentially the same across countries** — country means differ by only about 2.5% (ANOVA p = 0.40), so this dataset shows no meaningful cost gap between developed and developing nations.
4. **📊 Cancer stage does not significantly affect costs or survival** in this dataset (per Kruskal-Wallis tests).
5. **🧬 Genetic risk and smoking do not interact** to amplify severity — their effects appear independent.
6. **🩺 Early-stage diagnosis rates are similar across cancer types** (38.4% for lung to 40.6% for liver; chi-square p = 0.23). The gap is not statistically significant, so no screening conclusion should be drawn.

---

## ⚙️ Installation

```bash
# Clone the repository
git clone https://github.com/your-username/cancer-data-analysis.git
cd cancer-data-analysis

# Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate       # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### requirements.txt

```
numpy
pandas
matplotlib
seaborn
scipy
scikit-learn
statsmodels
jupyter
```

---

## 🚀 Usage

```bash
# Launch Jupyter Notebook
jupyter notebook Cancer data Analysis.ipynb
```

Or run individual sections by cell — the notebook is organized into clearly labeled markdown sections:

- `# Descriptive Analysis`
- `# Determine the relationship between risk factors and cancer severity`
- `# Analyze the proportion of early-stage diagnoses by cancer type`
- `# Identify key predictors of cancer severity and survival years`
- `# Explore the economic burden of cancer treatment`
- `# Assess whether higher treatment cost is associated with longer survival`
- `# Evaluate if higher cancer stages lead to greater treatment costs and reduced survival years`
- `# Examine whether higher genetic risk amplifies the negative effects of smoking`

---

## 🛠️ Technologies Used

| Library | Purpose |
|---|---|
| `pandas` | Data loading, wrangling, groupby analysis |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting and visualization |
| `seaborn` | Statistical visualizations (KDE, heatmap, barplot) |
| `scipy.stats` | Pearson/Spearman correlation, Kruskal-Wallis, Shapiro-Wilk, linregress |
| `statsmodels` | OLS regression with interaction terms |
| `scikit-learn` | Random Forest, Label Encoding, train-test split, R² evaluation |

---

## 📊 Results Summary

| Analysis | Outcome |
|---|---|
| Dataset Quality | ✅ Clean — 0 nulls, 0 duplicates |
| Top Severity Predictor | 🚬 Smoking (25.7% RF importance; 0.20 weight in the fitted formula) |
| Best Early Diagnosis Rate | 🔴 Liver Cancer (40.61%) |
| Worst Early Diagnosis Rate | 🫁 Lung Cancer (38.43%), not significantly different from the others (p = 0.23) |
| RF Model Test R² | 🤖 0.775, but train R² is 0.969 and a 5-variable linear formula scores 0.792 (see validity check) |
| Cost-Survival Correlation | ❌ None found |
| Stage-Cost Correlation | ❌ None found (p=0.43) |
| Genetic Risk × Smoking Interaction | ❌ Not significant (p=0.63) |
| Highest-cost Region | 🇨🇳 China ($52,899 mean), then USA ($52,879) |
| Lowest-cost Region | 🇵🇰 Pakistan ($51,568 mean); differences between countries are not significant (p = 0.40) |

---

## 🤝 Contributing

Contributions are welcome! To contribute:

1. Fork the repository
2. Create a new branch: `git checkout -b feature/your-feature-name`
3. Make your changes and commit: `git commit -m "Add: your feature description"`
4. Push to the branch: `git push origin feature/your-feature-name`
5. Open a Pull Request

Please ensure your code follows PEP 8 style guidelines and includes appropriate comments.

---

<div align="center">

**If this project helped you, consider giving it a ⭐ on GitHub!**

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:008E9B,100:0D2B4E&height=100&section=footer" />

</div>

## License

Released under the [MIT License](LICENSE).
