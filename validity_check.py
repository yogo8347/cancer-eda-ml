"""Is the 'Target_Severity_Score' model learning anything real?  Reproduces every number in the README's validity section.

Run:  python validity_check.py            (prints a report; ~20 s)
"""
import warnings

import pandas as pd
from scipy import stats
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_val_score, train_test_split

warnings.filterwarnings("ignore")
DATA = "global_cancer_patients_2015_2024.csv"
RISK = ["Genetic_Risk", "Air_Pollution", "Alcohol_Use", "Smoking", "Obesity_Level"]
STAGE = {"Stage 0": 0, "Stage I": 1, "Stage II": 2, "Stage III": 3, "Stage IV": 4}


def run(path=DATA, rf_trees=200) -> dict:
    d = pd.read_csv(path)
    y = d["Target_Severity_Score"]
    kf = KFold(5, shuffle=True, random_state=0)
    out = {"n": len(d)}
    out["cv_r2_mean_baseline"] = float(cross_val_score(DummyRegressor(), d[RISK], y, cv=kf, scoring="r2").mean())
    lin_cv = cross_val_score(LinearRegression(), d[RISK], y, cv=kf, scoring="r2")
    out["cv_r2_linear"], out["cv_r2_linear_sd"] = float(lin_cv.mean()), float(lin_cv.std())
    lin = LinearRegression().fit(d[RISK], y)
    out["linear_coefficients"] = {c: float(v) for c, v in zip(RISK, lin.coef_)}
    out["linear_intercept"] = float(lin.intercept_)
    out["noise_sd"] = float((y - lin.predict(d[RISK])).std())
    X = pd.get_dummies(d.drop(columns=["Patient_ID", "Survival_Years", "Target_Severity_Score", "Treatment_Cost_USD"]),
                       columns=["Gender", "Country_Region", "Cancer_Type", "Cancer_Stage"])
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=40)
    for name, kw in [("rf_default", {}), ("rf_min_leaf_50", {"min_samples_leaf": 50})]:
        rf = RandomForestRegressor(rf_trees, random_state=0, n_jobs=-1, **kw).fit(Xtr, ytr)
        out[name] = {"train_r2": float(rf.score(Xtr, ytr)), "test_r2": float(rf.score(Xte, yte))}
    stage = d["Cancer_Stage"].map(STAGE)
    out["rho_severity_stage"] = float(stats.spearmanr(y, stage)[0])
    out["r_severity_survival"] = float(stats.pearsonr(y, d["Survival_Years"])[0])
    out["r_severity_age"] = float(stats.pearsonr(y, d["Age"])[0])
    out["rho_stage_survival"] = float(stats.spearmanr(stage, d["Survival_Years"])[0])
    out["smoking_mean_by_cancer_type_range"] = [float(v) for v in (d.groupby("Cancer_Type")["Smoking"].mean().agg(["min", "max"]))]
    early = d["Cancer_Stage"].isin(["Stage 0", "Stage I"])
    out["early_rate_by_type"] = {k: float(v * 100) for k, v in early.groupby(d["Cancer_Type"]).mean().items()}
    out["early_rate_chi2_p"] = float(stats.chi2_contingency(pd.crosstab(d["Cancer_Type"], early))[1])
    return out


if __name__ == "__main__":
    r = run()
    c = r["linear_coefficients"]
    print(f"Severity ~ {r['linear_intercept']:.2f} + " + " + ".join(f"{v:.2f}*{k}" for k, v in c.items()))
    print(f"  5-fold CV R2: mean baseline {r['cv_r2_mean_baseline']:.3f} | linear on 5 risk factors {r['cv_r2_linear']:.3f} (+/- {r['cv_r2_linear_sd']:.3f}); noise sd {r['noise_sd']:.2f}")
    for k in ("rf_default", "rf_min_leaf_50"):
        print(f"  {k}: train R2 {r[k]['train_r2']:.3f}  test R2 {r[k]['test_r2']:.3f}")
    print(f"Clinical meaning: severity vs stage rho {r['rho_severity_stage']:+.4f}, vs survival r {r['r_severity_survival']:+.4f}, vs age r {r['r_severity_age']:+.4f}; stage vs survival rho {r['rho_stage_survival']:+.4f}")
    print(f"Mean smoking score by cancer type ranges only {r['smoking_mean_by_cancer_type_range'][0]:.2f} to {r['smoking_mean_by_cancer_type_range'][1]:.2f} (lung is not higher)")
    print(f"Early-stage rate by cancer type {min(r['early_rate_by_type'].values()):.1f}% to {max(r['early_rate_by_type'].values()):.1f}%, chi-square p = {r['early_rate_chi2_p']:.3f}")
