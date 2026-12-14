"""Pins the facts the README's validity section relies on, so they cannot silently drift."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import validity_check as V  # noqa: E402


@pytest.fixture(scope="module")
def r():
    return V.run(os.path.join(ROOT, V.DATA), rf_trees=100)


def test_dataset_is_the_documented_size(r):
    assert r["n"] == 50_000


def test_severity_is_a_near_linear_formula_of_the_five_risk_factors(r):
    assert 0.78 < r["cv_r2_linear"] < 0.80 and r["cv_r2_mean_baseline"] < 0.001
    c = r["linear_coefficients"]
    assert c["Smoking"] == pytest.approx(0.20, abs=0.01) and c["Genetic_Risk"] == pytest.approx(0.20, abs=0.01)
    assert c["Obesity_Level"] == pytest.approx(0.10, abs=0.01)
    assert r["linear_intercept"] == pytest.approx(0.93, abs=0.05) and r["noise_sd"] == pytest.approx(0.55, abs=0.03)


def test_random_forest_overfits_and_does_not_beat_linear(r):
    d = r["rf_default"]
    assert d["train_r2"] - d["test_r2"] > 0.15                      # memorises training rows
    assert d["test_r2"] < r["cv_r2_linear"]                         # worse than the 5-number formula
    assert r["rf_min_leaf_50"]["train_r2"] - r["rf_min_leaf_50"]["test_r2"] < 0.06   # regularised: gap closes, score does not rise


def test_severity_has_no_relationship_to_clinical_variables(r):
    for k in ("rho_severity_stage", "r_severity_survival", "r_severity_age", "rho_stage_survival"):
        assert abs(r[k]) < 0.02, k
    lo, hi = r["smoking_mean_by_cancer_type_range"]
    assert hi - lo < 0.3                                           # lung patients do not smoke more than others


def test_early_diagnosis_differences_between_cancer_types_are_not_significant(r):
    assert r["early_rate_chi2_p"] > 0.05
