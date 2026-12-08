# Health Insurance Claim Amount Prediction

**Team:** Team Insight (placeholder team name — replace before submission)
**Subject:** Fundamentals of Machine Learning
**Lecturer:** Mr. HIM Soklong
**Task:** Final group project — regression on a shared tabular dataset

---

## 1. Business question

> **For a new health-insurance applicant, how much should we expect the insurer to pay in claims next year so that the underwriting team can set a fair premium and reserve enough money?**

- **Who uses the answer:** the underwriting / pricing team and the finance team of a health insurer.
- **Decision it supports:** set the quoted premium, decide who needs extra medical checks, and plan claim reserves.
- **Problem type:** **regression**. The target `claim` is a continuous dollar amount.
- **Main metric: RMSE (root mean squared error, USD, lower is better).** Insurance errors are asymmetric: a few very large under-estimates are much more expensive than many small errors, and RMSE penalises large errors more strongly than MAE. We also report **MAE** (the typical dollar error, easier for a manager to read) and **R²** (share of claim variation explained).
- **Baseline:** predict the training mean for every applicant. It gives a test RMSE of **$12,830.81** and R² ≈ 0. Every model must beat it.

## 2. Dataset

| Item | Detail |
|---|---|
| Source | Course-provided `insurance_data.csv`, adapted from the public **Medical Cost Personal Datasets** on Kaggle |
| Link | <https://www.kaggle.com/datasets/mirichoi0218/insurance> |
| Rows | **1,340 patients** (1,072 train / 268 test) |
| Input features | `age`, `gender`, `bmi`, `bloodpressure`, `diabetic`, `children`, `smoker`, `region` (**8 features**) |
| Target | `claim` — annual claim amount in USD |
| Protected / personal data | None used. `index` and `PatientID` are dropped before modelling |
| Missing values | `age`: 5 (0.37%); `region`: 3 (0.22%); no other missing values |

The file used here adds `bloodpressure` and `diabetic` to the familiar Medical Cost dataset and renames the target to `claim`. It is used as a course project dataset; it is **not** a production actuarial dataset.

## 3. Repository structure

```
project-ml/
  README.md
  requirements.txt
  data/
    raw/insurance.csv                 original dataset
    processed/train.csv               shared processed training set (1,072 rows)
    processed/test.csv                shared processed test set (268 rows)
    processed/preprocessing_metadata.json
  notebooks/
    01_eda_preprocessing.ipynb        shared EDA, split, preprocessing, baseline
    02_sokha_chan_linear_regression.ipynb
    02_dara_vong_random_forest.ipynb
    02_bopha_sok_gradient_boosting.ipynb
    02_vireak_lim_k_nearest_neighbors.ipynb
    02_sreypov_meas_support_vector_regression.ipynb
    03_comparison.ipynb               shared comparison, recommendation, saved pipeline
  results/
    baseline.csv
    sokha_chan_linear_regression.csv
    dara_vong_random_forest.csv
    bopha_sok_gradient_boosting.csv
    vireak_lim_k_nearest_neighbors.csv
    sreypov_meas_support_vector_regression.csv
    pred_*.csv                        test predictions used for comparison charts
    comparison_table.csv
  models/
    best_model.joblib                 recommended Pipeline (preprocessing + model)
  app/
    app.py                            Streamlit demo (loads best_model.joblib)
  slides/
    slides.pdf                        14-slide presentation
    figures/                          charts, IDT logo and app screenshot
  reports/figures/                    EDA and model evaluation charts
  src/features.py                     shared feature engineering (used by the saved pipeline)
  docs/                               original project instructions PDF
  scripts/                            reproducible build scripts (incl. reproduce.sh)
```

## 4. Shared preprocessing (Part A)

All members use exactly `data/processed/train.csv` and `data/processed/test.csv`.

1. **Split first:** 80/20 hold-out with `random_state=42`, created **before** any transformer is fitted.
2. **Missing values:** median imputation for `age`, most-frequent (mode) imputation for `region` — both fitted on the training rows only.
3. **Encoding:** one-hot encoding with `drop='first'` for `gender`, `diabetic`, `smoker`, `region`.
4. **Scaling:** `StandardScaler` on the numeric features, fitted on the training rows only.
5. **New features:**
   - `bmi_smoker = bmi × smoker_flag` — captures the strong interaction visible in the EDA (high BMI is much riskier for smokers).
   - `is_obese = 1 if BMI ≥ 30` — a clinically meaningful threshold.
6. **Baseline:** `DummyRegressor(strategy='mean')`; test RMSE **$12,830.81**, R² ≈ 0.

The saved demo pipeline repeats the same logic from raw input, so the app can accept the original columns and does not retrain anything.

## 5. Member table

> **Replace the placeholder names and GitHub handles with the real team members before submission.** Every member must commit their own notebook and result file from their own account.

| Name | GitHub username | Algorithm | Notebook | Shared tasks |
|---|---|---|---|---|
| Sokha Chan | `@sokha-chan` | Linear Regression | `02_sokha_chan_linear_regression.ipynb` | Coordinator · business framing · dataset sourcing · README |
| Dara Vong | `@dara-vong` | Random Forest | `02_dara_vong_random_forest.ipynb` | EDA · charts · business interpretation |
| Bopha Sok | `@bopha-sok` | Gradient Boosting | `02_bopha_sok_gradient_boosting.ipynb` | Shared preprocessing · missing values · encoding · new features |
| Vireak Lim | `@vireak-lim` | k-Nearest Neighbors | `02_vireak_lim_k_nearest_neighbors.ipynb` | Baseline · comparison notebook · trade-offs |
| Sreypov Meas | `@sreypov-meas` | Support Vector Regression | `02_sreypov_meas_support_vector_regression.ipynb` | Demo app · slides · presentation rehearsal |

A team of 5 compares 5 different algorithms. Linear Regression is the required simple, easy-to-explain model.

## 6. Results summary

All models were tuned with `GridSearchCV(cv=5, scoring='neg_root_mean_squared_error')` on the shared training set and evaluated once on the shared test set.

| Rank | Model | CV RMSE | Test RMSE | Test MAE | Test R² | Train R² | Train−Test R² gap | Train time (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Gradient Boosting** | $5,373 | **$4,965** | $3,749 | **0.850** | 0.836 | −0.014 | 2.3 |
| 2 | Random Forest | $5,384 | $5,077 | $3,761 | 0.843 | 0.878 | 0.035 | 4.8 |
| 3 | k-Nearest Neighbors | $5,746 | $5,108 | $3,785 | 0.841 | 1.000 | 0.159 | 1.3 |
| 4 | Linear Regression | $5,788 | $5,652 | $4,213 | 0.806 | 0.771 | −0.035 | 0.04 |
| 5 | Support Vector Regression | $6,191 | $6,064 | $4,352 | 0.776 | 0.738 | −0.038 | 1.8 |
| — | Dummy (mean baseline) | $11,917 | $12,831 | $9,553 | −0.002 | 0.000 | 0.002 | 0.00 |

**Key findings**

- Every model beats the mean baseline, so all five learn useful signal.
- **Gradient Boosting is the recommended model:** best test RMSE and R², and a **negative** train−test gap (no overfitting). It also refits in about 2 seconds.
- **Random Forest** is very close but has a modest overfitting gap (train R² 0.878 vs test 0.843).
- **k-Nearest Neighbors** looks competitive on the test set but has a **train R² of exactly 1.0** (train RMSE $0) and a 0.159 gap — it memorises the training set, so it is not trusted for production.
- **Linear Regression** is the most explainable model (R² 0.806) and is kept as the transparent challenger.
- **SVR** is the weakest (R² 0.776) and underfits the smoker/BMI interaction with the selected linear kernel.
- Important drivers across models: **smoking status, BMI, the BMI × smoker interaction, age and region**.

**Recommendation:** use **Gradient Boosting** in the demo app, with **Linear Regression** as the transparent alternative when the business needs a fully readable formula.

Full charts and discussion: `notebooks/03_comparison.ipynb`, `results/comparison_table.csv`, `reports/figures/03_*.png`.

## 7. How to run the notebooks

Requirements: Python 3.9+ and the packages in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the notebooks in this order (Restart & Run All, or from the command line):

```bash
# 1. Shared EDA, split, preprocessing and baseline
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_preprocessing.ipynb

# 2. Individual models (any order; they all read the same processed files)
jupyter nbconvert --to notebook --execute --inplace notebooks/02_sokha_chan_linear_regression.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_dara_vong_random_forest.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_bopha_sok_gradient_boosting.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_vireak_lim_k_nearest_neighbors.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_sreypov_meas_support_vector_regression.ipynb

# 3. Comparison, recommendation and saved pipeline
jupyter nbconvert --to notebook --execute --inplace notebooks/03_comparison.ipynb
```

You can also open them with `jupyter notebook` / `jupyter lab` and use **Kernel → Restart & Run All**. Notebooks locate the repository root automatically, so they work from either the repo root or the `notebooks/` folder.

The convenience script `scripts/reproduce.sh` rebuilds the notebooks, executes them, retrains the saved pipeline and regenerates the slides.

## 8. Demo app

The app loads `models/best_model.joblib`, a scikit-learn **Pipeline** containing feature engineering, imputation, one-hot encoding, scaling and the tuned Gradient Boosting model. **It does not retrain the model.**

```bash
streamlit run app/app.py
```

Open <http://localhost:8501>, enter an applicant profile, and the app shows the expected annual claim, a planning range (± one test RMSE) and a short business interpretation.

![Streamlit demo app](slides/figures/app_screenshot.png)

Example shown in the slides: a 39-year-old male non-smoker, BMI 28.5, blood pressure 92, no diabetes, 1 child, southeast region → expected claim about **$7,216**.

If you change the model, rerun `notebooks/03_comparison.ipynb` to regenerate `models/best_model.joblib` and the comparison table.

## 9. Slides

`slides/slides.pdf` contains **14 slides** (16:9) covering the introduction, dataset, EDA, pipeline, the five models, comparison, recommendation, live demo and task breakdown. The IDT logo on the cover is downloaded from the official IDT website; replace it with the official asset provided by the lecturer if required.

## 10. AI-tool declaration

- **OpenCode AI assistant (model: Big Pickle)** was used to help draft and clean code, notebook structure, charts, the Streamlit interface, the README and the slide layout.
- The dataset, business framing and final algorithm choices were reviewed by the team. **Every number in the notebooks, results files and slides was produced by running the code in this repository**, not invented by the assistant.
- Each member must still be able to explain their own notebook line by line during Q&A, as required by the course rules.

## 11. Citations

- Kaggle Medical Cost Personal Datasets: <https://www.kaggle.com/datasets/mirichoi0218/insurance>
- scikit-learn — Linear Regression: <https://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares>
- scikit-learn — Random Forests: <https://scikit-learn.org/stable/modules/ensemble.html#forest>; L. Breiman (2001), *Random Forests*.
- scikit-learn — Gradient Boosting: <https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting>; J. Friedman (2001), *Greedy Function Approximation: A Gradient Boosting Machine*.
- scikit-learn — k-Nearest Neighbors regression: <https://scikit-learn.org/stable/modules/neighbors.html#regression>
- scikit-learn — Support Vector Regression: <https://scikit-learn.org/stable/modules/svm.html#svm-regression>; A. Smola & B. Schölkopf (2004), *A tutorial on support vector regression*.
- IDT — Institute of Digital Technology: <https://www.idt.edu.kh/>

## 12. Limitations and next steps

1. **Small single-snapshot dataset:** 1,340 rows and a 268-row test set; no external, temporal or cross-insurer validation.
2. **Skewed target with expensive outliers:** all models under-estimate the most expensive claims. A log-transformed target, Tweedie/Gamma loss, or a two-stage model (probability of a large claim, then size) could help.
3. **No medical-history features** (diagnoses, procedures, medication) — likely the strongest missing predictors.
4. **No subgroup fairness analysis** by age, sex or region, which is essential before using a pricing model in production.
5. **The dataset may be synthetic or adapted** from a public Kaggle dataset; results should not be treated as a real actuarial model.

With more time: collect more years of claims, add medical-history features, try XGBoost/LightGBM/CatBoost with early stopping and a log target, calibrate prediction intervals, and run a fairness/error analysis by subgroup.

## 13. Before submission — checklist

- [ ] Replace the placeholder team name, member names and GitHub handles in this README, the notebooks and `slides/slides.pdf`.
- [ ] Each member commits **their own** notebook and results file from their own GitHub account (at least 3 commits on different days, meaningful messages).
- [ ] Add every member as a collaborator to the team repository.
- [ ] Confirm all notebooks run with **Restart & Run All** without errors.
- [ ] Confirm `streamlit run app/app.py` works on a clean clone and loads `models/best_model.joblib`.
- [ ] Keep `slides/slides.pdf` in the repository and submit the repository link on the LMS before **18 December 2026**.
