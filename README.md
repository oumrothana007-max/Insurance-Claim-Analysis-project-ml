# Health Insurance Claim Amount Prediction

**Team:** ROM Somonea IDTB110383, OUM Rothana IDTB110146, SOK Monyboramey IDTB110001, Sophan Sotheany IDTB110337, NOEUN Linda IDTB110168.\
**Subject:** Fundamentals of Machine Learning  
**Lecturer:** Mr. HIM Soklong  
**Project type:** regression on a shared tabular dataset  
**Due:** 18 December 2026

---

## 1. Business question

> **For a new health-insurance applicant, how much should the insurer expect to pay in claims next year, so the underwriting team can set a fair premium and reserve enough money?**

* **Who uses the answer:** the underwriting / pricing team and the finance team of a health insurer.
* **Decision it supports:** set the quoted premium, decide who needs extra medical checks, and plan claim reserves.
* **Problem type:** **regression**, because `claim` is a continuous dollar amount.
* **Main metric: RMSE (root mean squared error, USD, lower is better).** A few large under-estimates are much more expensive for an insurer than many small errors, and RMSE punishes large errors more strongly than MAE. We also report **MAE** (the typical dollar error, easier for a manager to read) and **R²** (the share of claim variation explained).
* **Baseline:** predict the training mean for every applicant. Its test RMSE is **$12,830.81** and R² is about 0. Every model must beat it.

---

## 2. Dataset

| Item | Detail |
|---|---|
| Source | Course-provided `insurance.csv`, adapted from the public ** Insurance Claim Analysis: Demographic and Health** on Kaggle |
| Link | <https://www.kaggle.com/datasets/thedevastator/insurance-claim-analysis-demographic-and-health> |
| Rows | **1,340 applicants** (1,072 train / 268 test) |
| Input features | `age`, `gender`, `bmi`, `bloodpressure`, `diabetic`, `children`, `smoker`, `region` (8 features) |
| Target | `claim` - annual claim amount in USD |
| Personal data | None used. `index` and `PatientID` are dropped before modelling |
| Missing values | `age`: 5 rows (0.37%); `region`: 3 rows (0.22%); no other missing values |

The file adds `bloodpressure` and `diabetic` to the familiar Medical Cost dataset and renames the target to `claim`. It is used as a course project dataset; it is **not** a production actuarial dataset.

### EDA highlights (full analysis in `notebooks/01_eda_preprocessing.ipynb`)

- No duplicate rows; only 8 missing cells in the whole dataset (`age` 5, `region` 3).
- `claim` is right-skewed: mean $13,252.75 vs median $9,369.62; the top 10% of applicants account for about **32%** of all claim dollars.
- **Smoking is the strongest single driver:** average claim $32,050 for smokers vs $8,421 for non-smokers (about **3.8x**).
- BMI matters mostly for smokers: above BMI 40, smokers claim about **5.6x** more than non-smokers. This justifies the engineered `bmi_smoker` and `is_obese` features.
- Blood pressure has a threshold-like effect; `age`, `diabetic` and `children` are weak predictors.
- The 80/20 split is made **before** imputation/encoding/scaling, and every transformer is fitted on training data only (no leakage).

![Target distribution](slides/figures/01_02_target_distribution.png)
![Smoker and claim](slides/figures/01_03_smoker_claim.png)
![BMI and smoker interaction](slides/figures/01_05_bmi_smoker_interaction.png)

---

## 3. Repository structure

This repository follows the required Final Project layout (`team-name-project/` in the
instructions, `Insurance-Claim-Analysis-project-ml/` on GitHub):

```
Insurance-Claim-Analysis-project-ml/
│
├── README.md                       Project overview, business problem, dataset description, project structure, how to run, and team member information.  
├── requirements.txt                List of required Python libraries and dependencies.
├── data/
│   ├── raw/
│   │   └── insurance.csv           Original insurance dataset.       
│   └── processed/
│       ├── train.csv               Shared training dataset (1,072 rows).   
│       └── test.csv                Shared testing dataset (268 rows).         
├── notebooks/
│   ├── 01_eda_preprocessing.ipynb     Shared exploratory data analysis (EDA), data cleaning, preprocessing, train-test splitting, and baseline model.  
│   ├── 02_oum_rothana_svm.ipynb       Individual Support Vector Machine (SVM) model.  
│   ├── 02_rom_somonea_gradient_boosting.ipynb        Individual Gradient Boosting model.  
│   ├── 02_nouen_linda_linear_regression.ipynb        Individual Linear Regression model.  
│   ├── 02_sophan_sotheany_knn.ipynb                  Individual K-Nearest Neighbors (KNN) model.   
│   ├── 02_sok_monyboramey_random_forest.ipynb        Individual Random Forest model.   
│   └── 03_comparison.ipynb                           Shared model comparison, performance evaluation, best model recommendation, and pipeline saving.
├── results/
│   ├── baseline.csv                                    Baseline model evaluation results.  
│   ├── comparison_table.csv                            Performance comparison of all machine learning models.   
│   ├── nouen_linda_linear_regression.csv               Linear Regression evaluation results.   
│   ├── oum_rothana_svm.csv                             SVM evaluation results.  
│   ├── rom_somonea_gradient_boosting.csv               Gradient Boosting evaluation results.   
│   ├── sophan_sotheany_knn.csv                         KNN evaluation results.   
│   ├── sok_monyboramey_random_forest.csv               Random Forest evaluation results.   
│   ├── pred_baseline.csv                               Baseline model predictions.  
│   ├── pred_nouen_linda_linear_regression.csv          Linear Regression predictions.  
│   ├── pred_oum_rothana_svm.csv                        SVM predictions.  
│   ├── pred_rom_somonea_gradient_boosting.csv          Gradient Boosting predictions.  
│   ├── pred_sophan_sotheany_knn.csv                    KNN predictions.  
│   └── pred_sok_monyboramey_random_forest.csv          Random Forest predictions.      
├── models/
│   │
│   ├── best_model.joblib
│   ├── best_model_info.json
│   ├── nouen_linda_linear_regression.ipynb
│   ├── oum_rothana_svm.joblib
│   ├── rom_somonea_gradient_boosting.joblib
│   ├── sok_monyboramey_random_forest.joblib
│   └── sophan_sotheany_knn.joblib
├── app/
│   └── app.py         Streamlit application for demonstrating the selected model and generating predictions.             
└── slides/
    ├── Insurance Claim Prediction.pdf         Project presentation slides.  
    └── figures/
        ├── 01_01_missing_values.png
        ├── 01_02_target_distribution.png
        ├── 01_03_smoker_claim.png
        ├── 01_04_correlation_heatmap.png
        ├── 01_05_bmi_smoker_interaction.png
        ├── 01_06_bloodpressure_claim.png
        │   Relationship between blood pressure and insurance claims.
        ├── 02_nouen_linda_linear_regression_*.png
        ├── 02_oum_rothana_svm_*.png
        ├── 02_rom_somonea_gradient_boosting_*.png
        ├── 02_sophan_sotheany_knn_*.png
        ├── 02_sok_monyboramey_random_forest_*.png
        └── ... (other model visualizations)
```

## 4. Shared preprocessing (Part A)

All members use exactly `data/processed/train.csv` and `data/processed/test.csv`. The shared feature definitions and the `add_features` function live in `01_eda_preprocessing.ipynb`; every model notebook builds the same scikit-learn `Pipeline` inline, so the project needs no separate helper module.

1. **Split first:** 80/20 hold-out with `random_state=42`, created **before** any transformer is fitted.
2. **Missing values:** median imputation for `age`, most-frequent (mode) imputation for `region` - both fitted on the training rows only.
3. **Encoding:** one-hot encoding with `drop='first'` for `gender`, `diabetic`, `smoker`, `region`.
4. **Scaling:** `StandardScaler` on the numeric features, fitted inside the pipeline on each training fold.
5. **New features:**
   * `bmi_smoker = bmi x smoker_flag` - captures the strong interaction visible in the EDA (high BMI is much riskier for smokers).
   * `is_obese = 1 if BMI >= 30` - a clinically meaningful threshold.
6. **Baseline:** `DummyRegressor(strategy='mean')`; test RMSE **$12,830.81**, R² about 0.

The saved demo pipeline repeats the same logic from raw input, so the app can accept the original columns and does not retrain anything.

---

## 5. Member table

| Name | GitHub username | Algorithm | Notebook | Shared tasks |
|---|---|---|---|---|
| Rom Somonea | [`@Somonea26`](https://github.com/Somonea26) | Gradient Boosting | `02_rom_somonea_gradient_boosting.ipynb` | Slides, introduction, EDA and Analysis(Data Preprocessing), task breakdown|
| Oum Rothana | [`@oumrothana007-max`](https://github.com/oumrothana007-max) | Support Vector Regression | `02_oum_rothana_svm.ipynb` | EDA and Analysis, comparison review |
| Nouen Linda | [`@Linda364`](https://github.com/Linda364) | Linear Regression | `02_nouen_linda_linear_regression.ipynb` | README, results summary, business interpretation |
| Sophan Sotheany | [`@Theany12`](https://github.com/Theany12) | k-Nearest Neighbors | `02_sophan_sotheany_knn.ipynb` | Comparison notebook, trade-offs  |
| Sok Mony Boramey | [`@moyboramey`](https://github.com/moyboramey) | Random Forest | `02_sok_monyboramey_random_forest.ipynb` | Streamlit demo app, app testing, Project pipeline and technology |

---

## 6. Results summary

All models were tuned with `GridSearchCV(cv=5, scoring='neg_root_mean_squared_error')` on the shared training set. The test set was used once, for the final evaluation only.

| Rank | Model | CV RMSE | Test RMSE | Test MAE | Test R² | Train R² | Train-Test R² gap | Train time (s) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | **Gradient Boosting** | $5,350 | $4,975 | $3,762 | 0.849 | 0.823 | -0.026 | 4.61 |
| 2 | Random Forest | $5,308 | $5,095 | $3,747 | 0.842 | 0.902 | +0.060 | 11.08 |
| 3 | Support Vector Regression (SVR) | $5,362 | $5,092 | $3,642 | 0.842 | 0.824 | -0.018 | 6.28 |
| 4 | k-Nearest Neighbors (k-NN) | $5,647 | $5,135 | $3,816 | 0.840 | 1.000 | +0.160 | 1.44 |
| 5 | Linear Regression | $5,767 | $5,652 | $4,213 | 0.806 | 0.771 | -0.035 | 0.08 |
| — | Dummy (mean baseline) | $12,831 | $12,831 | $9,553 | -0.002 | 0.000 | +0.002 | 0.00 |

### Key findings

* Every model beats the mean baseline by a large margin, so all five members found useful signal.
* **Gradient Boosting is the recommended model** because it has the highest **test R²** (0.849) and the lowest **test RMSE** ($4,975) on the held-out test set.
* **Random Forest** has the lowest cross-validation RMSE ($5,308), so it is a very close alternative. The difference is small, and the comparison notebook discusses this honestly.
* **Gradient Boosting** also shows a negative train-test R² gap (-0.026), which means it does not overfit.
* **Random Forest** has a modest overfitting gap (train R² 0.902 vs test R² 0.842).
* **k-NN** reaches train R² 1.000 but test R² 0.840; the gap of +0.160 shows it memorises the training rows.
* **Linear Regression** is the most explainable model (test R² 0.806) and is the transparent challenger.
* Important drivers across models: **smoking status, BMI, the BMI x smoker interaction, blood pressure and region**.

The recommended pipeline is saved in `models/best_model.joblib`; the demo app loads it directly.

---

## 7. How to run the notebooks

Requirements: Python 3.9+ and the packages in `requirements.txt`.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the notebooks in this order (each one uses **Restart & Run All**):

```bash
# 1. Shared EDA, split, preprocessing and baseline
jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_preprocessing.ipynb

# 2. Individual models (any order after step 1)
jupyter nbconvert --to notebook --execute --inplace notebooks/02_nouen_linda_linear_regression.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_sok_monyboramey_random_forest.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_rom_somonea_gradient_boosting.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_sophan_sotheany_knn.ipynb
jupyter nbconvert --to notebook --execute --inplace notebooks/02_oum_rothana_svm.ipynb

# 3. Comparison, recommendation and saved pipeline
jupyter nbconvert --to notebook --execute --inplace notebooks/03_comparison.ipynb
```

You can also open them with `jupyter notebook` / `jupyter lab` and use **Kernel -> Restart & Run All**. The notebooks find the repository root automatically, so they work from either the repo root or the `notebooks/` folder.

### Full reproduction from raw data

Run these commands from the repository root to rebuild `data/processed/*`, `results/*`, `models/*` and the charts in `slides/figures/`:

```bash
# 1. Shared EDA, split, preprocessing and baseline
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/01_eda_preprocessing.ipynb

# 2. All five member models
for notebook in notebooks/02_*.ipynb; do
  python -m jupyter nbconvert --to notebook --execute --inplace "$notebook"
done

# 3. Comparison, recommendation and saved best pipeline
python -m jupyter nbconvert --to notebook --execute --inplace notebooks/03_comparison.ipynb
```

`README.md` and `slides/slides.pdf` are committed deliverables and do not need to be regenerated.

---

## 8. Demo app

The app adds the engineered `bmi_smoker` and `is_obese` fields from the user input, then loads `models/best_model.joblib`, a scikit-learn **Pipeline** containing imputation, one-hot encoding, scaling and the tuned **Gradient Boosting** model. **It does not retrain the model.**

```bash
streamlit run app/app.py
```

Open <http://localhost:8501>, enter an applicant profile, and the app shows the expected annual claim, a planning range (+/- one test RMSE) and a short business interpretation.

![Streamlit demo app](slides/figures/App.jpg)

Example: a 39-year-old male non-smoker, BMI 28.5, blood pressure 92, no diabetes, 1 child, southeast region -> expected claim about **$7,149** with the recommended Gradient Boosting model.

If you change the model, rerun `notebooks/03_comparison.ipynb` to regenerate `models/best_model.joblib` and the comparison table.

---

## 9. Slides

`slides/slides.pdf` contains the presentation deck: business problem, dataset, EDA, pipeline, the five models, comparison, recommendation, demo and task breakdown. The cover uses the IDT logo, the subject, the lecturer and all team member names.

---

## 10. AI-tool declaration

* **OpenCode AI assistant (model: Big Pickle)** was used to help draft and clean code, notebook structure, charts, the Streamlit interface, the README and the slide layout.
* The dataset, business framing and final algorithm choices were reviewed by the team. **Every number in the notebooks, results files and slides was produced by running the code in this repository**, not invented by the assistant.
* Each member must still read and be able to explain their own notebook line by line during Q&A, as required by the course rules.

---

## 11. Citations

* Kaggle Insurance Claim Analysis: Demographic and Health: <https://www.kaggle.com/datasets/thedevastator/insurance-claim-analysis-demographic-and-health>
* scikit-learn - Linear Regression: <https://scikit-learn.org/stable/modules/linear_model.html#ordinary-least-squares>
* scikit-learn - Random Forests: <https://scikit-learn.org/stable/modules/ensemble.html#forest>; L. Breiman (2001), *Random Forests*.
* scikit-learn - Gradient Boosting: <https://scikit-learn.org/stable/modules/ensemble.html#gradient-boosting>; J. Friedman (2001), *Greedy Function Approximation: A Gradient Boosting Machine*.
* scikit-learn - k-Nearest Neighbors regression: <https://scikit-learn.org/stable/modules/neighbors.html#regression>
* scikit-learn - Support Vector Regression: <https://scikit-learn.org/stable/modules/svm.html#svm-regression>; A. Smola and B. Schoelkopf (2004), *A tutorial on support vector regression*.
* IDT - Institute of Digital Technology: <https://www.idt.edu.kh/>

---

## 12. Limitations and next steps

1. **Small single-snapshot dataset:** 1,340 rows and a 268-row test set; no external, temporal or cross-insurer validation.
2. **Missing information:** No medical-history features, so the model cannot see an applicant's full health.
3. **Expensive claims:** Very high claims are under-estimated, so the model is least reliable where the cost is highest.
4. **Data source:** The data may be synthetic or adapted from a public Kaggle dataset. Results should not be treated as a real actuarial model.

With more time: collect more years of claims, add medical-history features, try XGBoost/LightGBM/CatBoost with early stopping and a log target, calibrate prediction intervals, and run a fairness/error analysis by subgroup.

---

## 13. Before submission - checklist

- [x] Confirm every GitHub username in the member table matches the account used for that member's commits.
- [x] Each member commits **their own** notebook and results file from their own GitHub account (at least 3 commits on different days, meaningful messages).
- [x] Add every member as a collaborator to the team repository.
- [x] Confirm all notebooks run with **Restart & Run All** without errors.
- [x] Confirm `streamlit run app/app.py` works on a clean clone and loads `models/best_model.joblib`.
- [x] Keep `slides/Insurance Claim Prediction.pdf` in the repository and submit the repository link on the LMS before **18 December 2026**.
