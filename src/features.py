"""Shared feature engineering and preprocessing for the insurance project.

Why a shared module?
--------------------
Every team member must use exactly the same features and the same preprocessing
rules, otherwise the model comparison is not fair.  Keeping the code in one file
means the notebooks, the comparison notebook and the Streamlit app all behave the
same way.

The pipeline built here accepts *raw* applicant rows (the original CSV columns)
and also already-cleaned rows (the files in ``data/processed``).  That makes it
safe to use both in the notebooks and in the demo app.
"""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Project constants
# ---------------------------------------------------------------------------
TARGET = "claim"

# Numeric columns **after** feature engineering
NUMERIC_FEATURES = [
    "age",
    "bmi",
    "bloodpressure",
    "children",
    "bmi_smoker",
    "is_obese",
]

# Categorical columns kept as text until the encoder sees them
CATEGORICAL_FEATURES = ["gender", "diabetic", "smoker", "region"]

ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns that identify a row but must never be used as predictors
ID_COLUMNS = ["index", "PatientID"]


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------
def add_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the two engineered features justified by the EDA.

    ``bmi_smoker``: BMI multiplied by a 1/0 smoker flag.  The EDA shows that BMI
    matters mostly for smokers, so this interaction gives linear models a way to
    learn that pattern.

    ``is_obese``: 1 when BMI >= 30.  Obesity is a clinically meaningful threshold,
    so a tree can split on it directly and a linear model can use it as an
    "above/below the line" term.
    """
    data = frame.copy()

    if "bmi_smoker" not in data.columns:
        smoker_flag = data["smoker"].map({"Yes": 1, "No": 0}).fillna(0)
        data["bmi_smoker"] = data["bmi"] * smoker_flag

    if "is_obese" not in data.columns:
        data["is_obese"] = (data["bmi"] >= 30).astype(int)

    return data


class PrepareFeatures(BaseEstimator, TransformerMixin):
    """Small scikit-learn transformer: drop IDs and add engineered columns.

    It is deliberately defensive: if a column is already present it is left
    alone, so the same object works on raw data and on the processed train/test
    files.
    """

    def fit(self, X, y=None):  # noqa: N803 - sklearn API uses capital X
        return self

    def transform(self, X):  # noqa: N803 - sklearn API uses capital X
        data = pd.DataFrame(X).copy()
        data = data.drop(columns=[c for c in ID_COLUMNS if c in data.columns])
        return add_features(data)


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------
def make_preprocessor() -> ColumnTransformer:
    """Build the shared column transformer.

    * Numeric columns: median imputation (robust to outliers) then scaling.
    * Categorical columns: most-frequent imputation then one-hot encoding.
      ``drop='first'`` avoids redundant dummy columns.

    The transformer is always fitted **inside** the model pipeline, on the
    training fold only.  This prevents data leakage.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def make_pipeline(model) -> Pipeline:
    """Combine feature engineering, preprocessing and a model.

    The returned object is a normal scikit-learn ``Pipeline`` so it can be
    passed to ``GridSearchCV`` and saved with joblib for the demo app.
    """
    return Pipeline(
        steps=[
            ("prepare", PrepareFeatures()),
            ("preprocess", make_preprocessor()),
            ("model", model),
        ]
    )


def feature_names(pipeline: Pipeline) -> list[str]:
    """Return readable names for the columns that reach the model."""
    preprocess = pipeline.named_steps["preprocess"]
    return list(preprocess.get_feature_names_out())
