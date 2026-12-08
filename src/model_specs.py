"""The five team models, their owners and their hyper-parameter grids.

Keeping the specifications here means the member notebooks, the reproducibility
script and the comparison notebook all tune exactly the same search space.
"""

from __future__ import annotations

import copy

from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR


def _specs():
    """Return a fresh specification dictionary (new estimator objects each call)."""
    return {
        "svm": {
            "owner": "Oum Rothana",
            "model_name": "Support Vector Regression (SVR)",
            "slug": "oum_rothana_svm",
            "estimator": TransformedTargetRegressor(
                regressor=SVR(),
                transformer=StandardScaler(),
            ),
            "param_grid": {
                "model__regressor__kernel": ["rbf", "linear"],
                "model__regressor__C": [0.1, 1, 10, 100],
                "model__regressor__epsilon": [0.05, 0.2, 0.5],
                "model__regressor__gamma": ["scale", "auto"],
            },
            "search": "grid",
        },
        "gradient_boosting": {
            "owner": "Rom Somonea",
            "model_name": "Gradient Boosting",
            "slug": "rom_somonea_gradient_boosting",
            "estimator": GradientBoostingRegressor(random_state=42),
            "param_grid": {
                "model__n_estimators": [150, 300],
                "model__learning_rate": [0.03, 0.05, 0.1],
                "model__max_depth": [2, 3, 4],
                "model__subsample": [0.8, 1.0],
            },
            "search": "grid",
        },
        "linear_regression": {
            "owner": "Nouen Linda",
            "model_name": "Linear Regression",
            "slug": "nouen_linda_linear_regression",
            "estimator": LinearRegression(),
            "param_grid": {
                "model__fit_intercept": [True, False],
            },
            "search": "grid",
            # The losing `fit_intercept=False` candidates can emit harmless
            # numerical warnings inside the workers, so keep this tiny search
            # in the main process.
            "n_jobs": 1,
        },
        "knn": {
            "owner": "Sophan Sotheany",
            "model_name": "k-Nearest Neighbors (k-NN)",
            "slug": "sophan_sotheany_knn",
            "estimator": KNeighborsRegressor(),
            "param_grid": {
                "model__n_neighbors": [3, 5, 7, 9, 11, 15, 21],
                "model__weights": ["uniform", "distance"],
                "model__p": [1, 2],
            },
            "search": "grid",
        },
        "random_forest": {
            "owner": "Sok Mony Boramey",
            "model_name": "Random Forest",
            "slug": "sok_mony_boramey_random_forest",
            "estimator": RandomForestRegressor(random_state=42, n_jobs=-1),
            "param_grid": {
                "model__n_estimators": [200, 400],
                "model__max_depth": [None, 12, 20],
                "model__min_samples_leaf": [1, 2, 4],
                "model__max_features": [1.0, "sqrt"],
            },
            "search": "grid",
        },
    }


MODEL_SPECS = _specs()


def get_spec(key: str) -> dict:
    """Return a deep copy so a caller cannot accidentally mutate the shared spec."""
    return copy.deepcopy(MODEL_SPECS[key])
