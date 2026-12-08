"""Reusable experiment helpers: tuning, evaluation, charts and result files.

Each member's notebook calls :func:`tune_and_evaluate`.  This keeps the notebooks
short and easy to read while still doing a proper 5-fold ``GridSearchCV`` (or
``RandomizedSearchCV``) on the shared training set.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV

from .features import ALL_FEATURES, TARGET, feature_names, make_pipeline


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Return RMSE, MAE and R² in a plain dictionary."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"rmse": rmse, "mae": mae, "r2": r2}


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_predicted_vs_actual(y_true, y_pred, path: Path, title: str) -> None:
    """Scatter of predicted versus actual claims with a perfect-prediction line."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    upper = max(float(y_true.max()), float(y_pred.max())) * 1.05

    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    ax.scatter(y_true, y_pred, alpha=0.55, s=22, color="#2a6f97", edgecolor="white", linewidth=0.3)
    ax.plot([0, upper], [0, upper], linestyle="--", color="#c1121f", linewidth=1.5, label="Perfect prediction")
    ax.set_xlim(0, upper)
    ax.set_ylim(0, upper)
    ax.set_xlabel("Actual claim (USD)")
    ax.set_ylabel("Predicted claim (USD)")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_residuals(y_true, y_pred, path: Path, title: str) -> None:
    """Distribution of residuals (actual minus predicted)."""
    residuals = np.asarray(y_true) - np.asarray(y_pred)

    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    sns.histplot(residuals, bins=30, kde=True, color="#457b9d", ax=ax)
    ax.axvline(0, color="#c1121f", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Residual = actual - predicted (USD)")
    ax.set_ylabel("Number of test applicants")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_feature_importance(pipeline, path: Path, title: str, top_n: int = 12) -> bool:
    """Plot coefficients or tree importances when the model provides them.

    Returns ``True`` when a chart was saved and ``False`` when the model has no
    built-in importance (for example an RBF-kernel SVR or k-NN).
    """
    model = pipeline.named_steps["model"]
    names = feature_names(pipeline)

    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_)
        label = "Importance"
    elif hasattr(model, "coef_"):
        values = np.asarray(model.coef_).ravel()
        label = "Coefficient (standardised units)"
    else:
        return False

    if len(values) != len(names):
        return False

    order = np.argsort(np.abs(values))[::-1][:top_n]
    selected_names = [names[i] for i in order]
    selected_values = values[order]

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    colors = ["#2a9d8f" if v >= 0 else "#e76f51" for v in selected_values]
    ax.barh(range(len(selected_values)), selected_values, color=colors)
    ax.set_yticks(range(len(selected_values)))
    ax.set_yticklabels(selected_names, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel(label)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return True


# ---------------------------------------------------------------------------
# Main experiment
# ---------------------------------------------------------------------------
def tune_and_evaluate(
    *,
    model_name: str,
    slug: str,
    estimator,
    param_grid: dict,
    train: pd.DataFrame,
    test: pd.DataFrame,
    results_dir: Path,
    figures_dir: Path,
    search: str = "grid",
    n_iter: int = 30,
    n_jobs: int = -1,
    random_state: int = 42,
):
    """Tune one model with 5-fold CV, evaluate it once on the shared test set.

    Parameters
    ----------
    model_name:
        Human-readable name written to the results file.
    slug:
        File-name friendly name, e.g. ``oum_rothana_svm``.
    estimator:
        An unfitted scikit-learn estimator.
    param_grid:
        Keys must use the pipeline prefix, e.g. ``model__C``.
    train, test:
        The shared processed data frames.
    search:
        ``"grid"`` for GridSearchCV or ``"random"`` for RandomizedSearchCV.
    """
    results_dir = Path(results_dir)
    figures_dir = Path(figures_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    X_train = train[ALL_FEATURES]
    y_train = train[TARGET]
    X_test = test[ALL_FEATURES]
    y_test = test[TARGET]

    pipeline = make_pipeline(estimator)
    cv = KFold(n_splits=5, shuffle=True, random_state=random_state)

    started = time.perf_counter()
    if search == "random":
        searcher = RandomizedSearchCV(
            pipeline,
            param_distributions=param_grid,
            n_iter=n_iter,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=n_jobs,
            random_state=random_state,
            refit=True,
        )
    else:
        searcher = GridSearchCV(
            pipeline,
            param_grid=param_grid,
            cv=cv,
            scoring="neg_root_mean_squared_error",
            n_jobs=n_jobs,
            refit=True,
        )

    # A few candidate settings (for example `fit_intercept=False` in Linear
    # Regression) can produce harmless numerical overflow warnings on some
    # folds.  They are not the chosen settings, so we keep the notebook output
    # clean by ignoring only those runtime warnings during the search.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=RuntimeWarning)
        searcher.fit(X_train, y_train)
    elapsed = time.perf_counter() - started

    best_pipeline = searcher.best_estimator_
    train_pred = best_pipeline.predict(X_train)
    test_pred = best_pipeline.predict(X_test)

    train_metrics = regression_metrics(y_train, train_pred)
    test_metrics = regression_metrics(y_test, test_pred)

    row = {
        "model": model_name,
        "slug": slug,
        "best_params": json.dumps(searcher.best_params_, sort_keys=True),
        "cv_rmse": round(-float(searcher.best_score_), 2),
        "train_rmse": round(train_metrics["rmse"], 2),
        "train_mae": round(train_metrics["mae"], 2),
        "train_r2": round(train_metrics["r2"], 3),
        "test_rmse": round(test_metrics["rmse"], 2),
        "test_mae": round(test_metrics["mae"], 2),
        "test_r2": round(test_metrics["r2"], 3),
        "train_test_r2_gap": round(train_metrics["r2"] - test_metrics["r2"], 3),
        "train_time_seconds": round(elapsed, 2),
    }

    pd.DataFrame([row]).to_csv(results_dir / f"{slug}.csv", index=False)
    pd.DataFrame(
        {
            "y_true": np.asarray(y_test),
            "y_pred": test_pred,
            "residual": np.asarray(y_test) - test_pred,
        }
    ).to_csv(results_dir / f"pred_{slug}.csv", index=False)

    plot_predicted_vs_actual(
        y_test,
        test_pred,
        figures_dir / f"02_{slug}_predicted_vs_actual.png",
        f"{model_name}: predicted vs actual claims",
    )
    plot_residuals(
        y_test,
        test_pred,
        figures_dir / f"02_{slug}_residuals.png",
        f"{model_name}: test residuals",
    )
    plot_feature_importance(
        best_pipeline,
        figures_dir / f"02_{slug}_feature_importance.png",
        f"{model_name}: most important features",
    )

    return {
        "search": searcher,
        "best_pipeline": best_pipeline,
        "best_params": searcher.best_params_,
        "cv_rmse": -float(searcher.best_score_),
        "train_metrics": train_metrics,
        "test_metrics": test_metrics,
        "row": row,
        "train_pred": train_pred,
        "test_pred": test_pred,
        "elapsed_seconds": elapsed,
    }
