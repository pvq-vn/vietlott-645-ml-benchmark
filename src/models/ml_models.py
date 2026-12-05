"""Phase 3 Machine Learning models for 45-label binary probability estimation:
1. Logistic Regression (One-vs-Rest with Train-only StandardScaler)
2. Random Forest (One-vs-Rest)
3. LightGBM (45 binary gradient-boosted tree classifiers)
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import N_NUMBERS
from src.models.base import BaseLotteryModel


class OneVsRestLogisticModel(BaseLotteryModel):
    """One-vs-Rest Logistic Regression with StandardScaler strictly fitted on Train."""

    name = "Logistic Regression (OvR)"
    group = "Machine Learning"

    def __init__(
        self,
        C: float = 0.01,
        max_iter: int = 1000,
        seed: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.C = float(C)
        self.max_iter = int(max_iter)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.pipeline_: Pipeline | None = None
        self.fit_time_sec_: float = 0.0

    def get_params(self) -> dict[str, Any]:
        return {"C": self.C, "max_iter": self.max_iter, "seed": self.seed}

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "OneVsRestLogisticModel":
        t0 = time.perf_counter()
        base_clf = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            solver="lbfgs",
            random_state=self.seed,
        )
        self.pipeline_ = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("ovr", OneVsRestClassifier(base_clf, n_jobs=self.n_jobs)),
            ]
        )
        self.pipeline_.fit(X_train, y_train)
        self.fit_time_sec_ = time.perf_counter() - t0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.pipeline_ is None:
            raise RuntimeError("Model must be fitted before predict_proba.")
        probs = self.pipeline_.predict_proba(X)
        return self._validate_probs(probs)

    def mean_abs_coefficients(self) -> np.ndarray:
        """Return mean absolute standardized coefficient across all 45 binary classifiers."""
        if self.pipeline_ is None:
            raise RuntimeError("Model must be fitted first.")
        ovr: OneVsRestClassifier = self.pipeline_.named_steps["ovr"]
        coefs = np.vstack([np.abs(est.coef_.ravel()) for est in ovr.estimators_])
        return coefs.mean(axis=0)


class OneVsRestRandomForestModel(BaseLotteryModel):
    """One-vs-Rest Random Forest classifier across all 45 Mega 6/45 binary targets."""

    name = "Random Forest (OvR)"
    group = "Machine Learning"

    def __init__(
        self,
        n_estimators: int = 200,
        max_depth: int | None = 3,
        min_samples_leaf: int = 25,
        max_features: str | float = "sqrt",
        seed: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.min_samples_leaf = int(min_samples_leaf)
        self.max_features = max_features
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.estimators_: list[RandomForestClassifier] = []
        self.fit_time_sec_: float = 0.0

    def get_params(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "max_depth": self.max_depth,
            "min_samples_leaf": self.min_samples_leaf,
            "max_features": self.max_features,
            "seed": self.seed,
        }

    def _fit_single(self, X_train: np.ndarray, y_col: np.ndarray, col_idx: int) -> RandomForestClassifier:
        clf = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.seed + col_idx,
            n_jobs=1,
        )
        clf.fit(X_train, y_col)
        return clf

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "OneVsRestRandomForestModel":
        t0 = time.perf_counter()
        self.estimators_ = Parallel(n_jobs=self.n_jobs)(
            delayed(self._fit_single)(X_train, y_train[:, j], j) for j in range(N_NUMBERS)
        )
        self.fit_time_sec_ = time.perf_counter() - t0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.estimators_:
            raise RuntimeError("Model must be fitted before predict_proba.")
        probs = np.column_stack([est.predict_proba(X)[:, 1] for est in self.estimators_])
        return self._validate_probs(probs)

    def mean_feature_importances(self) -> np.ndarray:
        """Return average Gini feature importance across the 45 Random Forests."""
        if not self.estimators_:
            raise RuntimeError("Model must be fitted first.")
        imps = np.vstack([est.feature_importances_ for est in self.estimators_])
        return imps.mean(axis=0)


class MultiLabelLightGBMModel(BaseLotteryModel):
    """45 independent binary LightGBM classifiers (One-vs-Rest) with parallel training."""

    name = "LightGBM (OvR)"
    group = "Machine Learning"

    def __init__(
        self,
        n_estimators: int = 100,
        learning_rate: float = 0.01,
        num_leaves: int = 7,
        max_depth: int = 3,
        min_child_samples: int = 50,
        reg_lambda: float = 20.0,
        reg_alpha: float = 0.0,
        subsample: float = 0.8,
        colsample_bytree: float = 0.5,
        seed: int = 42,
        n_jobs: int = -1,
    ) -> None:
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.num_leaves = int(num_leaves)
        self.max_depth = int(max_depth)
        self.min_child_samples = int(min_child_samples)
        self.reg_lambda = float(reg_lambda)
        self.reg_alpha = float(reg_alpha)
        self.subsample = float(subsample)
        self.colsample_bytree = float(colsample_bytree)
        self.seed = int(seed)
        self.n_jobs = int(n_jobs)
        self.estimators_: list[LGBMClassifier] = []
        self.fit_time_sec_: float = 0.0

    def get_params(self) -> dict[str, Any]:
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "num_leaves": self.num_leaves,
            "max_depth": self.max_depth,
            "min_child_samples": self.min_child_samples,
            "reg_lambda": self.reg_lambda,
            "reg_alpha": self.reg_alpha,
            "subsample": self.subsample,
            "colsample_bytree": self.colsample_bytree,
            "seed": self.seed,
        }

    def _fit_single(self, X_train: np.ndarray, y_col: np.ndarray, col_idx: int) -> LGBMClassifier:
        clf = LGBMClassifier(
            objective="binary",
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            num_leaves=self.num_leaves,
            max_depth=self.max_depth,
            min_child_samples=self.min_child_samples,
            reg_lambda=self.reg_lambda,
            reg_alpha=self.reg_alpha,
            subsample=self.subsample,
            subsample_freq=1,
            colsample_bytree=self.colsample_bytree,
            random_state=self.seed + col_idx,
            n_jobs=1,
            verbosity=-1,
        )
        clf.fit(X_train, y_col)
        return clf

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "MultiLabelLightGBMModel":
        t0 = time.perf_counter()
        self.estimators_ = Parallel(n_jobs=self.n_jobs)(
            delayed(self._fit_single)(X_train, y_train[:, j], j) for j in range(N_NUMBERS)
        )
        self.fit_time_sec_ = time.perf_counter() - t0
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if not self.estimators_:
            raise RuntimeError("Model must be fitted before predict_proba.")
        probs = np.column_stack([est.predict_proba(X)[:, 1] for est in self.estimators_])
        return self._validate_probs(probs)

    def mean_feature_importances(self, importance_type: str = "gain") -> np.ndarray:
        """Return average LightGBM gain/split feature importance across the 45 classifiers."""
        if not self.estimators_:
            raise RuntimeError("Model must be fitted first.")
        imps = np.vstack(
            [est.booster_.feature_importance(importance_type=importance_type) for est in self.estimators_]
        )
        return imps.mean(axis=0)
