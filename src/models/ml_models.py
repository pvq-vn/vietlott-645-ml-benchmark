"""Các mô hình Học máy cổ điển ở Giai đoạn 3 cho bài toán phân loại đa nhãn 45 bóng:
1. Logistic Regression (One-vs-Rest kèm StandardScaler chỉ fit trên tập Train)
2. Random Forest (45 bộ phân loại rừng ngẫu nhiên độc lập - One-vs-Rest)
3. LightGBM (45 bộ phân loại Gradient Boosted Trees độc lập - One-vs-Rest)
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
    """Mô hình Logistic Regression (One-vs-Rest) kèm bước chuẩn hóa StandardScaler.

    StandardScaler được gói bên trong Pipeline của scikit-learn để đảm bảo trung bình
    và độ lệch chuẩn chỉ được tính trên tập Train, tuyệt đối không rò rỉ từ Val/Test.
    """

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
        """Huấn luyện 45 bộ phân loại Logistic Regression trên tập đặc trưng đã chuẩn hóa."""
        start_time = time.perf_counter()
        base_classifier = LogisticRegression(
            C=self.C,
            max_iter=self.max_iter,
            solver="lbfgs",
            random_state=self.seed,
        )
        self.pipeline_ = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("ovr", OneVsRestClassifier(base_classifier, n_jobs=self.n_jobs)),
            ]
        )
        self.pipeline_.fit(X_train, y_train)
        self.fit_time_sec_ = time.perf_counter() - start_time
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán xác suất xuất hiện cho từng quả bóng trong 45 bóng."""
        if self.pipeline_ is None:
            raise RuntimeError("Model must be fitted before predict_proba.")
        predicted_probs = self.pipeline_.predict_proba(X)
        return self._validate_probs(predicted_probs)

    def mean_abs_coefficients(self) -> np.ndarray:
        """Tính trung bình trị tuyệt đối trọng số đặc trưng trên cả 45 bộ phân loại."""
        if self.pipeline_ is None:
            raise RuntimeError("Model must be fitted first.")
        ovr_classifier: OneVsRestClassifier = self.pipeline_.named_steps["ovr"]

        abs_coef_rows: list[np.ndarray] = []
        for estimator in ovr_classifier.estimators_:
            abs_coef_rows.append(np.abs(estimator.coef_.ravel()))
        return np.vstack(abs_coef_rows).mean(axis=0)


class OneVsRestRandomForestModel(BaseLotteryModel):
    """Mô hình Random Forest (One-vs-Rest): huấn luyện 45 rừng cây nhị phân độc lập."""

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

    def _fit_single_ball(
        self,
        X_train: np.ndarray,
        y_ball: np.ndarray,
        ball_index: int,
    ) -> RandomForestClassifier:
        """Huấn luyện 1 rừng Random Forest nhị phân cho một quả bóng cụ thể."""
        classifier = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            random_state=self.seed + ball_index,
            n_jobs=1,
        )
        classifier.fit(X_train, y_ball)
        return classifier

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "OneVsRestRandomForestModel":
        """Huấn luyện song song 45 bộ Random Forest (mỗi quả bóng 1 mô hình)."""
        start_time = time.perf_counter()
        tasks = []
        for ball_index in range(N_NUMBERS):
            tasks.append(delayed(self._fit_single_ball)(X_train, y_train[:, ball_index], ball_index))

        self.estimators_ = Parallel(n_jobs=self.n_jobs)(tasks)
        self.fit_time_sec_ = time.perf_counter() - start_time
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Gộp xác suất lớp dương (bóng xuất hiện = 1) từ 45 rừng cây thành ma trận (N, 45)."""
        if not self.estimators_:
            raise RuntimeError("Model must be fitted before predict_proba.")

        prob_columns: list[np.ndarray] = []
        for estimator in self.estimators_:
            prob_positive_class = estimator.predict_proba(X)[:, 1]
            prob_columns.append(prob_positive_class)

        predicted_probs = np.column_stack(prob_columns)
        return self._validate_probs(predicted_probs)

    def mean_feature_importances(self) -> np.ndarray:
        """Tính mức độ quan trọng trung bình (theo độ giảm Gini) của các đặc trưng trên 45 bóng."""
        if not self.estimators_:
            raise RuntimeError("Model must be fitted first.")

        importance_rows: list[np.ndarray] = []
        for estimator in self.estimators_:
            importance_rows.append(estimator.feature_importances_)
        return np.vstack(importance_rows).mean(axis=0)


class MultiLabelLightGBMModel(BaseLotteryModel):
    """Mô hình LightGBM đa nhãn (One-vs-Rest): 45 bộ phân loại nhị phân chạy song song trên CPU."""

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

    def _fit_single_ball(
        self,
        X_train: np.ndarray,
        y_ball: np.ndarray,
        ball_index: int,
    ) -> LGBMClassifier:
        """Huấn luyện 1 bộ phân loại LightGBM nhị phân cho một quả bóng cụ thể."""
        classifier = LGBMClassifier(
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
            random_state=self.seed + ball_index,
            n_jobs=1,
            verbosity=-1,
        )
        classifier.fit(X_train, y_ball)
        return classifier

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "MultiLabelLightGBMModel":
        """Huấn luyện song song 45 bộ LightGBM trên tập Train."""
        start_time = time.perf_counter()
        tasks = []
        for ball_index in range(N_NUMBERS):
            tasks.append(delayed(self._fit_single_ball)(X_train, y_train[:, ball_index], ball_index))

        self.estimators_ = Parallel(n_jobs=self.n_jobs)(tasks)
        self.fit_time_sec_ = time.perf_counter() - start_time
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Dự đoán xác suất xuất hiện cho cả 45 bóng từ 45 mô hình LightGBM."""
        if not self.estimators_:
            raise RuntimeError("Model must be fitted before predict_proba.")

        prob_columns: list[np.ndarray] = []
        for estimator in self.estimators_:
            prob_positive_class = estimator.predict_proba(X)[:, 1]
            prob_columns.append(prob_positive_class)

        predicted_probs = np.column_stack(prob_columns)
        return self._validate_probs(predicted_probs)

    def mean_feature_importances(self, importance_type: str = "gain") -> np.ndarray:
        """Tính độ quan trọng trung bình (gain hoặc split) của các đặc trưng trên 45 bóng."""
        if not self.estimators_:
            raise RuntimeError("Model must be fitted first.")

        importance_rows: list[np.ndarray] = []
        for estimator in self.estimators_:
            ball_importance = estimator.booster_.feature_importance(
                importance_type=importance_type
            )
            importance_rows.append(ball_importance)
        return np.vstack(importance_rows).mean(axis=0)
