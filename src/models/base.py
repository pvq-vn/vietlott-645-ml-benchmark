"""Lớp trừu tượng cơ sở (Base Interface) cho toàn bộ các mô hình dự đoán Mega 6/45."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseLotteryModel(ABC):
    """Giao diện chung cho mọi mô hình ước lượng vector xác suất 45 chiều."""

    name: str = "BaseLotteryModel"
    group: str = "Base"

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Trả về dictionary chứa siêu tham số của mô hình."""

    @staticmethod
    def _validate_probs(probs: np.ndarray) -> np.ndarray:
        """Kiểm tra mảng xác suất không chứa NaN/Inf và cắt chặn an toàn trong (0, 1)."""
        prob_array = np.asarray(probs, dtype=np.float64)
        if np.any(np.isnan(prob_array)) or np.any(np.isinf(prob_array)):
            raise ValueError("Model generated NaN or Inf probabilities.")
        return np.clip(prob_array, 1e-12, 1.0 - 1e-12)
