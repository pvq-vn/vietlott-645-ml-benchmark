"""Abstract base interface for Mega 6/45 probability estimation models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import numpy as np


class BaseLotteryModel(ABC):
    """Unified interface for all models producing 45-dimensional probability vectors."""

    name: str = "BaseLotteryModel"
    group: str = "Base"

    @abstractmethod
    def get_params(self) -> dict[str, Any]:
        """Return model hyperparameters."""

    @staticmethod
    def _validate_probs(probs: np.ndarray) -> np.ndarray:
        arr = np.asarray(probs, dtype=np.float64)
        if np.any(np.isnan(arr)) or np.any(np.isinf(arr)):
            raise ValueError("Model generated NaN or Inf probabilities.")
        return np.clip(arr, 1e-12, 1.0 - 1e-12)
