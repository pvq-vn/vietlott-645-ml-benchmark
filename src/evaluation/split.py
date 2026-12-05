"""Strict chronological Train / Validation / Test splitting for time-series draws."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ChronologicalSplit:
    """Index boundaries for disjoint chronological Train / Validation / Test partitions.

    All splits satisfy:
      0 <= train_start < train_end == val_start < val_end == test_start < test_end == n_total
    and for ML models with lookback `min_history`:
      train_eval_start = min_history < train_end
    so Validation and Test partitions are 100% identical across ALL model families.
    """

    n_total: int
    train_start: int
    train_end: int
    val_start: int
    val_end: int
    test_start: int
    test_end: int
    min_history: int = 100

    @property
    def train_slice(self) -> slice:
        return slice(self.train_start, self.train_end)

    @property
    def train_ml_slice(self) -> slice:
        """Aligned training slice starting after lookback burn-in (`min_history`)."""
        return slice(self.min_history, self.train_end)

    @property
    def val_slice(self) -> slice:
        return slice(self.val_start, self.val_end)

    @property
    def test_slice(self) -> slice:
        return slice(self.test_start, self.test_end)

    @property
    def n_train(self) -> int:
        return self.train_end - self.train_start

    @property
    def n_train_ml(self) -> int:
        return self.train_end - self.min_history

    @property
    def n_val(self) -> int:
        return self.val_end - self.val_start

    @property
    def n_test(self) -> int:
        return self.test_end - self.test_start

    def summary(self, df: pd.DataFrame | None = None) -> dict[str, Any]:
        """Return structured metadata describing the split boundaries and dates."""
        info: dict[str, Any] = {
            "n_total": self.n_total,
            "min_history": self.min_history,
            "train": {
                "start_idx": self.train_start,
                "end_idx": self.train_end,
                "count": self.n_train,
                "ratio": round(self.n_train / self.n_total, 4),
                "ml_start_idx": self.min_history,
                "ml_count": self.n_train_ml,
            },
            "val": {
                "start_idx": self.val_start,
                "end_idx": self.val_end,
                "count": self.n_val,
                "ratio": round(self.n_val / self.n_total, 4),
            },
            "test": {
                "start_idx": self.test_start,
                "end_idx": self.test_end,
                "count": self.n_test,
                "ratio": round(self.n_test / self.n_total, 4),
            },
        }
        if df is not None:
            for name, sl in [
                ("train", self.train_slice),
                ("val", self.val_slice),
                ("test", self.test_slice),
            ]:
                sub = df.iloc[sl]
                info[name]["first_draw_id"] = str(sub["draw_id"].iloc[0])
                info[name]["last_draw_id"] = str(sub["draw_id"].iloc[-1])
                info[name]["first_date"] = str(sub["date"].iloc[0])
                info[name]["last_date"] = str(sub["date"].iloc[-1])
            sub_ml = df.iloc[self.train_ml_slice]
            info["train"]["ml_first_draw_id"] = str(sub_ml["draw_id"].iloc[0])
            info["train"]["ml_first_date"] = str(sub_ml["date"].iloc[0])
        return info


def create_chronological_split(
    n_total: int,
    train_ratio: float = 0.75,
    val_ratio: float = 0.10,
    test_ratio: float = 0.15,
    min_history: int = 100,
    df: pd.DataFrame | None = None,
) -> ChronologicalSplit:
    """Create a strictly chronological, non-overlapping Train/Val/Test split."""
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0, atol=1e-6):
        raise ValueError(
            f"Split ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}"
        )
    if n_total <= min_history + 20:
        raise ValueError(f"Dataset too small ({n_total}) for min_history={min_history}.")

    train_end = int(n_total * train_ratio)
    val_end = int(n_total * (train_ratio + val_ratio))

    if not (min_history < train_end < val_end < n_total):
        raise ValueError(
            f"Invalid split boundaries: min_history={min_history}, "
            f"train_end={train_end}, val_end={val_end}, n_total={n_total}"
        )

    split = ChronologicalSplit(
        n_total=n_total,
        train_start=0,
        train_end=train_end,
        val_start=train_end,
        val_end=val_end,
        test_start=val_end,
        test_end=n_total,
        min_history=min_history,
    )

    # Verify strict temporal ordering if DataFrame is supplied
    if df is not None:
        if len(df) != n_total:
            raise ValueError(f"len(df)={len(df)} != n_total={n_total}")
        dates = pd.to_datetime(df["date"])
        assert dates.iloc[split.train_end - 1] < dates.iloc[split.val_start], (
            "Temporal overlap between Train and Val!"
        )
        assert dates.iloc[split.val_end - 1] < dates.iloc[split.test_start], (
            "Temporal overlap between Val and Test!"
        )

    return split
