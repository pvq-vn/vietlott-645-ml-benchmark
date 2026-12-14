"""Chia tập dữ liệu tuần tự theo thời gian (Train / Validation / Test) không xáo trộn."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ChronologicalSplit:
    """Lưu trữ các mốc chỉ số chia 3 tập rời nhau theo đúng trình tự thời gian.

    Quy tắc chống rò rỉ dữ liệu:
      0 <= train_start < train_end == val_start < val_end == test_start < test_end == n_total
    Với 100 kỳ khởi động (min_history = 100):
      train_ml_slice = [min_history, train_end) -> 949 kỳ Train sau khởi động
      val_slice      = [val_start, val_end)     -> 140 kỳ Validation
      test_slice     = [test_start, test_end)   -> 210 kỳ Test
    Nhờ đó, mọi họ mô hình (Xác suất, ML, Học sâu, Ensemble) đều chấm điểm trên đúng cùng một tập kỳ.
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
        """Toàn bộ tập Train (gồm cả 100 kỳ khởi động đầu tiên dùng để tích lũy lịch sử)."""
        return slice(self.train_start, self.train_end)

    @property
    def train_ml_slice(self) -> slice:
        """Tập Train đồng nhất dùng để huấn luyện ML/DL và chấm điểm (bỏ 100 kỳ khởi động)."""
        return slice(self.min_history, self.train_end)

    @property
    def val_slice(self) -> slice:
        """Tập Validation dùng để tinh chỉnh siêu tham số và học trọng số/meta-learner Ensemble."""
        return slice(self.val_start, self.val_end)

    @property
    def test_slice(self) -> slice:
        """Tập Test khóa kín, chỉ dùng đánh giá cuối cùng."""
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

    def summary(self, draws_df: pd.DataFrame | None = None) -> dict[str, Any]:
        """Trả về thông tin tóm tắt ranh giới, số lượng kỳ và khoảng ngày của từng tập."""
        split_metadata: dict[str, Any] = {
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

        if draws_df is not None:
            partition_slices = [
                ("train", self.train_slice),
                ("val", self.val_slice),
                ("test", self.test_slice),
            ]
            for partition_name, partition_slice in partition_slices:
                subset_df = draws_df.iloc[partition_slice]
                split_metadata[partition_name]["first_draw_id"] = str(subset_df["draw_id"].iloc[0])
                split_metadata[partition_name]["last_draw_id"] = str(subset_df["draw_id"].iloc[-1])
                split_metadata[partition_name]["first_date"] = str(subset_df["date"].iloc[0])
                split_metadata[partition_name]["last_date"] = str(subset_df["date"].iloc[-1])

            train_ml_df = draws_df.iloc[self.train_ml_slice]
            split_metadata["train"]["ml_first_draw_id"] = str(train_ml_df["draw_id"].iloc[0])
            split_metadata["train"]["ml_first_date"] = str(train_ml_df["date"].iloc[0])

        return split_metadata


def create_chronological_split(
    n_total: int,
    train_ratio: float = 0.75,
    val_ratio: float = 0.10,
    test_ratio: float = 0.15,
    min_history: int = 100,
    df: pd.DataFrame | None = None,
) -> ChronologicalSplit:
    """Tạo bộ mốc chia Train / Validation / Test tuần tự thời gian, không chồng lấn."""
    ratio_sum = train_ratio + val_ratio + test_ratio
    if not np.isclose(ratio_sum, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {ratio_sum}")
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

    # Kiểm tra chắc chắn ngày quay ở tập trước luôn nhỏ hơn hẳn ngày quay ở tập sau
    if df is not None:
        if len(df) != n_total:
            raise ValueError(f"len(df)={len(df)} != n_total={n_total}")
        draw_dates = pd.to_datetime(df["date"])
        assert draw_dates.iloc[split.train_end - 1] < draw_dates.iloc[split.val_start], (
            "Temporal overlap between Train and Val!"
        )
        assert draw_dates.iloc[split.val_end - 1] < draw_dates.iloc[split.test_start], (
            "Temporal overlap between Val and Test!"
        )

    return split
