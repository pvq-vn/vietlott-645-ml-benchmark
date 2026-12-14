"""Trình nạp cấu hình trung tâm và các hằng số toán học lý thuyết của Vietlott Mega 6/45."""

from __future__ import annotations

from math import comb, log
from pathlib import Path
from typing import Any

import yaml

# Thư mục gốc của dự án (thư mục cha của thư mục src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment_config.yaml"

# Thông số luật chơi Vietlott Mega 6/45: chọn 6 bóng phân biệt từ 45 bóng (01..45)
N_NUMBERS: int = 45
K_DRAWN: int = 6

# Tổng số tổ hợp có thể xảy ra: C(45, 6) = 8,145,060
TOTAL_COMBINATIONS: int = comb(N_NUMBERS, K_DRAWN)

# Xác suất biên lý thuyết để một quả bóng bất kỳ xuất hiện trong một kỳ quay: 6 / 45 = 2 / 15 ≈ 0.133333
UNIFORM_PROB: float = K_DRAWN / N_NUMBERS

# Kỳ vọng số bóng trùng khi chọn ngẫu nhiên 6 số (theo phân phối siêu bội Hypergeometric(45, 6, 6))
# Công thức: E[Hits@6] = K * K / N = 36 / 45 = 0.80 số/kỳ
THEORETICAL_AVG_HITS_AT_6: float = (K_DRAWN * K_DRAWN) / N_NUMBERS


def _compute_theoretical_hit_rate_ge_3() -> float:
    """Tính xác suất lý thuyết trúng từ 3 số trở lên khi chọn ngẫu nhiên 6 số.

    Theo phân phối siêu bội:
        P(Hits = k) = C(6, k) * C(39, 6 - k) / C(45, 6)
    Ta cộng dồn cho k = 3, 4, 5, 6 để ra 194,130 / 8,145,060 ≈ 0.023834 (2.3834%).
    """
    favorable_combinations = 0
    non_winning_numbers = N_NUMBERS - K_DRAWN
    for matched_count in range(3, K_DRAWN + 1):
        ways_to_match = comb(K_DRAWN, matched_count)
        ways_to_miss = comb(non_winning_numbers, K_DRAWN - matched_count)
        favorable_combinations += ways_to_match * ways_to_miss
    return favorable_combinations / TOTAL_COMBINATIONS


THEORETICAL_HIT_RATE_GE_3: float = _compute_theoretical_hit_rate_ge_3()

# Entropy nhị phân (Binary Cross-Entropy / Log Loss lý thuyết) khi dự đoán đều p = 6/45
# Giá trị chính xác: ≈ 0.3926744672 (xấp xỉ 0.392674)
THEORETICAL_UNIFORM_LOG_LOSS: float = -(
    UNIFORM_PROB * log(UNIFORM_PROB) + (1.0 - UNIFORM_PROB) * log(1.0 - UNIFORM_PROB)
)

# Brier Score lý thuyết khi dự đoán đều p = 6/45: p * (1 - p) = 26 / 225 ≈ 0.115556
THEORETICAL_UNIFORM_BRIER: float = UNIFORM_PROB * (1.0 - UNIFORM_PROB)


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Đọc tệp cấu hình YAML trung tâm của dự án và trả về dạng dictionary."""
    if config_path is not None:
        resolved_config_path = Path(config_path)
    else:
        resolved_config_path = DEFAULT_CONFIG_PATH

    with resolved_config_path.open("r", encoding="utf-8") as config_file:
        return yaml.safe_load(config_file)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Chuyển đường dẫn tương đối trong cấu hình thành đường dẫn tuyệt đối tính từ PROJECT_ROOT."""
    target_path = Path(relative_or_abs)
    if target_path.is_absolute():
        return target_path
    return PROJECT_ROOT / target_path
