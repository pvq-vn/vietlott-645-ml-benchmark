"""Central configuration loader and mathematical constants for Mega 6/45 benchmark."""

from __future__ import annotations

from math import comb, log
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "experiment_config.yaml"

N_NUMBERS: int = 45
K_DRAWN: int = 6
TOTAL_COMBINATIONS: int = comb(N_NUMBERS, K_DRAWN)  # 8,145,060
UNIFORM_PROB: float = K_DRAWN / N_NUMBERS  # 6 / 45 = 2 / 15 ≈ 0.1333333333

# Exact theoretical baselines under Hypergeometric(N=45, K=6, n=6)
THEORETICAL_AVG_HITS_AT_6: float = K_DRAWN * K_DRAWN / N_NUMBERS  # 0.80
THEORETICAL_HIT_RATE_GE_3: float = (
    sum(comb(K_DRAWN, k) * comb(N_NUMBERS - K_DRAWN, K_DRAWN - k) for k in range(3, K_DRAWN + 1))
    / TOTAL_COMBINATIONS
)  # 194,130 / 8,145,060 ≈ 0.0238340786 (2.3834%)

# Exact binary cross-entropy of constant uniform probability p = 6/45
THEORETICAL_UNIFORM_LOG_LOSS: float = -(
    UNIFORM_PROB * log(UNIFORM_PROB) + (1.0 - UNIFORM_PROB) * log(1.0 - UNIFORM_PROB)
)  # ≈ 0.3926737717


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load YAML experiment configuration."""
    path = Path(config_path) if config_path is not None else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a project-relative path against PROJECT_ROOT."""
    p = Path(relative_or_abs)
    return p if p.is_absolute() else PROJECT_ROOT / p
