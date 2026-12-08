"""逆温特征 Welford 统计量与归一化输出契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..aeronaut_pref_prep.contracts import FEATURE_KEYS, PreparedCandidate

DEFAULT_WELFORD_EPS: float = 1e-8


@dataclass(frozen=True)
class WelfordFeatureStats:
    """单维气象特征的 Welford 在线累计统计量。"""

    feature_name: str
    count: int
    mean: float
    m2: float

    @property
    def variance(self) -> float:
        if self.count <= 0:
            return 0.0
        return max(0.0, self.m2 / float(self.count))

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_name": self.feature_name,
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "variance": self.variance,
        }


@dataclass(frozen=True)
class NormalizedCandidate:
    """经过锁定统计量标准化后的草坪候选特征帧。"""

    source: PreparedCandidate
    normalized_features: dict[str, float]
    zero_var_clamped_keys: tuple[str, ...] = field(default_factory=tuple)

    def normalized_vector(self) -> tuple[float, ...]:
        return tuple(self.normalized_features[k] for k in FEATURE_KEYS)


@dataclass(frozen=True)
class NormBatchResult:
    """特征归一化批处理结果（含锁定统计量与告警码）。"""

    items: tuple[NormalizedCandidate, ...]
    stats_snapshot: dict[str, WelfordFeatureStats]
    eps_used: float
    diagnostic_codes: tuple[str, ...] = field(default_factory=tuple)
