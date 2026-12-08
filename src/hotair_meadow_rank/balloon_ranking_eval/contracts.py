"""精排评测指标与参考基线误差报告契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvalSampleRecord:
    """单条草坪评测记录：模型预测概率、相关性等级与地形标签。"""

    meadow_id: str
    terrain: str
    calibrated_prob: float
    raw_prob: float
    relevance_label: int
    is_safe: int


@dataclass(frozen=True)
class EvalMetricsReport:
    """精排排序与概率校准离线评测报表。"""

    status_code: str
    sample_count: int
    positive_count: int
    ndcg_at_k: float
    ece_calibrated: float
    ece_uncalibrated: float
    terrain_entropy: float
    diagnostic_notes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "status_code": self.status_code,
            "sample_count": self.sample_count,
            "positive_count": self.positive_count,
            "ndcg_at_k": round(self.ndcg_at_k, 6),
            "ece_calibrated": round(self.ece_calibrated, 6),
            "ece_uncalibrated": round(self.ece_uncalibrated, 6),
            "terrain_entropy": round(self.terrain_entropy, 6),
            "diagnostic_notes": list(self.diagnostic_notes),
        }


@dataclass(frozen=True)
class SoftmaxParityReport:
    """稳定性 Softmax 与高精参考基线之间的数值误差对账报告。"""

    max_abs_error: float
    sum_deviation: float
    passed: bool
    length: int
