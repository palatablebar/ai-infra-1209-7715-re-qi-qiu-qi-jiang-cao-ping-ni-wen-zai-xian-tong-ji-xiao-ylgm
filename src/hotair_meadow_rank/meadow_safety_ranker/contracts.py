"""草坪精排概率校准与分布外拒识数据结构契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..inversion_welford_norm.contracts import NormalizedCandidate

DEFAULT_SCORING_WEIGHTS: dict[str, float] = {
    "lapse_rate_c_per_100m": 0.85,
    "surface_wind_mps": -1.15,
    "shear_index": -1.40,
    "dewpoint_spread_c": 0.65,
    "slope_deg": -0.75,
}

DEFAULT_SCORING_BIAS: float = 0.90


@dataclass(frozen=True)
class ScoredMeadowCandidate:
    """附带校准概率与分布外能量诊断的精排草坪条目。"""

    meadow_id: str
    name: str
    terrain: str
    wind_sector: str
    launch_utc: str
    launch_epoch: int
    raw_logit: float
    scaled_logit: float
    calibrated_prob: float
    free_energy: float
    ood_rejected: bool
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
    relevance_label: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "meadow_id": self.meadow_id,
            "name": self.name,
            "terrain": self.terrain,
            "wind_sector": self.wind_sector,
            "launch_utc": self.launch_utc,
            "launch_epoch": self.launch_epoch,
            "raw_logit": round(self.raw_logit, 8),
            "scaled_logit": round(self.scaled_logit, 8),
            "calibrated_prob": round(self.calibrated_prob, 8),
            "free_energy": round(self.free_energy, 8),
            "ood_rejected": self.ood_rejected,
            "reason_codes": list(self.reason_codes),
            "relevance_label": self.relevance_label,
        }


@dataclass(frozen=True)
class RankScoreBatch:
    """精排打分阶段汇总响应。"""

    config_hash: str
    temperature: float
    ood_energy_threshold: float
    log_partition_value: float
    accepted: tuple[ScoredMeadowCandidate, ...]
    ood_rejected: tuple[ScoredMeadowCandidate, ...]
    cache_recomputed: bool = True
    source_norm_count: int = 0

    @classmethod
    def empty(cls, config_hash: str, temperature: float, threshold: float) -> "RankScoreBatch":
        return cls(
            config_hash=config_hash,
            temperature=temperature,
            ood_energy_threshold=threshold,
            log_partition_value=0.0,
            accepted=(),
            ood_rejected=(),
            cache_recomputed=True,
            source_norm_count=0,
        )


def extract_candidate_id(item: NormalizedCandidate) -> str:
    return item.source.meadow_id
