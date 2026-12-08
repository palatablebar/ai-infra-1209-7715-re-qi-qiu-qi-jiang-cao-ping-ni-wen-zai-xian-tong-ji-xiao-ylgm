"""地形配额分配与滑动窗口打散重排契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..meadow_safety_ranker.contracts import ScoredMeadowCandidate


@dataclass(frozen=True)
class TerrainQuotaAllocation:
    """最大余额法计算出的各地形槽位分配结果。"""

    total_slots: int
    quotas_by_terrain: dict[str, int]
    remainders: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_slots": self.total_slots,
            "quotas_by_terrain": dict(self.quotas_by_terrain),
            "remainders": {k: round(v, 6) for k, v in self.remainders.items()},
        }


@dataclass(frozen=True)
class DiversifiedMeadowItem:
    """经过地形配额与滑动窗口打散重排后的草坪候选条目。"""

    slot_index: int
    candidate: ScoredMeadowCandidate
    diversity_adjusted_score: float
    shuffled_by_window: bool
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "slot_index": self.slot_index,
            "meadow_id": self.candidate.meadow_id,
            "name": self.candidate.name,
            "terrain": self.candidate.terrain,
            "wind_sector": self.candidate.wind_sector,
            "launch_utc": self.candidate.launch_utc,
            "calibrated_prob": round(self.candidate.calibrated_prob, 8),
            "diversity_adjusted_score": round(self.diversity_adjusted_score, 8),
            "shuffled_by_window": self.shuffled_by_window,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class DiversifiedPlan:
    """地形打散阶段输出方案。"""

    config_hash: str
    quota_allocation: TerrainQuotaAllocation
    ranked_items: tuple[DiversifiedMeadowItem, ...]
    deferred_items: tuple[ScoredMeadowCandidate, ...] = field(default_factory=tuple)
    shuffle_count: int = 0
