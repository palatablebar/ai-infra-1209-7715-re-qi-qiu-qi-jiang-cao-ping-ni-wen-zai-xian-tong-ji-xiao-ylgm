"""逆温半开安全窗重排输出契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..terrain_div_mix.contracts import DiversifiedMeadowItem


@dataclass(frozen=True)
class BlockedThermalCandidate:
    """因落入清晨逆温消散半开禁飞窗而被拦截的草坪记录。"""

    meadow_id: str
    terrain: str
    launch_utc: str
    window_id: str
    window_interval: str
    reason_code: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "meadow_id": self.meadow_id,
            "terrain": self.terrain,
            "launch_utc": self.launch_utc,
            "window_id": self.window_id,
            "window_interval": self.window_interval,
            "reason_code": self.reason_code,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class FinalMeadowRankItem:
    """通过逆温窗校验后的草坪终排单条目。"""

    final_rank: int
    meadow_id: str
    name: str
    terrain: str
    wind_sector: str
    launch_utc: str
    calibrated_prob: float
    final_score: float
    margin_to_window_sec: int
    reason_codes: tuple[str, ...] = field(default_factory=tuple)
    relevance_label: int = 0

    @classmethod
    def from_diversified(
        cls,
        rank: int,
        item: DiversifiedMeadowItem,
        final_score: float,
        margin_sec: int,
    ) -> "FinalMeadowRankItem":
        return cls(
            final_rank=rank,
            meadow_id=item.candidate.meadow_id,
            name=item.candidate.name,
            terrain=item.candidate.terrain,
            wind_sector=item.candidate.wind_sector,
            launch_utc=item.candidate.launch_utc,
            calibrated_prob=item.candidate.calibrated_prob,
            final_score=final_score,
            margin_to_window_sec=margin_sec,
            reason_codes=item.reason_codes,
            relevance_label=item.candidate.relevance_label,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "final_rank": self.final_rank,
            "meadow_id": self.meadow_id,
            "name": self.name,
            "terrain": self.terrain,
            "wind_sector": self.wind_sector,
            "launch_utc": self.launch_utc,
            "calibrated_prob": round(self.calibrated_prob, 8),
            "final_score": round(self.final_score, 8),
            "margin_to_window_sec": self.margin_to_window_sec,
            "reason_codes": list(self.reason_codes),
            "relevance_label": self.relevance_label,
        }


@dataclass(frozen=True)
class ThermalRerankResult:
    """逆温窗重排完整产出：放行终排单、被拦截草坪与缓存失效标记。"""

    config_hash: str
    cache_recomputed: bool
    final_items: tuple[FinalMeadowRankItem, ...]
    blocked_items: tuple[BlockedThermalCandidate, ...] = field(default_factory=tuple)
