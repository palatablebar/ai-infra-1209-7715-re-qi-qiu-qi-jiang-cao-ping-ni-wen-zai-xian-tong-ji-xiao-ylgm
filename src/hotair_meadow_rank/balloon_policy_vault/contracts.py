"""热气球草坪精排策略与逆温窗口版本契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

DOWNSTREAM_DEPENDENT_MODULES: tuple[str, ...] = (
    "meadow_safety_ranker",
    "thermal_break_rerank",
    "meadow_rank_journal",
)

ALLOWED_TERRAINS: tuple[str, ...] = ("valley", "ridge", "terrace", "basin")


class PolicyValidationError(ValueError):
    """当策略配额、逆温窗口或校准参数不合法时抛出。"""


def parse_utc_epoch(iso_timestamp: str) -> int:
    """将 ISO-8601 时间字符串统一解析为 UTC 整数秒时间戳。"""
    raw = str(iso_timestamp).strip()
    if not raw:
        raise PolicyValidationError("时间戳不能为空")
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise PolicyValidationError(f"非法 ISO 时间戳: {iso_timestamp}") from exc
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


@dataclass(frozen=True)
class InversionWindowRule:
    """半开区间 [start_utc, end_utc) 逆温消散禁飞窗定义。"""

    window_id: str
    terrain: str
    start_utc: str
    end_utc: str
    reason: str

    def __post_init__(self) -> None:
        if self.terrain not in ALLOWED_TERRAINS:
            raise PolicyValidationError(f"逆温窗包含未知地形: {self.terrain}")
        start_ts = parse_utc_epoch(self.start_utc)
        end_ts = parse_utc_epoch(self.end_utc)
        if end_ts <= start_ts:
            raise PolicyValidationError(
                f"逆温窗 {self.window_id} 结束时间必须晚于开始时间: [{self.start_utc}, {self.end_utc})"
            )

    @property
    def start_epoch(self) -> int:
        return parse_utc_epoch(self.start_utc)

    @property
    def end_epoch(self) -> int:
        return parse_utc_epoch(self.end_utc)

    def to_dict(self) -> dict[str, str]:
        return {
            "window_id": self.window_id,
            "terrain": self.terrain,
            "start_utc": self.start_utc,
            "end_utc": self.end_utc,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class MeadowPolicyConfig:
    """热气球草坪精排、地形打散与逆温窗统一策略配置。"""

    policy_id: str
    version: int
    temperature: float
    ood_energy_threshold: float
    max_consecutive_terrain: int
    sliding_window_size: int
    target_slots: int
    terrain_quotas: dict[str, float]
    wind_sector_cap: int
    inversion_clearance_windows: tuple[InversionWindowRule, ...] = field(default_factory=tuple)
    welford_eps: float = 1e-8

    def to_dict(self) -> dict[str, Any]:
        return {
            "policy_id": self.policy_id,
            "version": self.version,
            "temperature": self.temperature,
            "ood_energy_threshold": self.ood_energy_threshold,
            "max_consecutive_terrain": self.max_consecutive_terrain,
            "sliding_window_size": self.sliding_window_size,
            "target_slots": self.target_slots,
            "terrain_quotas": dict(sorted(self.terrain_quotas.items())),
            "wind_sector_cap": self.wind_sector_cap,
            "inversion_clearance_windows": [w.to_dict() for w in self.inversion_clearance_windows],
            "welford_eps": self.welford_eps,
        }


@dataclass(frozen=True)
class PolicySnapshot:
    """持久化后的带配置指纹策略快照。"""

    policy: MeadowPolicyConfig
    config_hash: str
    updated_at: str
    invalidated_modules: tuple[str, ...] = field(default_factory=tuple)
