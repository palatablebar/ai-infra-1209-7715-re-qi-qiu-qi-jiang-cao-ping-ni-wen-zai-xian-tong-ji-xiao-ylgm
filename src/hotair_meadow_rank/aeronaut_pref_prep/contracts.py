"""飞行员偏好上下文与起降草坪观测输入契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

FEATURE_KEYS: tuple[str, ...] = (
    "lapse_rate_c_per_100m",
    "surface_wind_mps",
    "shear_index",
    "dewpoint_spread_c",
    "slope_deg",
)

KNOTS_TO_MPS: float = 0.514444
VALID_TERRAINS: frozenset[str] = frozenset({"valley", "ridge", "terrace", "basin"})
VALID_WIND_SECTORS: frozenset[str] = frozenset({"N", "NE", "E", "SE", "S", "SW", "W", "NW"})
NUMERIC_SENTINELS: frozenset[str] = frozenset({"", "N/A", "NA", "NULL", "NONE", "-", "未知", "NAN"})


@dataclass(frozen=True)
class DispatchContext:
    """单次起飞签派请求的载荷与偏好上下文。"""

    request_id: str
    pilot_id: str
    basket_load_kg: float
    preferred_terrains: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "pilot_id": self.pilot_id,
            "basket_load_kg": self.basket_load_kg,
            "preferred_terrains": list(self.preferred_terrains),
        }


@dataclass(frozen=True)
class MeadowRawCandidate:
    """原始草坪候选输入结构。"""

    raw_payload: dict[str, Any]


@dataclass(frozen=True)
class PreparedCandidate:
    """单位统一且通过基础格式校验的草坪特征记录。"""

    meadow_id: str
    name: str
    terrain: str
    wind_sector: str
    launch_utc_norm: str
    launch_epoch: int
    features: dict[str, float]
    preference_bonus: float
    load_penalty: float
    relevance_label: int
    unit_converted: bool = False

    def feature_vector(self) -> tuple[float, ...]:
        return tuple(self.features[k] for k in FEATURE_KEYS)


@dataclass(frozen=True)
class RejectedRawCandidate:
    """前置清洗拦截的退化草坪记录及原因码。"""

    meadow_id: str
    reason_code: str
    detail: str


@dataclass(frozen=True)
class PrepBatchResult:
    """预处理输出集合：有效草坪列表与被拦截退化列表。"""

    context: DispatchContext
    prepared: tuple[PreparedCandidate, ...]
    rejected: tuple[RejectedRawCandidate, ...] = field(default_factory=tuple)
