"""飞行载荷偏好构建、气象单位换算及退化哨兵拦截服务。"""

from __future__ import annotations

import math
from datetime import datetime, timezone
from typing import Any

from .contracts import (
    FEATURE_KEYS,
    KNOTS_TO_MPS,
    NUMERIC_SENTINELS,
    VALID_TERRAINS,
    VALID_WIND_SECTORS,
    DispatchContext,
    PrepBatchResult,
    PreparedCandidate,
    RejectedRawCandidate,
)


class AeronautPrefPrepService:
    """将异构草坪观测载荷清洗、换算单位并映射为统一特征向量。"""

    @staticmethod
    def parse_numeric(value: Any, field_name: str) -> float:
        if value is None or isinstance(value, bool):
            raise ValueError(f"字段 {field_name} 为空或布尔类型")
        if isinstance(value, (int, float)):
            num = float(value)
            if not math.isfinite(num) or num <= -900.0:
                raise ValueError(f"字段 {field_name} 命中无效数值哨兵: {value}")
            return num
        text = str(value).strip()
        if text.upper() in NUMERIC_SENTINELS:
            raise ValueError(f"字段 {field_name} 命中空值哨兵: {value}")
        cleaned = text.replace(",", "")
        try:
            num = float(cleaned)
        except ValueError as exc:
            raise ValueError(f"字段 {field_name} 无法解析为浮点数: {value}") from exc
        if not math.isfinite(num) or num <= -900.0:
            raise ValueError(f"字段 {field_name} 命中无效数值哨兵: {value}")
        return num

    @staticmethod
    def normalize_utc_timestamp(raw_ts: Any) -> tuple[str, int]:
        text = str(raw_ts or "").strip()
        if not text:
            raise ValueError("launch_utc 不能为空")
        iso = text[:-1] + "+00:00" if text.endswith("Z") else text
        try:
            dt = datetime.fromisoformat(iso)
        except ValueError as exc:
            raise ValueError(f"launch_utc 非法 ISO 时间格式: {text}") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        utc_dt = dt.astimezone(timezone.utc)
        return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ"), int(utc_dt.timestamp())

    def parse_context(self, payload: dict[str, Any]) -> DispatchContext:
        request_id = str(payload.get("request_id", "dispatch-req-default")).strip() or "dispatch-req-default"
        pilot_id = str(payload.get("pilot_id", "PILOT-ANON")).strip() or "PILOT-ANON"
        raw_load = payload.get("basket_load_kg", 380.0)
        basket_load = self.parse_numeric(raw_load, "basket_load_kg")
        if basket_load <= 0.0 or basket_load > 2500.0:
            raise ValueError(f"吊篮载荷超出热气球物理边界: {basket_load}")

        raw_prefs = payload.get("preferred_terrains") or []
        prefs: list[str] = []
        for t in raw_prefs:
            t_norm = str(t).strip().lower()
            if t_norm in VALID_TERRAINS and t_norm not in prefs:
                prefs.append(t_norm)
        return DispatchContext(
            request_id=request_id,
            pilot_id=pilot_id,
            basket_load_kg=basket_load,
            preferred_terrains=tuple(prefs),
        )

    def _compute_load_penalty(self, basket_load_kg: float, slope_deg: float) -> float:
        # 重型吊篮在较大坡度草坪起降时稳定性下降，产生惩罚项
        excess_load = max(0.0, (basket_load_kg - 400.0) / 200.0)
        slope_factor = max(0.0, slope_deg - 2.5) * 0.12
        return round(excess_load * slope_factor, 6)

    def _compute_preference_bonus(self, terrain: str, preferred_terrains: tuple[str, ...]) -> float:
        if terrain not in preferred_terrains:
            return 0.0
        rank_idx = preferred_terrains.index(terrain)
        return round(max(0.05, 0.30 - 0.08 * rank_idx), 6)

    def prepare_batch(self, payload: dict[str, Any]) -> PrepBatchResult:
        ctx = self.parse_context(payload)
        raw_candidates = payload.get("candidates")
        if not isinstance(raw_candidates, list):
            raise ValueError("candidates 字段必须为列表")

        prepared: list[PreparedCandidate] = []
        rejected: list[RejectedRawCandidate] = []
        seen_ids: set[str] = set()

        for idx, item in enumerate(raw_candidates):
            if not isinstance(item, dict):
                rejected.append(
                    RejectedRawCandidate(
                        meadow_id=f"ROW-{idx}",
                        reason_code="INVALID_UNIT_OR_SENTINEL",
                        detail="候选记录不是字典对象",
                    )
                )
                continue
            meadow_id = str(item.get("meadow_id", "")).strip()
            if not meadow_id:
                rejected.append(
                    RejectedRawCandidate(
                        meadow_id=f"ROW-{idx}",
                        reason_code="INVALID_UNIT_OR_SENTINEL",
                        detail="meadow_id 缺失",
                    )
                )
                continue
            if meadow_id in seen_ids:
                rejected.append(
                    RejectedRawCandidate(
                        meadow_id=meadow_id,
                        reason_code="INVALID_UNIT_OR_SENTINEL",
                        detail="候选批次中存在重复 meadow_id",
                    )
                )
                continue
            seen_ids.add(meadow_id)

            terrain = str(item.get("terrain", "")).strip().lower()
            wind_sector = str(item.get("wind_sector", "")).strip().upper()
            if terrain not in VALID_TERRAINS:
                rejected.append(
                    RejectedRawCandidate(
                        meadow_id=meadow_id,
                        reason_code="INVALID_UNIT_OR_SENTINEL",
                        detail=f"不支持的地形类别: {terrain}",
                    )
                )
                continue
            if wind_sector not in VALID_WIND_SECTORS:
                rejected.append(
                    RejectedRawCandidate(
                        meadow_id=meadow_id,
                        reason_code="INVALID_UNIT_OR_SENTINEL",
                        detail=f"不支持的风向扇区: {wind_sector}",
                    )
                )
                continue

            try:
                norm_utc, epoch = self.normalize_utc_timestamp(item.get("launch_utc"))
                features: dict[str, float] = {}
                unit_converted = False
                for key in FEATURE_KEYS:
                    if key == "surface_wind_mps" and key not in item and "surface_wind_knots" in item:
                        knots = self.parse_numeric(item["surface_wind_knots"], "surface_wind_knots")
                        features[key] = round(knots * KNOTS_TO_MPS, 6)
                        unit_converted = True
                    else:
                        features[key] = self.parse_numeric(item.get(key), key)
            except ValueError as exc:
                rejected.append(
                    RejectedRawCandidate(
                        meadow_id=meadow_id,
                        reason_code="INVALID_UNIT_OR_SENTINEL",
                        detail=str(exc),
                    )
                )
                continue

            pref_bonus = self._compute_preference_bonus(terrain, ctx.preferred_terrains)
            load_penalty = self._compute_load_penalty(ctx.basket_load_kg, features["slope_deg"])
            rel_label = int(item.get("relevance_label", 0))
            prepared.append(
                PreparedCandidate(
                    meadow_id=meadow_id,
                    name=str(item.get("name", meadow_id)).strip() or meadow_id,
                    terrain=terrain,
                    wind_sector=wind_sector,
                    launch_utc_norm=norm_utc,
                    launch_epoch=epoch,
                    features=features,
                    preference_bonus=pref_bonus,
                    load_penalty=load_penalty,
                    relevance_label=rel_label,
                    unit_converted=unit_converted,
                )
            )

        return PrepBatchResult(
            context=ctx,
            prepared=tuple(prepared),
            rejected=tuple(rejected),
        )
