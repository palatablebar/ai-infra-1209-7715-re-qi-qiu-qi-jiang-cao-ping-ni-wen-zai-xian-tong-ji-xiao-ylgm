"""Welford 单趟在线归约标准化服务：防大数相消、防零方差除零与推理批不变性。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable

from ..aeronaut_pref_prep.contracts import FEATURE_KEYS, PreparedCandidate
from .contracts import (
    DEFAULT_WELFORD_EPS,
    NormBatchResult,
    NormalizedCandidate,
    WelfordFeatureStats,
)


class InversionWelfordNormService:
    """对逆温气象观测执行单趟中心化 Welford 统计与独立单样本标准化。"""

    def __init__(self, eps: float = DEFAULT_WELFORD_EPS) -> None:
        if eps <= 0.0:
            raise ValueError(f"eps 必须大于 0，收到: {eps}")
        self.eps = eps

    @staticmethod
    def fit_welford_series(feature_name: str, values: Iterable[float]) -> WelfordFeatureStats:
        """单趟在线计算均值与 M2，避免 E[x^2] - E[x]^2 大数偏移灾难性抵消。"""
        count = 0
        mean = 0.0
        m2 = 0.0
        for raw in values:
            val = float(raw)
            if not math.isfinite(val):
                raise ValueError(f"特征 {feature_name} 含非有限数值: {val}")
            count += 1
            delta = val - mean
            mean += delta / float(count)
            delta2 = val - mean
            m2 += delta * delta2
        return WelfordFeatureStats(
            feature_name=feature_name,
            count=count,
            mean=mean,
            m2=max(0.0, m2),
        )

    @staticmethod
    def merge_welford_stats(
        left: WelfordFeatureStats,
        right: WelfordFeatureStats,
    ) -> WelfordFeatureStats:
        """使用 Chan 并行归约公式合并两段独立统计量。"""
        if left.feature_name != right.feature_name:
            raise ValueError("无法合并不同特征名的统计量")
        if left.count == 0:
            return right
        if right.count == 0:
            return left
        total = left.count + right.count
        delta = right.mean - left.mean
        new_mean = left.mean + delta * (float(right.count) / float(total))
        new_m2 = left.m2 + right.m2 + (delta * delta) * (
            float(left.count * right.count) / float(total)
        )
        return WelfordFeatureStats(
            feature_name=left.feature_name,
            count=total,
            mean=new_mean,
            m2=max(0.0, new_m2),
        )

    def fit_from_candidates(
        self,
        candidates: Iterable[PreparedCandidate],
        feature_keys: tuple[str, ...] = FEATURE_KEYS,
    ) -> dict[str, WelfordFeatureStats]:
        rows = list(candidates)
        stats: dict[str, WelfordFeatureStats] = {}
        for key in feature_keys:
            vals = [row.features[key] for row in rows]
            stats[key] = self.fit_welford_series(key, vals)
        return stats

    @staticmethod
    def load_reference_stats(seed_path: str | Path) -> dict[str, WelfordFeatureStats]:
        raw = json.loads(Path(seed_path).read_text(encoding="utf-8"))
        ref = raw.get("reference_stats", {})
        stats: dict[str, WelfordFeatureStats] = {}
        for key in FEATURE_KEYS:
            entry = ref.get(key)
            if not isinstance(entry, dict):
                raise ValueError(f"种子基线缺少特征统计项: {key}")
            stats[key] = WelfordFeatureStats(
                feature_name=key,
                count=int(entry["count"]),
                mean=float(entry["mean"]),
                m2=max(0.0, float(entry["m2"])),
            )
        return stats

    def normalize_value(
        self,
        raw_value: float,
        stat: WelfordFeatureStats,
        eps_override: float | None = None,
    ) -> tuple[float, bool]:
        """对单个标量执行稳定归一化，eps 严格置于 sqrt(var + eps) 内。"""
        eff_eps = self.eps if eps_override is None else float(eps_override)
        var = stat.variance
        denom = math.sqrt(var + eff_eps)
        z = (float(raw_value) - stat.mean) / denom
        clamped = var <= 1e-12
        return z, clamped

    def normalize_single(
        self,
        candidate: PreparedCandidate,
        locked_stats: dict[str, WelfordFeatureStats],
        eps_override: float | None = None,
    ) -> NormalizedCandidate:
        """推理态严格按锁定基线统计量逐样本独立计算，确保批不变性。"""
        norm_map: dict[str, float] = {}
        clamped_keys: list[str] = []
        for key in FEATURE_KEYS:
            if key not in locked_stats:
                raise KeyError(f"锁定统计量缺少特征 {key}")
            val, was_clamped = self.normalize_value(
                candidate.features[key],
                locked_stats[key],
                eps_override=eps_override,
            )
            norm_map[key] = val
            if was_clamped:
                clamped_keys.append(key)
        return NormalizedCandidate(
            source=candidate,
            normalized_features=norm_map,
            zero_var_clamped_keys=tuple(clamped_keys),
        )

    def normalize_batch(
        self,
        candidates: Iterable[PreparedCandidate],
        locked_stats: dict[str, WelfordFeatureStats] | None = None,
        eps_override: float | None = None,
    ) -> NormBatchResult:
        items_list = list(candidates)
        eff_eps = self.eps if eps_override is None else float(eps_override)
        stats = locked_stats if locked_stats is not None else self.fit_from_candidates(items_list)
        normalized_items: list[NormalizedCandidate] = []
        any_zero_var = False
        for item in items_list:
            normed = self.normalize_single(item, stats, eps_override=eff_eps)
            if normed.zero_var_clamped_keys:
                any_zero_var = True
            normalized_items.append(normed)
        codes: tuple[str, ...] = ("ZERO_VARIANCE_CLAMPED",) if any_zero_var else ()
        return NormBatchResult(
            items=tuple(normalized_items),
            stats_snapshot=stats,
            eps_used=eff_eps,
            diagnostic_codes=codes,
        )
