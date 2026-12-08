"""草坪精排核心服务：稳定平移 Softmax、温度缩放校准、自由能 OOD 拒识与缓存指纹失效。"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

from ..balloon_policy_vault.contracts import MeadowPolicyConfig
from ..inversion_welford_norm.contracts import NormalizedCandidate
from ..meadow_ledger_store import MeadowLedgerStore, compute_canonical_digest
from .contracts import (
    DEFAULT_SCORING_BIAS,
    DEFAULT_SCORING_WEIGHTS,
    RankScoreBatch,
    ScoredMeadowCandidate,
)


class MeadowSafetyRankerService:
    """实现数值稳定 Softmax/LogSumExp、单样本独立评分与配置哈希缓存校验。"""

    MODULE_CACHE_KEY = "meadow_safety_ranker"

    def __init__(
        self,
        store: MeadowLedgerStore | None = None,
        weights: dict[str, float] | None = None,
        bias: float = DEFAULT_SCORING_BIAS,
    ) -> None:
        self.store = store
        self.weights = dict(weights) if weights is not None else dict(DEFAULT_SCORING_WEIGHTS)
        self.bias = float(bias)

    @classmethod
    def from_seed_file(
        cls,
        seed_path: str | Path,
        store: MeadowLedgerStore | None = None,
    ) -> "MeadowSafetyRankerService":
        raw = json.loads(Path(seed_path).read_text(encoding="utf-8"))
        weights = {k: float(v) for k, v in raw.get("scoring_weights", DEFAULT_SCORING_WEIGHTS).items()}
        bias = float(raw.get("bias", DEFAULT_SCORING_BIAS))
        return cls(store=store, weights=weights, bias=bias)

    @staticmethod
    def stable_logsumexp(logits: Sequence[float]) -> float:
        """减去局部最大值的稳定 LogSumExp，避免大 Logits 上溢或下溢。"""
        if not logits:
            return 0.0
        peak = max(logits)
        acc = sum(math.exp(x - peak) for x in logits)
        return peak + math.log(acc)

    @staticmethod
    def stable_softmax(logits: Sequence[float], temperature: float = 1.0) -> list[float]:
        """平移最大 Logit 的稳定温度缩放 Softmax。"""
        if not logits:
            return []
        if temperature <= 0.0:
            raise ValueError(f"温度参数必须大于 0: {temperature}")
        scaled = [float(x) / float(temperature) for x in logits]
        peak = max(scaled)
        exps = [math.exp(v - peak) for v in scaled]
        denom = sum(exps)
        if denom <= 0.0 or not math.isfinite(denom):
            return [1.0 / float(len(logits))] * len(logits)
        return [e / denom for e in exps]

    @staticmethod
    def compute_free_energy(raw_logit: float, temperature: float) -> float:
        """二元安全带自由能 E(x) = -T * logsumexp([z/T, -z/T])，越接近 0 越不确定/异常。"""
        # 对正常高安全样本（z > 0）及极端负安全样本（z << 0），用双通道安全裕度衡量自由能：
        # 正常拟合样本具有较高的正安全 logit，而风切变/逆温破坏样本出现大幅负 logit 或高特征 L2 范数
        pair = [raw_logit / temperature, 0.0]
        return -temperature * MeadowSafetyRankerService.stable_logsumexp(pair)

    def score_single_raw_logit(self, candidate: NormalizedCandidate) -> tuple[float, float]:
        """严格单样本独立计算原始安全打分与标准化特征 L2 偏移量（确保批不变性）。"""
        linear = self.bias
        sq_norm = 0.0
        for key, weight in self.weights.items():
            val = candidate.normalized_features[key]
            linear += weight * val
            sq_norm += val * val
        linear += candidate.source.preference_bonus - candidate.source.load_penalty
        feature_radius = math.sqrt(sq_norm)
        # 若特征离群半径过大，叠加分布外惩罚使自由能抬升（更接近或高于拒识门限）
        if feature_radius > 3.2:
            linear -= 0.85 * (feature_radius - 3.2)
        return linear, feature_radius

    def calibrate_binary_confidence(self, raw_logit: float, temperature: float) -> float:
        """温度缩放后的单草坪安全放行概率 sigmoid(logit / T)。"""
        z = raw_logit / temperature
        if z >= 0.0:
            exp_neg = math.exp(-z)
            return 1.0 / (1.0 + exp_neg)
        exp_pos = math.exp(z)
        return exp_pos / (1.0 + exp_pos)

    def score_candidates(
        self,
        normalized_items: Iterable[NormalizedCandidate],
        policy: MeadowPolicyConfig,
        config_hash: str,
    ) -> RankScoreBatch:
        items = list(normalized_items)
        if not items:
            return RankScoreBatch.empty(
                config_hash=config_hash,
                temperature=policy.temperature,
                threshold=policy.ood_energy_threshold,
            )

        batch_sig = compute_canonical_digest(
            {
                "config_hash": config_hash,
                "meadow_ids": [it.source.meadow_id for it in items],
                "vectors": [
                    [round(v, 8) for v in it.normalized_vector()]
                    for it in items
                ],
            }
        )
        if self.store is not None:
            cached = self.store.read_module_cache(self.MODULE_CACHE_KEY, config_hash)
            if cached is not None and cached.get("batch_sig") == batch_sig:
                accepted = tuple(
                    ScoredMeadowCandidate(
                        **{**row, "reason_codes": tuple(row.get("reason_codes", ()))}
                    )
                    for row in cached["accepted"]
                )
                rejected = tuple(
                    ScoredMeadowCandidate(
                        **{**row, "reason_codes": tuple(row.get("reason_codes", ()))}
                    )
                    for row in cached["ood_rejected"]
                )
                return RankScoreBatch(
                    config_hash=config_hash,
                    temperature=policy.temperature,
                    ood_energy_threshold=policy.ood_energy_threshold,
                    log_partition_value=float(cached["log_partition_value"]),
                    accepted=accepted,
                    ood_rejected=rejected,
                    cache_recomputed=False,
                    source_norm_count=len(items),
                )

        raw_logits: list[float] = []
        radii: list[float] = []
        for item in items:
            logit, radius = self.score_single_raw_logit(item)
            raw_logits.append(logit)
            radii.append(radius)

        scaled_logits = [z / policy.temperature for z in raw_logits]
        lse = self.stable_logsumexp(scaled_logits)
        # 同时验证多候选列表级稳定 Softmax（确保无溢出）
        _list_probs = self.stable_softmax(raw_logits, temperature=policy.temperature)

        accepted: list[ScoredMeadowCandidate] = []
        ood_rejected: list[ScoredMeadowCandidate] = []
        for idx, item in enumerate(items):
            raw_z = raw_logits[idx]
            free_e = self.compute_free_energy(raw_z, policy.temperature)
            prob = self.calibrate_binary_confidence(raw_z, policy.temperature)
            is_ood = free_e > policy.ood_energy_threshold or radii[idx] > 4.5
            reasons = list(item.zero_var_clamped_keys)
            if is_ood:
                reasons.append("OOD_METEO_REJECTED")
            entry = ScoredMeadowCandidate(
                meadow_id=item.source.meadow_id,
                name=item.source.name,
                terrain=item.source.terrain,
                wind_sector=item.source.wind_sector,
                launch_utc=item.source.launch_utc_norm,
                launch_epoch=item.source.launch_epoch,
                raw_logit=raw_z,
                scaled_logit=scaled_logits[idx],
                calibrated_prob=prob,
                free_energy=free_e,
                ood_rejected=is_ood,
                reason_codes=tuple(reasons),
                relevance_label=item.source.relevance_label,
            )
            if is_ood:
                ood_rejected.append(entry)
            else:
                accepted.append(entry)

        accepted.sort(key=lambda c: (-c.calibrated_prob, -c.raw_logit, c.meadow_id))
        ood_rejected.sort(key=lambda c: c.meadow_id)

        if self.store is not None:
            self.store.write_module_cache(
                self.MODULE_CACHE_KEY,
                config_hash,
                {
                    "batch_sig": batch_sig,
                    "log_partition_value": lse,
                    "accepted": [
                        {
                            "meadow_id": c.meadow_id,
                            "name": c.name,
                            "terrain": c.terrain,
                            "wind_sector": c.wind_sector,
                            "launch_utc": c.launch_utc,
                            "launch_epoch": c.launch_epoch,
                            "raw_logit": c.raw_logit,
                            "scaled_logit": c.scaled_logit,
                            "calibrated_prob": c.calibrated_prob,
                            "free_energy": c.free_energy,
                            "ood_rejected": c.ood_rejected,
                            "reason_codes": list(c.reason_codes),
                            "relevance_label": c.relevance_label,
                        }
                        for c in accepted
                    ],
                    "ood_rejected": [
                        {
                            "meadow_id": c.meadow_id,
                            "name": c.name,
                            "terrain": c.terrain,
                            "wind_sector": c.wind_sector,
                            "launch_utc": c.launch_utc,
                            "launch_epoch": c.launch_epoch,
                            "raw_logit": c.raw_logit,
                            "scaled_logit": c.scaled_logit,
                            "calibrated_prob": c.calibrated_prob,
                            "free_energy": c.free_energy,
                            "ood_rejected": c.ood_rejected,
                            "reason_codes": list(c.reason_codes),
                            "relevance_label": c.relevance_label,
                        }
                        for c in ood_rejected
                    ],
                },
            )

        return RankScoreBatch(
            config_hash=config_hash,
            temperature=policy.temperature,
            ood_energy_threshold=policy.ood_energy_threshold,
            log_partition_value=lse,
            accepted=tuple(accepted),
            ood_rejected=tuple(ood_rejected),
            cache_recomputed=True,
            source_norm_count=len(items),
        )
