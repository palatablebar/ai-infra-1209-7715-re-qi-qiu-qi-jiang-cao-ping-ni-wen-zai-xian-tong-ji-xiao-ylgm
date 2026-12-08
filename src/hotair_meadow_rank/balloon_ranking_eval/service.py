"""精排质量评测服务：NDCG@K、ECE 校准误差对比、地形熵与高精参考对账。"""

from __future__ import annotations

import math
from decimal import Decimal, getcontext
from typing import Sequence

from ..meadow_safety_ranker.contracts import ScoredMeadowCandidate
from ..meadow_safety_ranker.service import MeadowSafetyRankerService
from .contracts import (
    EvalMetricsReport,
    EvalSampleRecord,
    SoftmaxParityReport,
)


class BalloonRankingEvalService:
    """执行草坪精排离线评测、空正例集防除零保护以及高精度 Softmax 误差校验。"""

    @staticmethod
    def compute_dcg(relevances: Sequence[int], k: int) -> float:
        limit = min(k, len(relevances))
        total = 0.0
        for idx in range(limit):
            rel = max(0, int(relevances[idx]))
            gain = float((2 ** rel) - 1)
            discount = math.log2(float(idx + 2))
            total += gain / discount
        return total

    def compute_ndcg(self, relevances: Sequence[int], k: int = 8) -> tuple[float, str]:
        if not relevances:
            return 0.0, "EMPTY_CANDIDATE_LIST"
        ideal = sorted((max(0, int(r)) for r in relevances), reverse=True)
        idcg = self.compute_dcg(ideal, k)
        if idcg <= 0.0:
            return 0.0, "EMPTY_RELEVANT_SET"
        dcg = self.compute_dcg(relevances, k)
        return min(1.0, dcg / idcg), "OK"

    @staticmethod
    def compute_ece(
        probs: Sequence[float],
        labels: Sequence[int],
        num_bins: int = 5,
    ) -> float:
        n = len(probs)
        if n == 0 or len(labels) != n:
            return 0.0
        ece = 0.0
        for bin_idx in range(num_bins):
            low = float(bin_idx) / float(num_bins)
            high = float(bin_idx + 1) / float(num_bins)
            indices = [
                i
                for i, p in enumerate(probs)
                if (low <= p < high) or (bin_idx == num_bins - 1 and p == high)
            ]
            if not indices:
                continue
            avg_conf = sum(probs[i] for i in indices) / float(len(indices))
            avg_acc = sum(float(labels[i]) for i in indices) / float(len(indices))
            ece += (float(len(indices)) / float(n)) * abs(avg_conf - avg_acc)
        return ece

    @staticmethod
    def compute_terrain_entropy(terrains: Sequence[str]) -> float:
        n = len(terrains)
        if n == 0:
            return 0.0
        counts: dict[str, int] = {}
        for t in terrains:
            counts[t] = counts.get(t, 0) + 1
        entropy = 0.0
        for cnt in counts.values():
            p = float(cnt) / float(n)
            if p > 0.0:
                entropy -= p * math.log2(p)
        return entropy

    def evaluate_samples(
        self,
        samples: Sequence[EvalSampleRecord],
        k: int = 8,
    ) -> EvalMetricsReport:
        if not samples:
            return EvalMetricsReport(
                status_code="EMPTY_CANDIDATE_LIST",
                sample_count=0,
                positive_count=0,
                ndcg_at_k=0.0,
                ece_calibrated=0.0,
                ece_uncalibrated=0.0,
                terrain_entropy=0.0,
                diagnostic_notes=("输入样本为空，返回空集保护状态码",),
            )

        relevances = [s.relevance_label for s in samples]
        ndcg, ndcg_status = self.compute_ndcg(relevances, k=k)
        cal_probs = [s.calibrated_prob for s in samples]
        raw_probs = [s.raw_prob for s in samples]
        labels = [1 if s.is_safe > 0 else 0 for s in samples]
        pos_count = sum(labels)

        ece_cal = self.compute_ece(cal_probs, labels)
        ece_raw = self.compute_ece(raw_probs, labels)
        entropy = self.compute_terrain_entropy([s.terrain for s in samples])

        notes: list[str] = []
        status = "EVAL_OK"
        if ndcg_status == "EMPTY_RELEVANT_SET" or pos_count == 0:
            status = "EMPTY_RELEVANT_SET"
            notes.append("样本集合缺少正相关标签，NDCG 与正例率安全归零")
        if ece_cal <= ece_raw:
            notes.append("温度缩放后 ECE 未高于未校准基线")

        return EvalMetricsReport(
            status_code=status,
            sample_count=len(samples),
            positive_count=pos_count,
            ndcg_at_k=ndcg,
            ece_calibrated=ece_cal,
            ece_uncalibrated=ece_raw,
            terrain_entropy=entropy,
            diagnostic_notes=tuple(notes),
        )

    def evaluate_scored_candidates(
        self,
        scored: Sequence[ScoredMeadowCandidate],
        k: int = 8,
    ) -> EvalMetricsReport:
        records: list[EvalSampleRecord] = []
        for item in scored:
            raw_sig = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, item.raw_logit))))
            records.append(
                EvalSampleRecord(
                    meadow_id=item.meadow_id,
                    terrain=item.terrain,
                    calibrated_prob=item.calibrated_prob,
                    raw_prob=raw_sig,
                    relevance_label=item.relevance_label,
                    is_safe=1 if item.relevance_label >= 2 else 0,
                )
            )
        return self.evaluate_samples(records, k=k)

    @staticmethod
    def verify_softmax_against_decimal_oracle(
        logits: Sequence[float],
        temperature: float = 1.0,
        atol: float = 1e-6,
    ) -> SoftmaxParityReport:
        """使用 50 位 Decimal 高精度参考实现核对平移 Softmax 的最大误差。"""
        if not logits:
            return SoftmaxParityReport(max_abs_error=0.0, sum_deviation=0.0, passed=True, length=0)

        getcontext().prec = 60
        t_dec = Decimal(str(temperature))
        scaled_dec = [Decimal(str(x)) / t_dec for x in logits]
        peak_dec = max(scaled_dec)
        exps_dec = [(v - peak_dec).exp() for v in scaled_dec]
        denom_dec = sum(exps_dec)
        oracle_probs = [float(e / denom_dec) for e in exps_dec]

        model_probs = MeadowSafetyRankerService.stable_softmax(logits, temperature=temperature)
        max_err = max(abs(a - b) for a, b in zip(model_probs, oracle_probs))
        sum_dev = abs(sum(model_probs) - 1.0)
        passed = (
            all(math.isfinite(p) for p in model_probs)
            and max_err < atol
            and sum_dev < atol
        )
        return SoftmaxParityReport(
            max_abs_error=max_err,
            sum_deviation=sum_dev,
            passed=passed,
            length=len(logits),
        )
