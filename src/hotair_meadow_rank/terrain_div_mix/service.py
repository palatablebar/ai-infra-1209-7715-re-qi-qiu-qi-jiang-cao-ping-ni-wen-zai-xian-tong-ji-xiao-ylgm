"""地形与风向扇区打散服务：最大余额法槽位配额与滑动窗口连屏消解。"""

from __future__ import annotations

import math
from typing import Iterable

from ..balloon_policy_vault.contracts import MeadowPolicyConfig
from ..meadow_safety_ranker.contracts import ScoredMeadowCandidate
from .contracts import (
    DiversifiedMeadowItem,
    DiversifiedPlan,
    TerrainQuotaAllocation,
)


class TerrainDivMixService:
    """确保终排草坪列表符合地形比例配额守恒与连续地形打散约束。"""

    @staticmethod
    def allocate_quotas_largest_remainder(
        total_slots: int,
        weights: dict[str, float],
    ) -> TerrainQuotaAllocation:
        """采用最大余额法（Hamilton 方法）分配整数槽位，确保总槽位精确守恒。"""
        if total_slots < 0:
            raise ValueError(f"total_slots 不能为负: {total_slots}")
        if not weights:
            raise ValueError("weights 不能为空")
        weight_sum = sum(float(v) for v in weights.values())
        if weight_sum <= 0.0:
            raise ValueError("weights 总和必须大于 0")

        floors: dict[str, int] = {}
        remainders: dict[str, float] = {}
        for key, raw_w in weights.items():
            exact = float(total_slots) * (float(raw_w) / weight_sum)
            base = int(math.floor(exact))
            floors[key] = base
            remainders[key] = exact - float(base)

        leftover = total_slots - sum(floors.values())
        # 余数相同时按权重降序、再按地形名字典序确定性平局决胜
        priority_keys = sorted(
            weights.keys(),
            key=lambda k: (-remainders[k], -float(weights[k]), k),
        )
        for idx in range(leftover):
            chosen = priority_keys[idx % len(priority_keys)]
            floors[chosen] += 1

        if sum(floors.values()) != total_slots:
            raise AssertionError("最大余额法配额守恒校验失败")

        return TerrainQuotaAllocation(
            total_slots=total_slots,
            quotas_by_terrain=floors,
            remainders=remainders,
        )

    @staticmethod
    def _violates_sliding_window(
        selected: list[ScoredMeadowCandidate],
        candidate: ScoredMeadowCandidate,
        max_consecutive: int,
        window_size: int,
        wind_sector_cap: int,
    ) -> bool:
        # 1. 检查连续同地形上限
        if max_consecutive > 0 and len(selected) >= max_consecutive:
            tail = selected[-max_consecutive:]
            if all(item.terrain == candidate.terrain for item in tail):
                return True
        # 2. 检查滑动窗口内风向扇区集中度上限
        if window_size > 1 and wind_sector_cap > 0:
            win = selected[-(window_size - 1) :]
            sector_hits = sum(1 for item in win if item.wind_sector == candidate.wind_sector)
            if sector_hits >= wind_sector_cap:
                return True
        return False

    def diversify(
        self,
        candidates: Iterable[ScoredMeadowCandidate],
        policy: MeadowPolicyConfig,
        config_hash: str,
    ) -> DiversifiedPlan:
        pool = sorted(
            list(candidates),
            key=lambda c: (-c.calibrated_prob, -c.raw_logit, c.meadow_id),
        )
        effective_slots = min(policy.target_slots, len(pool))
        allocation = self.allocate_quotas_largest_remainder(
            total_slots=effective_slots,
            weights=policy.terrain_quotas,
        )
        if not pool:
            return DiversifiedPlan(
                config_hash=config_hash,
                quota_allocation=allocation,
                ranked_items=(),
                deferred_items=(),
                shuffle_count=0,
            )

        remaining_quota = dict(allocation.quotas_by_terrain)
        available = list(pool)
        selected_raw: list[ScoredMeadowCandidate] = []
        shuffled_flags: list[bool] = []
        reason_lists: list[tuple[str, ...]] = []

        for slot_idx in range(effective_slots):
            chosen_idx: int | None = None
            was_shuffled = False

            # 首轮：同时满足剩余地形配额与滑动窗口打散约束
            for idx, cand in enumerate(available):
                if remaining_quota.get(cand.terrain, 0) <= 0:
                    continue
                if not self._violates_sliding_window(
                    selected_raw,
                    cand,
                    policy.max_consecutive_terrain,
                    policy.sliding_window_size,
                    policy.wind_sector_cap,
                ):
                    chosen_idx = idx
                    was_shuffled = idx > 0
                    break

            # 次轮：满足滑动窗口打散约束（当某地形供给不足由其他地形补位时）
            if chosen_idx is None:
                for idx, cand in enumerate(available):
                    if not self._violates_sliding_window(
                        selected_raw,
                        cand,
                        policy.max_consecutive_terrain,
                        policy.sliding_window_size,
                        policy.wind_sector_cap,
                    ):
                        chosen_idx = idx
                        was_shuffled = idx > 0
                        break

            # 保底：仅按配额或最高概率依次补充，避免候选不足时丢槽位
            if chosen_idx is None:
                chosen_idx = 0
                was_shuffled = False

            picked = available.pop(chosen_idx)
            if remaining_quota.get(picked.terrain, 0) > 0:
                remaining_quota[picked.terrain] -= 1
            selected_raw.append(picked)
            shuffled_flags.append(was_shuffled)
            reasons = list(picked.reason_codes)
            if was_shuffled and "TERRAIN_WINDOW_SHUFFLED" not in reasons:
                reasons.append("TERRAIN_WINDOW_SHUFFLED")
            reason_lists.append(tuple(reasons))

        items: list[DiversifiedMeadowItem] = []
        shuffle_count = 0
        for pos, cand in enumerate(selected_raw):
            if shuffled_flags[pos]:
                shuffle_count += 1
            # 位置衰减后的多样性综合分，单调递增体现重排优先级
            div_score = cand.calibrated_prob * (1.0 - 0.015 * float(pos))
            items.append(
                DiversifiedMeadowItem(
                    slot_index=pos + 1,
                    candidate=cand,
                    diversity_adjusted_score=div_score,
                    shuffled_by_window=shuffled_flags[pos],
                    reason_codes=reason_lists[pos],
                )
            )

        return DiversifiedPlan(
            config_hash=config_hash,
            quota_allocation=allocation,
            ranked_items=tuple(items),
            deferred_items=tuple(available),
            shuffle_count=shuffle_count,
        )
