"""清晨逆温消散半开区间 [start_utc, end_utc) 过滤与时序重排服务。"""

from __future__ import annotations

from typing import Iterable

from ..balloon_policy_vault.contracts import InversionWindowRule, MeadowPolicyConfig
from ..meadow_ledger_store import MeadowLedgerStore, compute_canonical_digest
from ..terrain_div_mix.contracts import DiversifiedMeadowItem
from .contracts import (
    BlockedThermalCandidate,
    FinalMeadowRankItem,
    ThermalRerankResult,
)


class ThermalBreakRerankService:
    """依据半开逆温禁飞窗过滤高危起飞草坪，并按安全时间裕度重排。"""

    MODULE_CACHE_KEY = "thermal_break_rerank"

    def __init__(self, store: MeadowLedgerStore | None = None) -> None:
        self.store = store

    @staticmethod
    def is_in_half_open_window(launch_epoch: int, window: InversionWindowRule) -> bool:
        """严格半开区间 [start_epoch, end_epoch) 判定：命中起点拦截，恰好到达终点放行。"""
        return window.start_epoch <= launch_epoch < window.end_epoch

    @staticmethod
    def compute_window_margin_seconds(
        launch_epoch: int,
        windows: tuple[InversionWindowRule, ...],
        terrain: str,
    ) -> int:
        matching = [w for w in windows if w.terrain == terrain]
        if not matching:
            return 86400
        margins: list[int] = []
        for win in matching:
            if launch_epoch < win.start_epoch:
                margins.append(win.start_epoch - launch_epoch)
            elif launch_epoch >= win.end_epoch:
                margins.append(launch_epoch - win.end_epoch)
            else:
                margins.append(0)
        return min(margins)

    def find_blocking_window(
        self,
        launch_epoch: int,
        terrain: str,
        windows: tuple[InversionWindowRule, ...],
    ) -> InversionWindowRule | None:
        for win in windows:
            if win.terrain != terrain:
                continue
            if self.is_in_half_open_window(launch_epoch, win):
                return win
        return None

    def rerank(
        self,
        diversified_items: Iterable[DiversifiedMeadowItem],
        policy: MeadowPolicyConfig,
        config_hash: str,
    ) -> ThermalRerankResult:
        items = list(diversified_items)
        input_sig = compute_canonical_digest(
            {
                "config_hash": config_hash,
                "items": [
                    [it.candidate.meadow_id, it.candidate.launch_epoch, round(it.diversity_adjusted_score, 6)]
                    for it in items
                ],
            }
        )

        if self.store is not None:
            cached = self.store.read_module_cache(self.MODULE_CACHE_KEY, config_hash)
            if cached is not None and cached.get("input_sig") == input_sig:
                final_items = tuple(
                    FinalMeadowRankItem(
                        **{**row, "reason_codes": tuple(row.get("reason_codes", ()))}
                    )
                    for row in cached["final_items"]
                )
                blocked_items = tuple(BlockedThermalCandidate(**row) for row in cached["blocked_items"])
                return ThermalRerankResult(
                    config_hash=config_hash,
                    cache_recomputed=False,
                    final_items=final_items,
                    blocked_items=blocked_items,
                )

        passed: list[tuple[DiversifiedMeadowItem, float, int]] = []
        blocked: list[BlockedThermalCandidate] = []

        for item in items:
            cand = item.candidate
            hit_window = self.find_blocking_window(
                cand.launch_epoch,
                cand.terrain,
                policy.inversion_clearance_windows,
            )
            if hit_window is not None:
                blocked.append(
                    BlockedThermalCandidate(
                        meadow_id=cand.meadow_id,
                        terrain=cand.terrain,
                        launch_utc=cand.launch_utc,
                        window_id=hit_window.window_id,
                        window_interval=f"[{hit_window.start_utc}, {hit_window.end_utc})",
                        reason_code="THERMAL_BREAK_WINDOW_BLOCKED",
                        detail=hit_window.reason,
                    )
                )
                continue

            margin_sec = self.compute_window_margin_seconds(
                cand.launch_epoch,
                policy.inversion_clearance_windows,
                cand.terrain,
            )
            # 距逆温窗越远给予轻微安全加分（上限 0.04），维持主排序稳定同时优先远窗起飞点
            margin_bonus = min(0.04, float(margin_sec) / 36000.0)
            final_score = item.diversity_adjusted_score + margin_bonus
            passed.append((item, final_score, margin_sec))

        # 保留地形打散顺序为主、同槽位段内优先高分安全草坪
        final_entries: list[FinalMeadowRankItem] = []
        for idx, (div_item, fscore, margin_sec) in enumerate(passed, start=1):
            final_entries.append(
                FinalMeadowRankItem.from_diversified(
                    rank=idx,
                    item=div_item,
                    final_score=fscore,
                    margin_sec=margin_sec,
                )
            )

        if self.store is not None:
            self.store.write_module_cache(
                self.MODULE_CACHE_KEY,
                config_hash,
                {
                    "input_sig": input_sig,
                    "final_items": [
                        {
                            "final_rank": f.final_rank,
                            "meadow_id": f.meadow_id,
                            "name": f.name,
                            "terrain": f.terrain,
                            "wind_sector": f.wind_sector,
                            "launch_utc": f.launch_utc,
                            "calibrated_prob": f.calibrated_prob,
                            "final_score": f.final_score,
                            "margin_to_window_sec": f.margin_to_window_sec,
                            "reason_codes": list(f.reason_codes),
                            "relevance_label": f.relevance_label,
                        }
                        for f in final_entries
                    ],
                    "blocked_items": [b.to_dict() for b in blocked],
                },
            )

        return ThermalRerankResult(
            config_hash=config_hash,
            cache_recomputed=True,
            final_items=tuple(final_entries),
            blocked_items=tuple(blocked),
        )
