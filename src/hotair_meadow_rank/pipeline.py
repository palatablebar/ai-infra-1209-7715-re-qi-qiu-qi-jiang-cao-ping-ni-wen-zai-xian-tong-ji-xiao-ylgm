"""热气球起降草坪精排多阶段编排管线。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .aeronaut_pref_prep import AeronautPrefPrepService
from .balloon_policy_vault import BalloonPolicyVaultService
from .balloon_ranking_eval import BalloonRankingEvalService
from .inversion_welford_norm import InversionWelfordNormService
from .meadow_ledger_store import MeadowLedgerStore
from .meadow_rank_journal import MeadowRankJournalService
from .meadow_safety_ranker import MeadowSafetyRankerService
from .terrain_div_mix import TerrainDivMixService
from .thermal_break_rerank import ThermalBreakRerankService

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_PATH = PROJECT_ROOT / "configs" / "meadow_policy.json"
DEFAULT_SEED_PATH = PROJECT_ROOT / "configs" / "meadow_seed.json"


class HotairMeadowPipeline:
    """串联 8 个独立领域子包完成热气球起降草坪精排、地形打散与逆温窗重排。"""

    def __init__(
        self,
        db_path: str | Path = "/tmp/hotair_meadow.sqlite",
        policy_path: str | Path | None = None,
        seed_path: str | Path | None = None,
    ) -> None:
        self.policy_path = Path(policy_path or os.environ.get("MEADOW_POLICY_PATH", DEFAULT_POLICY_PATH))
        self.seed_path = Path(seed_path or os.environ.get("MEADOW_SEED_PATH", DEFAULT_SEED_PATH))
        self.store = MeadowLedgerStore(db_path)

        self.policy_vault = BalloonPolicyVaultService(self.store)
        self.pref_prep = AeronautPrefPrepService()
        self.welford_norm = InversionWelfordNormService()
        self.safety_ranker = MeadowSafetyRankerService.from_seed_file(self.seed_path, store=self.store)
        self.terrain_div = TerrainDivMixService()
        self.thermal_rerank = ThermalBreakRerankService(store=self.store)
        self.journal = MeadowRankJournalService(self.store)
        self.evaluator = BalloonRankingEvalService()

        self.reference_stats = self.welford_norm.load_reference_stats(self.seed_path)
        self.policy_vault.ensure_seeded_from_file(self.policy_path)

    def run_dispatch(
        self,
        request_payload: dict[str, Any],
        policy_id: str = "meadow_dawn_v1",
    ) -> dict[str, Any]:
        snapshot = self.policy_vault.get_active_policy(policy_id=policy_id)
        policy = snapshot.policy

        prep_result = self.pref_prep.prepare_batch(request_payload)
        norm_result = self.welford_norm.normalize_batch(
            prep_result.prepared,
            locked_stats=self.reference_stats,
            eps_override=policy.welford_eps,
        )
        rank_batch = self.safety_ranker.score_candidates(
            norm_result.items,
            policy=policy,
            config_hash=snapshot.config_hash,
        )
        div_plan = self.terrain_div.diversify(
            rank_batch.accepted,
            policy=policy,
            config_hash=snapshot.config_hash,
        )
        rerank_result = self.thermal_rerank.rerank(
            div_plan.ranked_items,
            policy=policy,
            config_hash=snapshot.config_hash,
        )

        prep_rejected_dicts = [
            {
                "meadow_id": r.meadow_id,
                "reason_code": r.reason_code,
                "detail": r.detail,
            }
            for r in prep_result.rejected
        ]
        ood_rejected_dicts = [c.to_dict() for c in rank_batch.ood_rejected]

        receipt = self.journal.record_dispatch_result(
            dispatch_id=prep_result.context.request_id,
            pilot_id=prep_result.context.pilot_id,
            policy_snapshot=snapshot,
            rerank_result=rerank_result,
            prep_rejected=prep_rejected_dicts,
            ood_rejected=ood_rejected_dicts,
        )
        eval_report = self.evaluator.evaluate_scored_candidates(
            rank_batch.accepted,
            k=policy.target_slots,
        )

        return {
            "receipt": receipt.to_dict(),
            "policy_version": policy.version,
            "config_hash": snapshot.config_hash,
            "quota_allocation": div_plan.quota_allocation.to_dict(),
            "final_ranking": [item.to_dict() for item in rerank_result.final_items],
            "thermal_blocked": [item.to_dict() for item in rerank_result.blocked_items],
            "ood_rejected": ood_rejected_dicts,
            "prep_rejected": prep_rejected_dicts,
            "evaluation": eval_report.to_dict(),
            "cache_recomputed": {
                "safety_ranker": rank_batch.cache_recomputed,
                "thermal_rerank": rerank_result.cache_recomputed,
            },
        }

    def publish_policy(self, raw_policy: dict[str, Any]) -> dict[str, Any]:
        snap = self.policy_vault.publish_policy(raw_policy)
        return {
            "policy_id": snap.policy.policy_id,
            "version": snap.policy.version,
            "config_hash": snap.config_hash,
            "updated_at": snap.updated_at,
            "invalidated_modules": list(snap.invalidated_modules),
        }

    def inspect_journal(self, policy_id: str = "meadow_dawn_v1") -> dict[str, Any]:
        snap = self.policy_vault.get_active_policy(policy_id=policy_id)
        summary = self.journal.summarize_audit(snap)
        return {
            "active_policy_id": summary.active_policy_id,
            "active_policy_version": summary.active_policy_version,
            "active_config_hash": summary.active_config_hash,
            "total_records": summary.total_records,
            "invalidated_records": summary.invalidated_records,
            "module_cache_states": list(summary.module_cache_states),
            "recent_dispatches": list(summary.recent_dispatches),
        }

    def run_sample_file(self, sample_name: str) -> dict[str, Any]:
        sample_path = PROJECT_ROOT / "sample_data" / sample_name
        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        return self.run_dispatch(payload)
