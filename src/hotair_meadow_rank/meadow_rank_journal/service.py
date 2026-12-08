"""终排单审计记录、配置指纹传播核验与原子导出服务。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..balloon_policy_vault.contracts import PolicySnapshot
from ..meadow_ledger_store import MeadowLedgerStore, compute_canonical_digest
from ..thermal_break_rerank.contracts import ThermalRerankResult
from .contracts import (
    DispatchReceipt,
    JournalAuditSummary,
    JournalSnapshotExport,
)


class MeadowRankJournalService:
    """维护草坪终排单审计历史、失效标记传播及不可写路径安全降级导出。"""

    MODULE_CACHE_KEY = "meadow_rank_journal"

    def __init__(self, store: MeadowLedgerStore) -> None:
        self.store = store

    def record_dispatch_result(
        self,
        dispatch_id: str,
        pilot_id: str,
        policy_snapshot: PolicySnapshot,
        rerank_result: ThermalRerankResult,
        prep_rejected: list[dict[str, Any]],
        ood_rejected: list[dict[str, Any]],
    ) -> DispatchReceipt:
        policy = policy_snapshot.policy
        config_hash = policy_snapshot.config_hash
        stale_detected = rerank_result.config_hash != config_hash

        reason_codes: list[str] = []
        if self.store.is_memory_fallback:
            reason_codes.append("STORAGE_FALLBACK_MEMORY")
        if stale_detected:
            reason_codes.append("STALE_CONFIG_RECOMPUTED")
        if prep_rejected:
            reason_codes.append("INVALID_UNIT_OR_SENTINEL")
        if ood_rejected:
            reason_codes.append("OOD_METEO_REJECTED")
        if rerank_result.blocked_items:
            reason_codes.append("THERMAL_BREAK_WINDOW_BLOCKED")

        status = "DISPATCH_READY" if rerank_result.final_items else "DISPATCH_EMPTY"
        payload = {
            "dispatch_id": dispatch_id,
            "pilot_id": pilot_id,
            "policy_id": policy.policy_id,
            "policy_version": policy.version,
            "config_hash": config_hash,
            "status": status,
            "final_items": [item.to_dict() for item in rerank_result.final_items],
            "thermal_blocked": [item.to_dict() for item in rerank_result.blocked_items],
            "ood_rejected": ood_rejected,
            "prep_rejected": prep_rejected,
            "reason_codes": reason_codes,
        }

        saved = self.store.record_dispatch(
            dispatch_id=dispatch_id,
            pilot_id=pilot_id,
            policy_id=policy.policy_id,
            policy_version=policy.version,
            config_hash=config_hash,
            status=status,
            result_payload=payload,
        )

        journal_digest = compute_canonical_digest(
            {"last_dispatch_id": dispatch_id, "config_hash": config_hash, "status": status}
        )
        self.store.write_module_cache(
            self.MODULE_CACHE_KEY,
            config_hash,
            {"last_dispatch_id": dispatch_id, "journal_digest": journal_digest},
        )

        return DispatchReceipt(
            dispatch_id=saved["dispatch_id"],
            pilot_id=saved["pilot_id"],
            policy_id=saved["policy_id"],
            policy_version=saved["policy_version"],
            config_hash=saved["config_hash"],
            status=saved["status"],
            invalidated=saved["invalidated"],
            final_count=len(rerank_result.final_items),
            blocked_count=len(rerank_result.blocked_items),
            storage_mode="memory" if self.store.is_memory_fallback else "sqlite_wal",
            reason_codes=tuple(reason_codes),
        )

    def summarize_audit(
        self,
        policy_snapshot: PolicySnapshot,
        limit: int = 20,
    ) -> JournalAuditSummary:
        records = self.store.list_dispatches(limit=limit)
        invalidated_count = sum(1 for row in records if row["invalidated"])
        cache_states = self.store.list_module_cache_states()
        return JournalAuditSummary(
            active_policy_id=policy_snapshot.policy.policy_id,
            active_policy_version=policy_snapshot.policy.version,
            active_config_hash=policy_snapshot.config_hash,
            total_records=len(records),
            invalidated_records=invalidated_count,
            module_cache_states=tuple(cache_states),
            recent_dispatches=tuple(records),
        )

    def is_journal_cache_valid(self, expected_config_hash: str) -> bool:
        return self.store.read_module_cache(self.MODULE_CACHE_KEY, expected_config_hash) is not None

    def export_snapshot(
        self,
        target_path: str | Path,
        policy_snapshot: PolicySnapshot,
    ) -> JournalSnapshotExport:
        summary = self.summarize_audit(policy_snapshot, limit=100)
        export_doc = {
            "active_policy_id": summary.active_policy_id,
            "active_policy_version": summary.active_policy_version,
            "active_config_hash": summary.active_config_hash,
            "total_records": summary.total_records,
            "invalidated_records": summary.invalidated_records,
            "module_cache_states": list(summary.module_cache_states),
            "dispatches": list(summary.recent_dispatches),
        }
        outcome = self.store.atomic_export_json(target_path, export_doc)
        return JournalSnapshotExport(
            persisted=bool(outcome["persisted"]),
            path=outcome.get("path"),
            fallback_reason=outcome.get("fallback_reason"),
            detail=outcome.get("detail"),
        )
