"""终排单审计账本与版本失效回执契约。"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class DispatchReceipt:
    """持久化后的草坪起降终排回执记录。"""

    dispatch_id: str
    pilot_id: str
    policy_id: str
    policy_version: int
    config_hash: str
    status: str
    invalidated: bool
    final_count: int
    blocked_count: int
    storage_mode: str
    reason_codes: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dispatch_id": self.dispatch_id,
            "pilot_id": self.pilot_id,
            "policy_id": self.policy_id,
            "policy_version": self.policy_version,
            "config_hash": self.config_hash,
            "status": self.status,
            "invalidated": self.invalidated,
            "final_count": self.final_count,
            "blocked_count": self.blocked_count,
            "storage_mode": self.storage_mode,
            "reason_codes": list(self.reason_codes),
        }


@dataclass(frozen=True)
class JournalAuditSummary:
    """跨模块缓存状态与账本失效汇总视图。"""

    active_policy_id: str
    active_policy_version: int
    active_config_hash: str
    total_records: int
    invalidated_records: int
    module_cache_states: tuple[dict[str, Any], ...]
    recent_dispatches: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class JournalSnapshotExport:
    """原子化导出或路径降级返回结果。"""

    persisted: bool
    path: str | None
    fallback_reason: str | None
    detail: str | None = None
