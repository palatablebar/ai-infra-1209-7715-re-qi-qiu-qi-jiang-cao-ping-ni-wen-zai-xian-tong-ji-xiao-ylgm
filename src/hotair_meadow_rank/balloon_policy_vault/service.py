"""热气球草坪策略版本库服务：校验、乐观锁发布与下游缓存失效广播。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..meadow_ledger_store import MeadowLedgerStore, compute_canonical_digest
from .contracts import (
    ALLOWED_TERRAINS,
    DOWNSTREAM_DEPENDENT_MODULES,
    InversionWindowRule,
    MeadowPolicyConfig,
    PolicySnapshot,
    PolicyValidationError,
)


class BalloonPolicyVaultService:
    """管理地形配额、逆温半开窗及校准温度策略的发布与版本传播。"""

    def __init__(self, store: MeadowLedgerStore) -> None:
        self.store = store

    def validate_and_build(self, raw: dict[str, Any], version: int = 1) -> MeadowPolicyConfig:
        policy_id = str(raw.get("policy_id", "")).strip()
        if not policy_id:
            raise PolicyValidationError("policy_id 不能为空")

        temperature = float(raw.get("temperature", 1.0))
        if temperature <= 0.0:
            raise PolicyValidationError(f"温度缩放参数必须为正数，收到: {temperature}")

        ood_threshold = float(raw.get("ood_energy_threshold", -1.25))
        max_consec = int(raw.get("max_consecutive_terrain", 2))
        if max_consec < 1:
            raise PolicyValidationError("连续相同地形上限 max_consecutive_terrain 必须 >= 1")

        sliding_size = int(raw.get("sliding_window_size", 4))
        if sliding_size < max_consec:
            raise PolicyValidationError("滑动窗口大小不能小于连续相同地形上限")

        target_slots = int(raw.get("target_slots", 8))
        if target_slots < 1:
            raise PolicyValidationError("终排槽位数量 target_slots 必须 >= 1")

        wind_sector_cap = int(raw.get("wind_sector_cap", 3))
        if wind_sector_cap < 1:
            raise PolicyValidationError("单一风向扇区上限 wind_sector_cap 必须 >= 1")

        welford_eps = float(raw.get("welford_eps", 1e-8))
        if welford_eps <= 0.0:
            raise PolicyValidationError("Welford 方差稳定项 eps 必须 > 0")

        raw_quotas = raw.get("terrain_quotas")
        if not isinstance(raw_quotas, dict) or not raw_quotas:
            raise PolicyValidationError("terrain_quotas 必须为非空字典")
        quotas: dict[str, float] = {}
        for terrain, weight in raw_quotas.items():
            if terrain not in ALLOWED_TERRAINS:
                raise PolicyValidationError(f"未知地形配额键: {terrain}")
            val = float(weight)
            if val < 0.0:
                raise PolicyValidationError(f"地形 {terrain} 配额权重不能为负")
            quotas[terrain] = val
        total_weight = sum(quotas.values())
        if abs(total_weight - 1.0) > 1e-4:
            raise PolicyValidationError(f"地形配额权重总和必须为 1.0，当前为 {total_weight:.6f}")

        raw_windows = raw.get("inversion_clearance_windows", [])
        if not isinstance(raw_windows, list):
            raise PolicyValidationError("inversion_clearance_windows 必须为列表")
        windows: list[InversionWindowRule] = []
        seen_ids: set[str] = set()
        for item in raw_windows:
            if not isinstance(item, dict):
                raise PolicyValidationError("逆温窗条目必须为字典")
            wid = str(item.get("window_id", "")).strip()
            if not wid or wid in seen_ids:
                raise PolicyValidationError(f"逆温窗 ID 缺失或重复: {wid}")
            seen_ids.add(wid)
            windows.append(
                InversionWindowRule(
                    window_id=wid,
                    terrain=str(item.get("terrain", "")).strip(),
                    start_utc=str(item.get("start_utc", "")).strip(),
                    end_utc=str(item.get("end_utc", "")).strip(),
                    reason=str(item.get("reason", "逆温消散禁飞窗")).strip(),
                )
            )
        self._check_same_terrain_window_overlap(windows)

        return MeadowPolicyConfig(
            policy_id=policy_id,
            version=version,
            temperature=temperature,
            ood_energy_threshold=ood_threshold,
            max_consecutive_terrain=max_consec,
            sliding_window_size=sliding_size,
            target_slots=target_slots,
            terrain_quotas=quotas,
            wind_sector_cap=wind_sector_cap,
            inversion_clearance_windows=tuple(windows),
            welford_eps=welford_eps,
        )

    @staticmethod
    def _check_same_terrain_window_overlap(windows: list[InversionWindowRule]) -> None:
        by_terrain: dict[str, list[InversionWindowRule]] = {}
        for win in windows:
            by_terrain.setdefault(win.terrain, []).append(win)
        for terrain, items in by_terrain.items():
            ordered = sorted(items, key=lambda w: (w.start_epoch, w.end_epoch))
            for idx in range(len(ordered) - 1):
                cur, nxt = ordered[idx], ordered[idx + 1]
                # 半开区间 [cur.start, cur.end) 与 [nxt.start, nxt.end)：cur.end == nxt.start 合法且不重叠
                if cur.end_epoch > nxt.start_epoch:
                    raise PolicyValidationError(
                        f"地形 {terrain} 逆温窗重叠: {cur.window_id}({cur.start_utc}..{cur.end_utc}) "
                        f"与 {nxt.window_id}({nxt.start_utc}..{nxt.end_utc})"
                    )

    def ensure_seeded_from_file(self, policy_path: str | Path) -> PolicySnapshot:
        raw = json.loads(Path(policy_path).read_text(encoding="utf-8"))
        policy_id = str(raw.get("policy_id", "meadow_dawn_v1")).strip()
        existing = self.store.get_policy(policy_id)
        if existing is not None:
            cfg = self.validate_and_build(existing["payload"], version=existing["version"])
            return PolicySnapshot(
                policy=cfg,
                config_hash=existing["config_hash"],
                updated_at=existing["updated_at"],
                invalidated_modules=(),
            )
        return self.publish_policy(raw, expected_version=0)

    def publish_policy(
        self,
        raw_policy: dict[str, Any],
        expected_version: int | None = None,
    ) -> PolicySnapshot:
        policy_id = str(raw_policy.get("policy_id", "")).strip()
        if not policy_id:
            raise PolicyValidationError("policy_id 不能为空")

        existing = self.store.get_policy(policy_id)
        if expected_version is None:
            if "expected_version" in raw_policy and raw_policy["expected_version"] is not None:
                expected_version = int(raw_policy["expected_version"])
            else:
                expected_version = 0 if existing is None else int(existing["version"])

        next_ver = 1 if existing is None else existing["version"] + 1
        cfg = self.validate_and_build(raw_policy, version=next_ver)
        saved = self.store.save_policy_optimistic(
            policy_id=policy_id,
            payload=cfg.to_dict(),
            expected_version=expected_version,
            downstream_modules=DOWNSTREAM_DEPENDENT_MODULES,
        )
        rebuilt = self.validate_and_build(saved["payload"], version=saved["version"])
        return PolicySnapshot(
            policy=rebuilt,
            config_hash=saved["config_hash"],
            updated_at=saved["updated_at"],
            invalidated_modules=tuple(saved["invalidated_modules"]),
        )

    def get_active_policy(self, policy_id: str = "meadow_dawn_v1") -> PolicySnapshot:
        existing = self.store.get_policy(policy_id)
        if existing is None:
            raise PolicyValidationError(f"策略 {policy_id} 尚未初始化")
        cfg = self.validate_and_build(existing["payload"], version=existing["version"])
        computed_hash = compute_canonical_digest(cfg.to_dict())
        return PolicySnapshot(
            policy=cfg,
            config_hash=computed_hash if existing["config_hash"] == computed_hash else existing["config_hash"],
            updated_at=existing["updated_at"],
            invalidated_modules=(),
        )
