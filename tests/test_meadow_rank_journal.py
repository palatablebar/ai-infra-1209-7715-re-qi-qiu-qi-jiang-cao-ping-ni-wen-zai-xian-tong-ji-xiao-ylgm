import json
import tempfile
import unittest
from pathlib import Path

from hotair_meadow_rank.balloon_policy_vault import BalloonPolicyVaultService
from hotair_meadow_rank.meadow_ledger_store import MeadowLedgerStore
from hotair_meadow_rank.meadow_rank_journal import MeadowRankJournalService
from hotair_meadow_rank.thermal_break_rerank.contracts import (
    BlockedThermalCandidate,
    FinalMeadowRankItem,
    ThermalRerankResult,
)


def _policy_dict() -> dict:
    return {
        "policy_id": "meadow_dawn_v1",
        "temperature": 1.25,
        "ood_energy_threshold": -1.2,
        "max_consecutive_terrain": 2,
        "sliding_window_size": 4,
        "target_slots": 6,
        "terrain_quotas": {"valley": 0.4, "ridge": 0.25, "terrace": 0.2, "basin": 0.15},
        "wind_sector_cap": 3,
        "inversion_clearance_windows": [],
        "welford_eps": 1e-8,
    }


def _dummy_rerank(cfg_hash: str, empty: bool = False) -> ThermalRerankResult:
    finals = (
        ()
        if empty
        else (
            FinalMeadowRankItem(
                final_rank=1,
                meadow_id="MDW-1",
                name="草坪一号",
                terrain="valley",
                wind_sector="NE",
                launch_utc="2026-06-15T05:45:00Z",
                calibrated_prob=0.88,
                final_score=0.90,
                margin_to_window_sec=3600,
            ),
        )
    )
    return ThermalRerankResult(
        config_hash=cfg_hash,
        cache_recomputed=True,
        final_items=finals,
        blocked_items=(
            BlockedThermalCandidate(
                meadow_id="MDW-BLK",
                terrain="basin",
                launch_utc="2026-06-15T06:15:00Z",
                window_id="w1",
                window_interval="[06:00, 07:30)",
                reason_code="THERMAL_BREAK_WINDOW_BLOCKED",
                detail="逆温窗拦截",
            ),
        ),
    )


class TestMeadowRankJournal(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.store = MeadowLedgerStore(self.root / "journal.sqlite")
        self.vault = BalloonPolicyVaultService(self.store)
        self.snap = self.vault.publish_policy(_policy_dict(), expected_version=0)
        self.journal = MeadowRankJournalService(self.store)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_record_and_summarize_dispatch(self) -> None:
        receipt = self.journal.record_dispatch_result(
            dispatch_id="D-001",
            pilot_id="CAPT-01",
            policy_snapshot=self.snap,
            rerank_result=_dummy_rerank(self.snap.config_hash),
            prep_rejected=[],
            ood_rejected=[],
        )
        self.assertEqual(receipt.status, "DISPATCH_READY")
        self.assertEqual(receipt.storage_mode, "sqlite_wal")
        summary = self.journal.summarize_audit(self.snap)
        self.assertEqual(summary.total_records, 1)
        self.assertEqual(summary.invalidated_records, 0)

    def test_policy_update_marks_prior_dispatches_invalidated(self) -> None:
        self.journal.record_dispatch_result(
            dispatch_id="D-OLD",
            pilot_id="CAPT-02",
            policy_snapshot=self.snap,
            rerank_result=_dummy_rerank(self.snap.config_hash),
            prep_rejected=[],
            ood_rejected=[],
        )
        self.assertTrue(self.journal.is_journal_cache_valid(self.snap.config_hash))

        updated = _policy_dict()
        updated["temperature"] = 1.75
        snap2 = self.vault.publish_policy(updated, expected_version=1)
        self.assertFalse(self.journal.is_journal_cache_valid(self.snap.config_hash))
        summary = self.journal.summarize_audit(snap2)
        self.assertEqual(summary.invalidated_records, 1)

    def test_atomic_export_json_success(self) -> None:
        self.journal.record_dispatch_result(
            dispatch_id="D-EXP",
            pilot_id="CAPT-03",
            policy_snapshot=self.snap,
            rerank_result=_dummy_rerank(self.snap.config_hash),
            prep_rejected=[],
            ood_rejected=[],
        )
        out_file = self.root / "exports" / "audit.json"
        res = self.journal.export_snapshot(out_file, self.snap)
        self.assertTrue(res.persisted)
        self.assertTrue(out_file.is_file())
        parsed = json.loads(out_file.read_text(encoding="utf-8"))
        self.assertEqual(parsed["active_config_hash"], self.snap.config_hash)

    def test_unwritable_parent_file_fallback_on_store_and_export(self) -> None:
        # 用普通文件充当父路径，在容器 root 下也能稳定触发不可写退化保护
        blocker = self.root / "file_blocker"
        blocker.write_text("occupied", encoding="utf-8")

        fallback_store = MeadowLedgerStore(blocker / "nested.sqlite")
        self.assertTrue(fallback_store.is_memory_fallback)
        f_vault = BalloonPolicyVaultService(fallback_store)
        f_snap = f_vault.publish_policy(_policy_dict(), expected_version=0)
        f_journal = MeadowRankJournalService(fallback_store)
        rec = f_journal.record_dispatch_result(
            dispatch_id="D-MEM",
            pilot_id="CAPT-04",
            policy_snapshot=f_snap,
            rerank_result=_dummy_rerank(f_snap.config_hash),
            prep_rejected=[],
            ood_rejected=[],
        )
        self.assertEqual(rec.storage_mode, "memory")
        self.assertIn("STORAGE_FALLBACK_MEMORY", rec.reason_codes)

        export_res = f_journal.export_snapshot(blocker / "snap.json", f_snap)
        self.assertFalse(export_res.persisted)
        self.assertEqual(export_res.fallback_reason, "STORAGE_FALLBACK_MEMORY")

    def test_empty_final_items_records_dispatch_empty(self) -> None:
        rec = self.journal.record_dispatch_result(
            dispatch_id="D-EMP",
            pilot_id="CAPT-05",
            policy_snapshot=self.snap,
            rerank_result=_dummy_rerank(self.snap.config_hash, empty=True),
            prep_rejected=[],
            ood_rejected=[{"meadow_id": "O1"}],
        )
        self.assertEqual(rec.status, "DISPATCH_EMPTY")
        self.assertIn("OOD_METEO_REJECTED", rec.reason_codes)

    def test_stale_config_hash_mismatch_annotated(self) -> None:
        rec = self.journal.record_dispatch_result(
            dispatch_id="D-STALE",
            pilot_id="CAPT-06",
            policy_snapshot=self.snap,
            rerank_result=_dummy_rerank("outdated-hash-000"),
            prep_rejected=[],
            ood_rejected=[],
        )
        self.assertIn("STALE_CONFIG_RECOMPUTED", rec.reason_codes)


if __name__ == "__main__":
    unittest.main()
