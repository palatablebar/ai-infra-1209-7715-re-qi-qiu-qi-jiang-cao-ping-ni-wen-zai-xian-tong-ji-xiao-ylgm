import tempfile
import unittest
from pathlib import Path

from hotair_meadow_rank.balloon_policy_vault import (
    BalloonPolicyVaultService,
    PolicyValidationError,
)
from hotair_meadow_rank.meadow_ledger_store import MeadowLedgerStore, StaleVersionError


def _base_policy_dict() -> dict:
    return {
        "policy_id": "meadow_dawn_v1",
        "temperature": 1.30,
        "ood_energy_threshold": -1.25,
        "max_consecutive_terrain": 2,
        "sliding_window_size": 4,
        "target_slots": 8,
        "terrain_quotas": {"valley": 0.4, "ridge": 0.25, "terrace": 0.2, "basin": 0.15},
        "wind_sector_cap": 3,
        "inversion_clearance_windows": [
            {
                "window_id": "win_a",
                "terrain": "basin",
                "start_utc": "2026-06-15T06:00:00Z",
                "end_utc": "2026-06-15T07:30:00Z",
                "reason": "清晨逆温",
            }
        ],
        "welford_eps": 1e-8,
    }


class TestBalloonPolicyVault(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "vault.sqlite"
        self.store = MeadowLedgerStore(self.db_path)
        self.vault = BalloonPolicyVaultService(self.store)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_publish_initial_and_increment_version(self) -> None:
        snap1 = self.vault.publish_policy(_base_policy_dict(), expected_version=0)
        self.assertEqual(snap1.policy.version, 1)
        self.assertEqual(len(snap1.config_hash), 16)

        updated = _base_policy_dict()
        updated["temperature"] = 1.05
        snap2 = self.vault.publish_policy(updated, expected_version=1)
        self.assertEqual(snap2.policy.version, 2)
        self.assertNotEqual(snap1.config_hash, snap2.config_hash)

    def test_stale_version_rejected(self) -> None:
        self.vault.publish_policy(_base_policy_dict(), expected_version=0)
        v2_payload = _base_policy_dict()
        v2_payload["target_slots"] = 6
        self.vault.publish_policy(v2_payload, expected_version=1)

        stale_payload = _base_policy_dict()
        stale_payload["target_slots"] = 10
        with self.assertRaises(StaleVersionError):
            self.vault.publish_policy(stale_payload, expected_version=1)

    def test_adjacent_half_open_windows_allowed(self) -> None:
        raw = _base_policy_dict()
        raw["inversion_clearance_windows"].append(
            {
                "window_id": "win_b",
                "terrain": "basin",
                "start_utc": "2026-06-15T07:30:00Z",
                "end_utc": "2026-06-15T08:45:00Z",
                "reason": "紧邻下一时段",
            }
        )
        snap = self.vault.publish_policy(raw, expected_version=0)
        self.assertEqual(len(snap.policy.inversion_clearance_windows), 2)

    def test_overlapping_windows_same_terrain_rejected(self) -> None:
        raw = _base_policy_dict()
        raw["inversion_clearance_windows"].append(
            {
                "window_id": "win_overlap",
                "terrain": "basin",
                "start_utc": "2026-06-15T07:00:00Z",
                "end_utc": "2026-06-15T08:00:00Z",
                "reason": "重叠时段",
            }
        )
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(raw, expected_version=0)

    def test_quota_sum_must_equal_one(self) -> None:
        raw = _base_policy_dict()
        raw["terrain_quotas"] = {"valley": 0.5, "ridge": 0.2}
        with self.assertRaises(PolicyValidationError):
            self.vault.publish_policy(raw, expected_version=0)

    def test_publish_invalidates_downstream_module_caches(self) -> None:
        snap1 = self.vault.publish_policy(_base_policy_dict(), expected_version=0)
        self.store.write_module_cache("meadow_safety_ranker", snap1.config_hash, {"ok": True})
        self.store.write_module_cache("thermal_break_rerank", snap1.config_hash, {"ok": True})
        self.assertIsNotNone(self.store.read_module_cache("meadow_safety_ranker", snap1.config_hash))

        updated = _base_policy_dict()
        updated["temperature"] = 1.6
        snap2 = self.vault.publish_policy(updated, expected_version=1)
        self.assertIn("meadow_safety_ranker", snap2.invalidated_modules)
        self.assertIn("thermal_break_rerank", snap2.invalidated_modules)
        self.assertIsNone(self.store.read_module_cache("meadow_safety_ranker", snap1.config_hash))
        self.assertIsNone(self.store.read_module_cache("thermal_break_rerank", snap1.config_hash))


if __name__ == "__main__":
    unittest.main()
