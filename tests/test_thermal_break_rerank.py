import tempfile
import unittest
from pathlib import Path

from hotair_meadow_rank.balloon_policy_vault import BalloonPolicyVaultService
from hotair_meadow_rank.balloon_policy_vault.contracts import parse_utc_epoch
from hotair_meadow_rank.meadow_ledger_store import MeadowLedgerStore
from hotair_meadow_rank.meadow_safety_ranker.contracts import ScoredMeadowCandidate
from hotair_meadow_rank.terrain_div_mix.contracts import DiversifiedMeadowItem
from hotair_meadow_rank.thermal_break_rerank import ThermalBreakRerankService


def _div_item(slot: int, mid: str, terrain: str, launch_utc: str, prob: float) -> DiversifiedMeadowItem:
    scored = ScoredMeadowCandidate(
        meadow_id=mid,
        name=mid,
        terrain=terrain,
        wind_sector="NE",
        launch_utc=launch_utc,
        launch_epoch=parse_utc_epoch(launch_utc),
        raw_logit=1.2,
        scaled_logit=1.0,
        calibrated_prob=prob,
        free_energy=-1.7,
        ood_rejected=False,
        reason_codes=(),
        relevance_label=2,
    )
    return DiversifiedMeadowItem(
        slot_index=slot,
        candidate=scored,
        diversity_adjusted_score=prob,
        shuffled_by_window=False,
        reason_codes=(),
    )


class TestThermalBreakRerank(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = MeadowLedgerStore(Path(self.tmpdir.name) / "thermal.sqlite")
        self.vault = BalloonPolicyVaultService(self.store)
        self.policy_snap = self.vault.publish_policy(
            {
                "policy_id": "meadow_dawn_v1",
                "temperature": 1.2,
                "ood_energy_threshold": -1.2,
                "max_consecutive_terrain": 2,
                "sliding_window_size": 4,
                "target_slots": 6,
                "terrain_quotas": {"valley": 0.4, "ridge": 0.25, "terrace": 0.2, "basin": 0.15},
                "wind_sector_cap": 3,
                "inversion_clearance_windows": [
                    {
                        "window_id": "basin_win_1",
                        "terrain": "basin",
                        "start_utc": "2026-06-15T06:00:00Z",
                        "end_utc": "2026-06-15T07:30:00Z",
                        "reason": "盆地逆温消散窗",
                    },
                    {
                        "window_id": "basin_win_2",
                        "terrain": "basin",
                        "start_utc": "2026-06-15T07:30:00Z",
                        "end_utc": "2026-06-15T08:30:00Z",
                        "reason": "紧邻次段盆地热流窗",
                    },
                ],
                "welford_eps": 1e-8,
            },
            expected_version=0,
        )
        self.reranker = ThermalBreakRerankService(store=self.store)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_half_open_window_boundaries(self) -> None:
        # 恰好等于 start_utc (06:00:00Z) 必须拦截；恰好等于两段合并终点 08:30:00Z 必须放行
        items = [
            _div_item(1, "B-START", "basin", "2026-06-15T06:00:00Z", 0.90),
            _div_item(2, "B-MID", "basin", "2026-06-15T07:30:00Z", 0.89),
            _div_item(3, "B-END", "basin", "2026-06-15T08:30:00Z", 0.88),
        ]
        res = self.reranker.rerank(items, self.policy_snap.policy, self.policy_snap.config_hash)
        self.assertEqual([x.meadow_id for x in res.final_items], ["B-END"])
        self.assertEqual([b.meadow_id for b in res.blocked_items], ["B-START", "B-MID"])

    def test_other_terrain_not_blocked_by_basin_window(self) -> None:
        items = [
            _div_item(1, "V-SAFE", "valley", "2026-06-15T06:30:00Z", 0.92),
            _div_item(2, "B-BLOCK", "basin", "2026-06-15T06:30:00Z", 0.91),
        ]
        res = self.reranker.rerank(items, self.policy_snap.policy, self.policy_snap.config_hash)
        self.assertEqual([x.meadow_id for x in res.final_items], ["V-SAFE"])
        self.assertEqual(res.blocked_items[0].reason_code, "THERMAL_BREAK_WINDOW_BLOCKED")

    def test_margin_seconds_positive_for_safe_candidates(self) -> None:
        items = [_div_item(1, "B-EARLY", "basin", "2026-06-15T05:30:00Z", 0.85)]
        res = self.reranker.rerank(items, self.policy_snap.policy, self.policy_snap.config_hash)
        self.assertEqual(res.final_items[0].margin_to_window_sec, 1800)

    def test_cache_invalidation_on_window_update(self) -> None:
        items = [_div_item(1, "V-TEST", "valley", "2026-06-15T06:15:00Z", 0.90)]
        r1 = self.reranker.rerank(items, self.policy_snap.policy, self.policy_snap.config_hash)
        self.assertTrue(r1.cache_recomputed)
        r2 = self.reranker.rerank(items, self.policy_snap.policy, self.policy_snap.config_hash)
        self.assertFalse(r2.cache_recomputed)

        new_pol = self.policy_snap.policy.to_dict()
        new_pol["inversion_clearance_windows"].append(
            {
                "window_id": "valley_fog",
                "terrain": "valley",
                "start_utc": "2026-06-15T06:00:00Z",
                "end_utc": "2026-06-15T07:00:00Z",
                "reason": "山谷大雾",
            }
        )
        snap2 = self.vault.publish_policy(new_pol, expected_version=1)
        r3 = self.reranker.rerank(items, snap2.policy, snap2.config_hash)
        self.assertTrue(r3.cache_recomputed)
        self.assertEqual(len(r3.final_items), 0)
        self.assertEqual(len(r3.blocked_items), 1)

    def test_empty_input_rerank(self) -> None:
        res = self.reranker.rerank([], self.policy_snap.policy, self.policy_snap.config_hash)
        self.assertEqual(len(res.final_items), 0)
        self.assertEqual(len(res.blocked_items), 0)

    def test_final_ranks_are_contiguous_from_one(self) -> None:
        items = [
            _div_item(1, "V1", "valley", "2026-06-15T05:30:00Z", 0.91),
            _div_item(2, "B1", "basin", "2026-06-15T06:10:00Z", 0.90),
            _div_item(3, "R1", "ridge", "2026-06-15T05:45:00Z", 0.89),
        ]
        res = self.reranker.rerank(items, self.policy_snap.policy, self.policy_snap.config_hash)
        self.assertEqual([x.final_rank for x in res.final_items], [1, 2])
        self.assertEqual([x.meadow_id for x in res.final_items], ["V1", "R1"])


if __name__ == "__main__":
    unittest.main()
