import unittest

from hotair_meadow_rank.balloon_policy_vault.contracts import MeadowPolicyConfig
from hotair_meadow_rank.meadow_safety_ranker.contracts import ScoredMeadowCandidate
from hotair_meadow_rank.terrain_div_mix import TerrainDivMixService


def _scored(mid: str, terrain: str, wind: str, prob: float) -> ScoredMeadowCandidate:
    return ScoredMeadowCandidate(
        meadow_id=mid,
        name=mid,
        terrain=terrain,
        wind_sector=wind,
        launch_utc="2026-06-15T05:45:00Z",
        launch_epoch=1781502300,
        raw_logit=prob * 2.0,
        scaled_logit=prob * 1.5,
        calibrated_prob=prob,
        free_energy=-1.8,
        ood_rejected=False,
        reason_codes=(),
        relevance_label=2,
    )


def _policy(slots: int = 8, max_consec: int = 2) -> MeadowPolicyConfig:
    return MeadowPolicyConfig(
        policy_id="test_div",
        version=1,
        temperature=1.2,
        ood_energy_threshold=-1.2,
        max_consecutive_terrain=max_consec,
        sliding_window_size=4,
        target_slots=slots,
        terrain_quotas={"valley": 0.35, "ridge": 0.25, "terrace": 0.25, "basin": 0.15},
        wind_sector_cap=2,
        inversion_clearance_windows=(),
        welford_eps=1e-8,
    )


class TestTerrainDivMix(unittest.TestCase):
    def setUp(self) -> None:
        self.service = TerrainDivMixService()

    def test_largest_remainder_quota_conservation(self) -> None:
        # 7 个槽位按 0.35 / 0.25 / 0.25 / 0.15 分配，直接 round() 会出现合计不等于 7 的尾差
        weights = {"valley": 0.35, "ridge": 0.25, "terrace": 0.25, "basin": 0.15}
        for total in (5, 7, 8, 10, 13):
            alloc = self.service.allocate_quotas_largest_remainder(total, weights)
            self.assertEqual(sum(alloc.quotas_by_terrain.values()), total)
            self.assertTrue(all(v >= 0 for v in alloc.quotas_by_terrain.values()))

    def test_prevents_consecutive_same_terrain(self) -> None:
        cands = [
            _scored("V1", "valley", "N", 0.95),
            _scored("V2", "valley", "NE", 0.93),
            _scored("V3", "valley", "E", 0.91),
            _scored("R1", "ridge", "SE", 0.85),
            _scored("T1", "terrace", "S", 0.84),
            _scored("B1", "basin", "SW", 0.80),
        ]
        plan = self.service.diversify(cands, _policy(slots=6, max_consec=1), "cfg-hash-1")
        terrains = [item.candidate.terrain for item in plan.ranked_items]
        for idx in range(len(terrains) - 1):
            self.assertNotEqual(terrains[idx], terrains[idx + 1])

    def test_wind_sector_cap_in_sliding_window(self) -> None:
        cands = [
            _scored("A1", "valley", "NE", 0.95),
            _scored("A2", "ridge", "NE", 0.94),
            _scored("A3", "terrace", "NE", 0.93),
            _scored("B1", "basin", "SW", 0.82),
            _scored("B2", "valley", "W", 0.80),
        ]
        plan = self.service.diversify(cands, _policy(slots=5, max_consec=2), "cfg-hash-2")
        first_three_sectors = [it.candidate.wind_sector for it in plan.ranked_items[:3]]
        self.assertLessEqual(first_three_sectors.count("NE"), 2)

    def test_shuffles_and_marks_reason_code(self) -> None:
        cands = [
            _scored("V1", "valley", "N", 0.96),
            _scored("V2", "valley", "E", 0.95),
            _scored("R1", "ridge", "S", 0.88),
        ]
        plan = self.service.diversify(cands, _policy(slots=3, max_consec=1), "cfg-hash-3")
        self.assertGreaterEqual(plan.shuffle_count, 1)
        self.assertTrue(
            any("TERRAIN_WINDOW_SHUFFLED" in it.reason_codes for it in plan.ranked_items)
        )

    def test_empty_candidates_handled(self) -> None:
        plan = self.service.diversify([], _policy(slots=6), "cfg-hash-empty")
        self.assertEqual(len(plan.ranked_items), 0)
        self.assertEqual(plan.quota_allocation.total_slots, 0)

    def test_invalid_weight_sum_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.service.allocate_quotas_largest_remainder(5, {"valley": 0.0, "ridge": 0.0})


if __name__ == "__main__":
    unittest.main()
