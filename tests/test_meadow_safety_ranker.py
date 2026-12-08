import math
import tempfile
import unittest
from pathlib import Path

from hotair_meadow_rank.aeronaut_pref_prep import FEATURE_KEYS, PreparedCandidate
from hotair_meadow_rank.balloon_policy_vault import BalloonPolicyVaultService
from hotair_meadow_rank.inversion_welford_norm import InversionWelfordNormService
from hotair_meadow_rank.meadow_ledger_store import MeadowLedgerStore
from hotair_meadow_rank.meadow_safety_ranker import MeadowSafetyRankerService


def _prep_item(mid: str, vals: tuple[float, ...], terrain: str = "valley") -> PreparedCandidate:
    return PreparedCandidate(
        meadow_id=mid,
        name=mid,
        terrain=terrain,
        wind_sector="NE",
        launch_utc_norm="2026-06-15T05:50:00Z",
        launch_epoch=1781502600,
        features=dict(zip(FEATURE_KEYS, vals)),
        preference_bonus=0.2,
        load_penalty=0.0,
        relevance_label=2,
    )


class TestMeadowSafetyRanker(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.store = MeadowLedgerStore(Path(self.tmpdir.name) / "rank.sqlite")
        self.vault = BalloonPolicyVaultService(self.store)
        self.policy_snap = self.vault.publish_policy(
            {
                "policy_id": "meadow_dawn_v1",
                "temperature": 1.35,
                "ood_energy_threshold": -1.25,
                "max_consecutive_terrain": 2,
                "sliding_window_size": 4,
                "target_slots": 6,
                "terrain_quotas": {"valley": 0.4, "ridge": 0.25, "terrace": 0.2, "basin": 0.15},
                "wind_sector_cap": 3,
                "inversion_clearance_windows": [],
                "welford_eps": 1e-8,
            },
            expected_version=0,
        )
        self.norm = InversionWelfordNormService()
        seed_path = Path(__file__).resolve().parents[1] / "configs" / "meadow_seed.json"
        self.ref_stats = self.norm.load_reference_stats(seed_path)
        self.ranker = MeadowSafetyRankerService.from_seed_file(seed_path, store=self.store)

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_extreme_logits_no_nan(self) -> None:
        extreme = [500.0, 498.5, -500.0, 0.0]
        probs = self.ranker.stable_softmax(extreme, temperature=1.0)
        lse = self.ranker.stable_logsumexp(extreme)
        self.assertTrue(all(math.isfinite(p) for p in probs))
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertTrue(math.isfinite(lse))
        self.assertAlmostEqual(lse, 500.0 + math.log(1.0 + math.exp(-1.5)), places=7)

    def test_ood_free_energy_rejection(self) -> None:
        safe = _prep_item("SAFE-1", (1.65, 2.0, 0.23, 5.4, 2.1))
        ood = _prep_item("OOD-1", (-5.5, 20.0, 4.9, 0.2, 22.0))
        normed = self.norm.normalize_batch([safe, ood], locked_stats=self.ref_stats)
        batch = self.ranker.score_candidates(
            normed.items,
            policy=self.policy_snap.policy,
            config_hash=self.policy_snap.config_hash,
        )
        self.assertEqual([c.meadow_id for c in batch.accepted], ["SAFE-1"])
        self.assertEqual([c.meadow_id for c in batch.ood_rejected], ["OOD-1"])
        self.assertIn("OOD_METEO_REJECTED", batch.ood_rejected[0].reason_codes)

    def test_batch_invariance_consistency(self) -> None:
        target = _prep_item("TGT", (1.55, 2.3, 0.27, 5.1, 2.8))
        batch_extra = [
            target,
            _prep_item("E1", (1.2, 3.8, 0.41, 3.5, 4.9), "ridge"),
            _prep_item("E2", (1.8, 1.6, 0.19, 6.1, 1.5), "basin"),
            _prep_item("E3", (-4.2, 16.0, 4.1, 0.3, 18.0), "terrace"),
            _prep_item("E4", (1.45, 2.5, 0.30, 4.8, 3.2), "valley"),
            _prep_item("E5", (1.35, 2.9, 0.34, 4.4, 3.7), "ridge"),
            _prep_item("E6", (1.60, 2.1, 0.25, 5.2, 2.4), "terrace"),
            _prep_item("E7", (1.50, 2.4, 0.28, 4.9, 2.9), "basin"),
        ]
        solo_norm = self.norm.normalize_batch([target], locked_stats=self.ref_stats)
        solo_res = self.ranker.score_candidates(
            solo_norm.items, self.policy_snap.policy, self.policy_snap.config_hash
        )
        multi_norm = self.norm.normalize_batch(batch_extra, locked_stats=self.ref_stats)
        multi_res = self.ranker.score_candidates(
            multi_norm.items, self.policy_snap.policy, self.policy_snap.config_hash
        )
        solo_item = solo_res.accepted[0]
        multi_item = next(c for c in multi_res.accepted if c.meadow_id == "TGT")
        self.assertLess(abs(solo_item.calibrated_prob - multi_item.calibrated_prob), 1e-6)
        self.assertLess(abs(solo_item.raw_logit - multi_item.raw_logit), 1e-6)

    def test_cache_reused_then_invalidated_on_policy_change(self) -> None:
        safe = _prep_item("SAFE-CACHE", (1.65, 2.0, 0.23, 5.4, 2.1))
        normed = self.norm.normalize_batch([safe], locked_stats=self.ref_stats)
        first = self.ranker.score_candidates(
            normed.items, self.policy_snap.policy, self.policy_snap.config_hash
        )
        self.assertTrue(first.cache_recomputed)
        second = self.ranker.score_candidates(
            normed.items, self.policy_snap.policy, self.policy_snap.config_hash
        )
        self.assertFalse(second.cache_recomputed)

        new_snap = self.vault.publish_policy(
            {**self.policy_snap.policy.to_dict(), "temperature": 1.8},
            expected_version=1,
        )
        third = self.ranker.score_candidates(
            normed.items, new_snap.policy, new_snap.config_hash
        )
        self.assertTrue(third.cache_recomputed)

    def test_empty_input_returns_empty_batch(self) -> None:
        batch = self.ranker.score_candidates(
            [], self.policy_snap.policy, self.policy_snap.config_hash
        )
        self.assertEqual(len(batch.accepted), 0)
        self.assertEqual(len(batch.ood_rejected), 0)

    def test_temperature_scaling_tempers_extreme_confidence(self) -> None:
        p_hot = self.ranker.calibrate_binary_confidence(3.0, temperature=0.5)
        p_cal = self.ranker.calibrate_binary_confidence(3.0, temperature=1.8)
        self.assertGreater(p_hot, p_cal)
        self.assertTrue(0.5 < p_cal < 1.0)


if __name__ == "__main__":
    unittest.main()
