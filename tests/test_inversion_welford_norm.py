import math
import unittest

from hotair_meadow_rank.aeronaut_pref_prep import FEATURE_KEYS, PreparedCandidate
from hotair_meadow_rank.inversion_welford_norm import InversionWelfordNormService


def _make_cand(mid: str, values: tuple[float, ...]) -> PreparedCandidate:
    return PreparedCandidate(
        meadow_id=mid,
        name=mid,
        terrain="valley",
        wind_sector="NE",
        launch_utc_norm="2026-06-15T06:00:00Z",
        launch_epoch=1781503200,
        features=dict(zip(FEATURE_KEYS, values)),
        preference_bonus=0.0,
        load_penalty=0.0,
        relevance_label=2,
    )


class TestInversionWelfordNorm(unittest.TestCase):
    def setUp(self) -> None:
        self.norm = InversionWelfordNormService(eps=1e-8)

    def test_catastrophic_cancellation_and_zero_var(self) -> None:
        # 均值为 1e8 + 微小扰动：朴素 E[x^2] - E[x]^2 在 float64 下会产生灾难性抵消误差甚至负值
        shifted = [1e8 + 0.1, 1e8 + 0.2, 1e8 + 0.3, 1e8 + 0.4]
        stat = self.norm.fit_welford_series("lapse_rate_c_per_100m", shifted)
        self.assertAlmostEqual(stat.mean, 1e8 + 0.25, places=6)
        self.assertAlmostEqual(stat.variance, 0.0125, places=6)
        self.assertGreater(stat.variance, 0.0)

        # 全常数特征行不能除零产生 NaN
        const_stat = self.norm.fit_welford_series("slope_deg", [3.0, 3.0, 3.0, 3.0])
        self.assertEqual(const_stat.variance, 0.0)
        z, clamped = self.norm.normalize_value(3.0, const_stat)
        self.assertTrue(clamped)
        self.assertTrue(math.isfinite(z))
        self.assertEqual(z, 0.0)

    def test_parallel_merge_matches_single_pass(self) -> None:
        full = [1.2, 1.5, 1.8, 2.1, 0.9, 1.4, 2.4]
        s_all = self.norm.fit_welford_series("lapse_rate_c_per_100m", full)
        s_left = self.norm.fit_welford_series("lapse_rate_c_per_100m", full[:3])
        s_right = self.norm.fit_welford_series("lapse_rate_c_per_100m", full[3:])
        merged = self.norm.merge_welford_stats(s_left, s_right)
        self.assertEqual(merged.count, s_all.count)
        self.assertAlmostEqual(merged.mean, s_all.mean, places=12)
        self.assertAlmostEqual(merged.variance, s_all.variance, places=12)

    def test_locked_stats_guarantee_batch_invariance(self) -> None:
        ref_cands = [
            _make_cand("R1", (1.4, 2.1, 0.25, 5.0, 2.5)),
            _make_cand("R2", (1.7, 3.0, 0.35, 4.2, 3.8)),
        ]
        locked = self.norm.fit_from_candidates(ref_cands)
        target = _make_cand("T1", (1.55, 2.4, 0.29, 4.7, 3.1))
        outlier = _make_cand("O1", (-8.0, 25.0, 6.0, 0.1, 20.0))

        solo = self.norm.normalize_batch([target], locked_stats=locked)
        mixed = self.norm.normalize_batch([target, outlier], locked_stats=locked)
        self.assertEqual(solo.items[0].normalized_vector(), mixed.items[0].normalized_vector())

    def test_eps_inside_sqrt_prevents_blowup(self) -> None:
        stat = self.norm.fit_welford_series("shear_index", [0.3, 0.3, 0.3])
        z, clamped = self.norm.normalize_value(0.3001, stat, eps_override=1e-8)
        self.assertTrue(clamped)
        self.assertAlmostEqual(z, 0.0001 / math.sqrt(1e-8), places=6)

    def test_non_finite_input_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.norm.fit_welford_series("slope_deg", [1.0, float("nan"), 2.0])

    def test_diagnostic_code_reported_on_constant_batch(self) -> None:
        cands = [
            _make_cand("C1", (1.5, 2.0, 0.3, 4.5, 3.0)),
            _make_cand("C2", (1.5, 2.0, 0.3, 4.5, 3.0)),
        ]
        res = self.norm.normalize_batch(cands)
        self.assertIn("ZERO_VARIANCE_CLAMPED", res.diagnostic_codes)


if __name__ == "__main__":
    unittest.main()
