import unittest

from hotair_meadow_rank.balloon_ranking_eval import (
    BalloonRankingEvalService,
    EvalSampleRecord,
)


class TestBalloonRankingEval(unittest.TestCase):
    def setUp(self) -> None:
        self.evaluator = BalloonRankingEvalService()

    def test_softmax_parity_against_decimal_oracle(self) -> None:
        logits = [120.5, 118.2, -45.0, 500.0, 499.1, -300.0]
        parity = self.evaluator.verify_softmax_against_decimal_oracle(
            logits, temperature=1.35, atol=1e-6
        )
        self.assertTrue(parity.passed)
        self.assertLess(parity.max_abs_error, 1e-6)
        self.assertLess(parity.sum_deviation, 1e-6)

    def test_empty_relevant_set_safe_zero(self) -> None:
        samples = [
            EvalSampleRecord("M1", "valley", 0.2, 0.2, relevance_label=0, is_safe=0),
            EvalSampleRecord("M2", "ridge", 0.1, 0.1, relevance_label=0, is_safe=0),
        ]
        report = self.evaluator.evaluate_samples(samples, k=5)
        self.assertEqual(report.status_code, "EMPTY_RELEVANT_SET")
        self.assertEqual(report.ndcg_at_k, 0.0)
        self.assertEqual(report.positive_count, 0)

    def test_empty_candidate_list_safe_status(self) -> None:
        report = self.evaluator.evaluate_samples([], k=5)
        self.assertEqual(report.status_code, "EMPTY_CANDIDATE_LIST")
        self.assertEqual(report.sample_count, 0)

    def test_ideal_ranking_has_ndcg_one(self) -> None:
        samples = [
            EvalSampleRecord("M1", "valley", 0.90, 0.98, relevance_label=3, is_safe=1),
            EvalSampleRecord("M2", "ridge", 0.78, 0.92, relevance_label=2, is_safe=1),
            EvalSampleRecord("M3", "terrace", 0.35, 0.40, relevance_label=1, is_safe=0),
            EvalSampleRecord("M4", "basin", 0.15, 0.20, relevance_label=0, is_safe=0),
        ]
        report = self.evaluator.evaluate_samples(samples, k=4)
        self.assertEqual(report.status_code, "EVAL_OK")
        self.assertAlmostEqual(report.ndcg_at_k, 1.0, places=6)

    def test_ece_calibration_improvement(self) -> None:
        # 未校准概率过度自信（0.95 对实际 0.5 命中），校准后接近真实频率
        samples = [
            EvalSampleRecord("A1", "valley", 0.52, 0.95, 2, 1),
            EvalSampleRecord("A2", "ridge", 0.48, 0.94, 0, 0),
            EvalSampleRecord("A3", "terrace", 0.51, 0.96, 2, 1),
            EvalSampleRecord("A4", "basin", 0.49, 0.93, 0, 0),
        ]
        report = self.evaluator.evaluate_samples(samples, k=4)
        self.assertLess(report.ece_calibrated, report.ece_uncalibrated)

    def test_terrain_entropy_maximized_when_balanced(self) -> None:
        balanced = self.evaluator.compute_terrain_entropy(["valley", "ridge", "terrace", "basin"])
        skewed = self.evaluator.compute_terrain_entropy(["valley", "valley", "valley", "ridge"])
        self.assertAlmostEqual(balanced, 2.0, places=6)
        self.assertGreater(balanced, skewed)


if __name__ == "__main__":
    unittest.main()
