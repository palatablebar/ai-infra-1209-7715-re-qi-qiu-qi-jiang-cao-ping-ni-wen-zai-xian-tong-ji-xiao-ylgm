import json
import tempfile
import unittest
from pathlib import Path

from hotair_meadow_rank.cli import main as cli_main
from hotair_meadow_rank.pipeline import HotairMeadowPipeline
from hotair_meadow_rank.server import create_app


class TestHotairMeadowE2E(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmpdir.name) / "e2e.sqlite"
        self.project_root = Path(__file__).resolve().parents[1]

    def tearDown(self) -> None:
        self.tmpdir.cleanup()

    def test_full_pipeline_with_dawn_sample_data(self) -> None:
        pipe = HotairMeadowPipeline(db_path=self.db_path)
        res = pipe.run_sample_file("dawn_meadow_candidates.json")
        self.assertEqual(res["receipt"]["status"], "DISPATCH_READY")
        self.assertEqual(res["policy_version"], 1)
        # 晨露冷湖盆地 06:30:00Z 落入 [06:00, 07:30) 逆温窗必须被拦截；静风南盆 07:30:00Z 放行
        blocked_ids = {item["meadow_id"] for item in res["thermal_blocked"]}
        final_ids = {item["meadow_id"] for item in res["final_ranking"]}
        self.assertIn("MDW-BSN-01", blocked_ids)
        self.assertIn("MDW-BSN-02", final_ids)

    def test_degraded_sample_blocks_ood_sentinel_and_window_edge(self) -> None:
        pipe = HotairMeadowPipeline(db_path=self.db_path)
        res = pipe.run_sample_file("degraded_meteo_batch.json")
        self.assertEqual([x["meadow_id"] for x in res["prep_rejected"]], ["MDW-BAD-NA"])
        self.assertEqual([x["meadow_id"] for x in res["ood_rejected"]], ["MDW-OOD-99"])
        self.assertEqual([x["meadow_id"] for x in res["thermal_blocked"]], ["MDW-WIN-EDGE"])
        self.assertEqual([x["meadow_id"] for x in res["final_ranking"]], ["MDW-WIN-FREE"])

    def test_policy_change_invalidates_downstream(self) -> None:
        pipe = HotairMeadowPipeline(db_path=self.db_path)
        first = pipe.run_sample_file("dawn_meadow_candidates.json")
        self.assertTrue(first["cache_recomputed"]["safety_ranker"])
        second = pipe.run_sample_file("dawn_meadow_candidates.json")
        self.assertFalse(second["cache_recomputed"]["safety_ranker"])
        self.assertFalse(second["cache_recomputed"]["thermal_rerank"])

        rollout_path = self.project_root / "sample_data" / "policy_rollout_v2.json"
        rollout_raw = json.loads(rollout_path.read_text(encoding="utf-8"))
        pub = pipe.publish_policy(rollout_raw)
        self.assertEqual(pub["version"], 2)
        self.assertEqual(
            set(pub["invalidated_modules"]),
            {"meadow_safety_ranker", "thermal_break_rerank", "meadow_rank_journal"},
        )

        third = pipe.run_sample_file("dawn_meadow_candidates.json")
        self.assertTrue(third["cache_recomputed"]["safety_ranker"])
        self.assertTrue(third["cache_recomputed"]["thermal_rerank"])

    def test_http_dispatch_routes_and_conflict(self) -> None:
        dispatch = create_app(db_path=self.db_path)
        code, health = dispatch("GET", "/healthz", None)
        self.assertEqual(code, 200)
        self.assertEqual(health["policy_version"], 1)

        code, routes = dispatch("GET", "/routes", None)
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(routes["routes"]), 8)

        sample = json.loads(
            (self.project_root / "sample_data" / "dawn_meadow_candidates.json").read_text(encoding="utf-8")
        )
        code, run_res = dispatch("POST", "/api/dispatch/run", sample)
        self.assertEqual(code, 200)
        self.assertGreaterEqual(len(run_res["final_ranking"]), 5)

        rollout = json.loads(
            (self.project_root / "sample_data" / "policy_rollout_v2.json").read_text(encoding="utf-8")
        )
        code, _ = dispatch("POST", "/api/policy/publish", rollout)
        self.assertEqual(code, 200)
        # 重复以 expected_version=1 提交触发 409 乐观锁冲突
        code, err = dispatch("POST", "/api/policy/publish", rollout)
        self.assertEqual(code, 409)
        self.assertEqual(err["error"], "STALE_VERSION_CONFLICT")

    def test_cli_demo_and_degraded_commands(self) -> None:
        rc1 = cli_main(["--db", str(self.db_path), "demo"])
        self.assertEqual(rc1, 0)
        rc2 = cli_main(["--db", str(self.db_path), "degraded"])
        self.assertEqual(rc2, 0)
        rc3 = cli_main(["--db", str(self.db_path), "inspect"])
        self.assertEqual(rc3, 0)

    def test_idempotent_rerun_produces_identical_ranking(self) -> None:
        pipe = HotairMeadowPipeline(db_path=self.db_path)
        run1 = pipe.run_sample_file("dawn_meadow_candidates.json")
        run2 = pipe.run_sample_file("dawn_meadow_candidates.json")
        self.assertEqual(run1["final_ranking"], run2["final_ranking"])
        self.assertEqual(run1["quota_allocation"], run2["quota_allocation"])


if __name__ == "__main__":
    unittest.main()
