"""热气球起降草坪精排标准库 HTTP JSON 服务。"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

from .balloon_policy_vault import PolicyValidationError
from .meadow_ledger_store import StaleVersionError
from .pipeline import DEFAULT_POLICY_PATH, DEFAULT_SEED_PATH, HotairMeadowPipeline

ROUTES_INDEX: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "服务健康检查"},
    {"method": "GET", "path": "/routes", "summary": "查看全部可用 JSON 接口列表"},
    {"method": "POST", "path": "/api/policy/publish", "summary": "发布地形配额与逆温窗新策略"},
    {"method": "POST", "path": "/api/prep/normalize", "summary": "飞行载荷与气象观测单位清洗"},
    {"method": "POST", "path": "/api/features/normalize", "summary": "Welford 逆温特征标准化"},
    {"method": "POST", "path": "/api/rank/score", "summary": "精排打分与自由能分布外拒识"},
    {"method": "POST", "path": "/api/rerank/diversify", "summary": "地形滑动打散与最大余额配额分配"},
    {"method": "POST", "path": "/api/rerank/thermal", "summary": "清晨逆温半开窗过滤重排"},
    {"method": "POST", "path": "/api/dispatch/run", "summary": "执行完整 8 模块草坪精排终排链路"},
    {"method": "GET", "path": "/api/journal/records", "summary": "查询账本记录与缓存失效状态"},
    {"method": "POST", "path": "/api/eval/report", "summary": "计算 NDCG/ECE 与参考精度校验"},
)


def create_app(
    db_path: str | Path | None = None,
    policy_path: str | Path | None = None,
    seed_path: str | Path | None = None,
) -> Callable[[str, str, dict[str, Any] | None], tuple[int, dict[str, Any]]]:
    effective_db = db_path or os.environ.get(
        "MEADOW_DB_PATH",
        str(Path(tempfile.gettempdir()) / "hotair_meadow_api.sqlite"),
    )
    pipe = HotairMeadowPipeline(
        db_path=effective_db,
        policy_path=policy_path or DEFAULT_POLICY_PATH,
        seed_path=seed_path or DEFAULT_SEED_PATH,
    )

    def dispatch(
        method: str,
        path: str,
        payload: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        clean_path = urlparse(path).path.rstrip("/") or "/"
        verb = method.upper()
        body = payload or {}

        try:
            if verb == "GET" and clean_path == "/healthz":
                snap = pipe.policy_vault.get_active_policy()
                return 200, {
                    "status": "ok",
                    "service": "hotair_meadow_rank",
                    "policy_version": snap.policy.version,
                    "config_hash": snap.config_hash,
                    "storage_mode": "memory" if pipe.store.is_memory_fallback else "sqlite_wal",
                }

            if verb == "GET" and clean_path == "/routes":
                return 200, {"routes": list(ROUTES_INDEX)}

            if verb == "GET" and clean_path == "/api/journal/records":
                return 200, pipe.inspect_journal()

            if verb == "POST" and clean_path == "/api/policy/publish":
                return 200, pipe.publish_policy(body)

            if verb == "POST" and clean_path == "/api/prep/normalize":
                res = pipe.pref_prep.prepare_batch(body)
                return 200, {
                    "context": res.context.to_dict(),
                    "prepared_count": len(res.prepared),
                    "rejected": [
                        {"meadow_id": r.meadow_id, "reason_code": r.reason_code, "detail": r.detail}
                        for r in res.rejected
                    ],
                }

            if verb == "POST" and clean_path == "/api/features/normalize":
                prep = pipe.pref_prep.prepare_batch(body)
                norm = pipe.welford_norm.normalize_batch(
                    prep.prepared,
                    locked_stats=pipe.reference_stats,
                )
                return 200, {
                    "normalized": [
                        {
                            "meadow_id": item.source.meadow_id,
                            "vector": item.normalized_features,
                            "clamped": list(item.zero_var_clamped_keys),
                        }
                        for item in norm.items
                    ],
                    "diagnostic_codes": list(norm.diagnostic_codes),
                }

            if verb == "POST" and clean_path == "/api/rank/score":
                snap = pipe.policy_vault.get_active_policy()
                prep = pipe.pref_prep.prepare_batch(body)
                norm = pipe.welford_norm.normalize_batch(
                    prep.prepared,
                    locked_stats=pipe.reference_stats,
                    eps_override=snap.policy.welford_eps,
                )
                scored = pipe.safety_ranker.score_candidates(
                    norm.items,
                    policy=snap.policy,
                    config_hash=snap.config_hash,
                )
                return 200, {
                    "config_hash": scored.config_hash,
                    "accepted": [c.to_dict() for c in scored.accepted],
                    "ood_rejected": [c.to_dict() for c in scored.ood_rejected],
                }

            if verb == "POST" and clean_path == "/api/rerank/diversify":
                snap = pipe.policy_vault.get_active_policy()
                prep = pipe.pref_prep.prepare_batch(body)
                norm = pipe.welford_norm.normalize_batch(prep.prepared, locked_stats=pipe.reference_stats)
                scored = pipe.safety_ranker.score_candidates(
                    norm.items, policy=snap.policy, config_hash=snap.config_hash
                )
                plan = pipe.terrain_div.diversify(
                    scored.accepted, policy=snap.policy, config_hash=snap.config_hash
                )
                return 200, {
                    "quota_allocation": plan.quota_allocation.to_dict(),
                    "ranked_items": [it.to_dict() for it in plan.ranked_items],
                    "shuffle_count": plan.shuffle_count,
                }

            if verb == "POST" and clean_path == "/api/rerank/thermal":
                snap = pipe.policy_vault.get_active_policy()
                prep = pipe.pref_prep.prepare_batch(body)
                norm = pipe.welford_norm.normalize_batch(prep.prepared, locked_stats=pipe.reference_stats)
                scored = pipe.safety_ranker.score_candidates(
                    norm.items, policy=snap.policy, config_hash=snap.config_hash
                )
                plan = pipe.terrain_div.diversify(
                    scored.accepted, policy=snap.policy, config_hash=snap.config_hash
                )
                reranked = pipe.thermal_rerank.rerank(
                    plan.ranked_items, policy=snap.policy, config_hash=snap.config_hash
                )
                return 200, {
                    "config_hash": reranked.config_hash,
                    "final_items": [it.to_dict() for it in reranked.final_items],
                    "blocked_items": [it.to_dict() for it in reranked.blocked_items],
                }

            if verb == "POST" and clean_path == "/api/dispatch/run":
                return 200, pipe.run_dispatch(body)

            if verb == "POST" and clean_path == "/api/eval/report":
                snap = pipe.policy_vault.get_active_policy()
                prep = pipe.pref_prep.prepare_batch(body)
                norm = pipe.welford_norm.normalize_batch(prep.prepared, locked_stats=pipe.reference_stats)
                scored = pipe.safety_ranker.score_candidates(
                    norm.items, policy=snap.policy, config_hash=snap.config_hash
                )
                report = pipe.evaluator.evaluate_scored_candidates(scored.accepted, k=snap.policy.target_slots)
                return 200, report.to_dict()

            return 404, {"error": "ROUTE_NOT_FOUND", "path": clean_path, "method": verb}

        except StaleVersionError as exc:
            return 409, {"error": "STALE_VERSION_CONFLICT", "detail": str(exc)}
        except (PolicyValidationError, ValueError, KeyError) as exc:
            return 400, {"error": "INVALID_REQUEST", "detail": str(exc)}

    return dispatch


def serve_forever(
    host: str = "0.0.0.0",
    port: int = 8000,
    db_path: str | Path | None = None,
) -> None:
    app_dispatch = create_app(db_path=db_path)

    class MeadowHandler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:  # noqa: N802
            status, body = app_dispatch("GET", self.path, None)
            self._send_json(status, body)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                payload = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": "BAD_JSON", "detail": str(exc)})
                return
            status, body = app_dispatch("POST", self.path, payload)
            self._send_json(status, body)

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

    server = ThreadingHTTPServer((host, port), MeadowHandler)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="热气球起降草坪精排 HTTP 服务")
    parser.add_argument("--host", default=os.environ.get("MEADOW_HTTP_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("MEADOW_HTTP_PORT", "8000")))
    parser.add_argument("--db", default=os.environ.get("MEADOW_DB_PATH"))
    args = parser.parse_args(argv)
    serve_forever(host=args.host, port=args.port, db_path=args.db)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
