"""热气球起降草坪精排命令行入口。"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Sequence

from .pipeline import DEFAULT_POLICY_PATH, DEFAULT_SEED_PATH, HotairMeadowPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hotair-meadow-rank",
        description="热气球起降草坪精排与地形打散及逆温窗重排命令行工具",
    )
    parser.add_argument(
        "--db",
        default=os.environ.get(
            "MEADOW_DB_PATH",
            str(Path(tempfile.gettempdir()) / "hotair_meadow_cli.sqlite"),
        ),
        help="SQLite 账本文件路径",
    )
    parser.add_argument("--policy", default=str(DEFAULT_POLICY_PATH), help="默认策略 JSON 路径")
    parser.add_argument("--seed", default=str(DEFAULT_SEED_PATH), help="基线统计种子 JSON 路径")

    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="运行清晨草坪候选全链路精排演示")
    sub.add_parser("degraded", help="运行畸形气象特征与逆温半开窗退化演示")

    pub = sub.add_parser("policy-publish", help="发布新版本地形配额与逆温窗策略")
    pub.add_argument("policy_file", help="待发布策略 JSON 文件路径")

    sub.add_parser("inspect", help="查看当前策略版本、缓存失效状态与终排单账本")

    ev = sub.add_parser("eval", help="运行指定样本集的离线精排与参考对账评测")
    ev.add_argument("sample_file", nargs="?", default="dawn_meadow_candidates.json")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    pipe = HotairMeadowPipeline(db_path=args.db, policy_path=args.policy, seed_path=args.seed)

    if args.command == "demo":
        result = pipe.run_sample_file("dawn_meadow_candidates.json")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "degraded":
        result = pipe.run_sample_file("degraded_meteo_batch.json")
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.command == "policy-publish":
        raw = json.loads(Path(args.policy_file).read_text(encoding="utf-8"))
        out = pipe.publish_policy(raw)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "inspect":
        out = pipe.inspect_journal()
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0

    if args.command == "eval":
        sample_path = Path(args.sample_file)
        if not sample_path.is_file():
            sample_path = Path(__file__).resolve().parents[2] / "sample_data" / args.sample_file
        payload = json.loads(sample_path.read_text(encoding="utf-8"))
        out = pipe.run_dispatch(payload)
        parity = pipe.evaluator.verify_softmax_against_decimal_oracle(
            [item["calibrated_prob"] for item in out["final_ranking"]],
            temperature=1.0,
        )
        print(
            json.dumps(
                {
                    "evaluation": out["evaluation"],
                    "softmax_parity": {
                        "passed": parity.passed,
                        "max_abs_error": parity.max_abs_error,
                        "length": parity.length,
                    },
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
