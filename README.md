> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 热气球起降草坪精排与地形打散及逆温窗重排引擎 (`hotair_meadow_rank`)

面向热气球飞行签派员的纯 Python 3.11 标准库起降草坪精排后端服务。系统结合清晨逆温层气象观测、草坪地形多样性配额与半开安全时间窗过滤，生成可审计的起降草坪终排单。

## 目录结构

- `configs/`：策略阈值配置（`meadow_policy.json`）与参考基线统计种子（`meadow_seed.json`）
- `src/hotair_meadow_rank/`：
  - `meadow_ledger_store.py`：SQLite WAL 持久化、乐观锁版本校验与原子 JSON 导出
  - `balloon_policy_vault/`：地形配额、逆温半开窗与校准超参版本管理
  - `aeronaut_pref_prep/`：飞行员载荷偏好与气象单位统一归一化
  - `inversion_welford_norm/`：Welford 单趟在线归约标准化与推理态统计量锁定
  - `meadow_safety_ranker/`：数值稳定平移 Softmax、温度缩放校准与自由能分布外拒识
  - `terrain_div_mix/`：滑动窗口地形打散与最大余额法配额槽位分配
  - `thermal_break_rerank/`：清晨逆温消散半开区间 `[start, end)` 重排拦截
  - `meadow_rank_journal/`：终排单审计记录与配置指纹失效传播
  - `balloon_ranking_eval/`：NDCG@K、ECE 校准误差与参考误差对账评测
  - `pipeline.py`、`cli.py`、`server.py`：多阶段串联、CLI 入口与 HTTP JSON 服务
- `sample_data/`：常规清晨排班、换版失效与异常退化草坪候选数据
- `docs/`：`DESIGN.md`（架构与一致性设计）与 `SPEC.md`（契约与数值规格）
- `tests/`：独立子包单元测试与端到端回归测试

## 快速运行

```bash
# 运行全部单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行常规全流程演示
PYTHONPATH=src python3 -m hotair_meadow_rank.cli demo

# 运行异常/退化数据防护演示
PYTHONPATH=src python3 -m hotair_meadow_rank.cli degraded

# 启动标准库 HTTP JSON 服务（默认监听 8000，容器映射 20215）
PYTHONPATH=src python3 -m hotair_meadow_rank.server --host 0.0.0.0 --port 8000
```

## 容器启动

```bash
docker compose up --build -d
curl -s http://127.0.0.1:20215/healthz
curl -s http://127.0.0.1:20215/routes
```
