# 热气球起降草坪精排与地形打散及逆温窗重排引擎 设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：面向热气球起降草坪候选集的纯标准库精排与重排引擎，通过 SQLite WAL 持久化工件与配置哈希传播保持策略版本与推理结果一致。
- 目标场景：热气球飞行签派员在清晨起飞窗口前，对候选草坪执行气象安全精排、谷地坡面地形均衡打散与逆温消散禁飞窗拦截，输出可复现的草坪终排单。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `balloon_policy_vault` | 地形配额、逆温窗与校准参数版本库与乐观锁发布 | `CLI policy-publish` / `POST /api/policy/publish` | `src/hotair_meadow_rank/balloon_policy_vault/service.py` | `tests/test_balloon_policy_vault.py` |
| `aeronaut_pref_prep` | 飞行载荷与气象观测单位转换（节转米每秒、UTC 对齐） | `CLI prep` / `POST /api/prep/normalize` | `src/hotair_meadow_rank/aeronaut_pref_prep/service.py` | `tests/test_aeronaut_pref_prep.py` |
| `inversion_welford_norm` | Welford 单趟在线归约标准化与锁定基线转换 | `POST /api/features/normalize` | `src/hotair_meadow_rank/inversion_welford_norm/service.py` | `tests/test_inversion_welford_norm.py` |
| `meadow_safety_ranker` | 平移 Softmax 精排、温度缩放校准与自由能拒识 | `POST /api/rank/score` | `src/hotair_meadow_rank/meadow_safety_ranker/service.py` | `tests/test_meadow_safety_ranker.py` |
| `terrain_div_mix` | 滑动窗口地形打散与最大余额法槽位配额分配 | `POST /api/rerank/diversify` | `src/hotair_meadow_rank/terrain_div_mix/service.py` | `tests/test_terrain_div_mix.py` |
| `thermal_break_rerank` | 清晨逆温消散半开安全窗过滤与时序重排 | `POST /api/rerank/thermal` | `src/hotair_meadow_rank/thermal_break_rerank/service.py` | `tests/test_thermal_break_rerank.py` |
| `meadow_rank_journal` | 终排单审计账本、失效标记与原子快照导出 | `GET /api/journal/records` / `CLI inspect` | `src/hotair_meadow_rank/meadow_rank_journal/service.py` | `tests/test_meadow_rank_journal.py` |
| `balloon_ranking_eval` | 离线 NDCG、ECE 校准度与 FP64 参考偏差核对 | `POST /api/eval/report` / `CLI eval` | `src/hotair_meadow_rank/balloon_ranking_eval/service.py` | `tests/test_balloon_ranking_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 逆温禁飞窗起止时间端点 | 起止端点同时计入导致相邻时段重叠或漏拦 | 统一采用半开区间 `[start_utc, end_utc)` 判断 | `src/hotair_meadow_rank/thermal_break_rerank/service.py` | `tests/test_thermal_break_rerank.py::TestThermalBreakRerank::test_half_open_window_boundaries` |
| 地形配额比例舍入 | 各类别直接四舍五入导致终排总槽位多出或短少 | 采用最大余额法（Hamilton 方法）分配并断言总数守恒 | `src/hotair_meadow_rank/terrain_div_mix/service.py` | `tests/test_terrain_div_mix.py::TestTerrainDivMix::test_largest_remainder_quota_conservation` |
| 并发策略版本更新 | 旧版本客户端提交覆盖最新已发布策略 | SQLite 事务内校验单调 `version` 乐观锁，过期提交抛错拒绝 | `src/hotair_meadow_rank/balloon_policy_vault/service.py` | `tests/test_balloon_policy_vault.py::TestBalloonPolicyVault::test_stale_version_rejected` |
| 极端气象 Logits 溢出 | 直接指数运算产生 `inf` 或 `nan` | 减去局部最大 Logit 后再计算 `exp` 与对数和 | `src/hotair_meadow_rank/meadow_safety_ranker/service.py` | `tests/test_meadow_safety_ranker.py::TestMeadowSafetyRanker::test_extreme_logits_no_nan` |
| 高基准常量与零方差特征 | `E[x^2]-E[x]^2` 相消出现负方差或零方差除零 | 使用 Welford 单趟中心化递推并将 `eps` 置于根号内部 | `src/hotair_meadow_rank/inversion_welford_norm/service.py` | `tests/test_inversion_welford_norm.py::TestInversionWelfordNorm::test_catastrophic_cancellation_and_zero_var` |
| 分布外异常气象样本 | 未校准模型对极端乱流气象仍输出高置信放行 | 温度缩放降低 ECE 并计算自由能阈值，超限标记分布外拒识 | `src/hotair_meadow_rank/meadow_safety_ranker/service.py` | `tests/test_meadow_safety_ranker.py::TestMeadowSafetyRanker::test_ood_free_energy_rejection` |
| 单条与拼批推理差异 | 批内混合分布改变单草坪归一化特征与排序分 | 推理阶段锁定基准统计量，逐草坪独立特征归一化与打分 | `src/hotair_meadow_rank/meadow_safety_ranker/service.py` | `tests/test_meadow_safety_ranker.py::TestMeadowSafetyRanker::test_batch_invariance_consistency` |
| 策略变更后旧缓存失效 | 更新地形配额或逆温窗后下游沿用旧评分或重排缓存 | 计算规范化策略 `config_hash` 并广播失效下游缓存键 | `src/hotair_meadow_rank/meadow_rank_journal/service.py` | `tests/test_end_to_end.py::TestHotairMeadowE2E::test_policy_change_invalidates_downstream` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`balloon_policy_vault` 每次修改地形配额、逆温窗或温度参数都会递增版本号并更新 SHA-256 `config_hash`；`meadow_safety_ranker`、`thermal_break_rerank` 与 `meadow_rank_journal` 执行前校验当前 `config_hash`，一旦失配立即失效既有缓存并重新计算或标注失效状态。
- **幂等与确定性重放**：全链路不依赖无种子随机源；锁定基准统计量后，`batch=1` 逐条输入与 `batch=N` 混批输入的精排得分偏差严格小于 `1e-6`，同一批次重复持久化依据请求指纹保持状态幂等。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，不依赖外网模型权重、第三方数值库或外部数据库进程。
- 已知非目标范围：不包含实时雷达回波图像解析、空管 ADS-B 无线电接入以及图形化前端调度界面。
