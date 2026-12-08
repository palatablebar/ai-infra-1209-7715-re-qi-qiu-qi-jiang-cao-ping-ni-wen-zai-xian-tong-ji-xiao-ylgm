# 热气球起降草坪精排引擎 接口与数值规格说明

## 1. 输入数据与单位契约

每条候选草坪观测记录包含以下字段（结构定义见 `aeronaut_pref_prep/contracts.py`）：
- `meadow_id`: 非空字符串，草坪唯一编号（如 `MDW-VAL-01`）。
- `terrain`: 地形分类枚举，取值 `valley` | `ridge` | `terrace` | `basin`。
- `wind_sector`: 风向 8 方位扇区编码（`N`, `NE`, `E`, `SE`, `S`, `SW`, `W`, `NW`）。
- `launch_utc`: ISO-8601 UTC 时间戳（支持 `Z` 或 `+08:00` 等偏移，统一归一至 UTC 秒级比较）。
- 5 维气象与场地连续特征（缺失或异常哨兵值 `-999`, `N/A`, `NaN` 时由前置归一化捕获原因码）：
  1. `lapse_rate_c_per_100m`: 逆温垂直温差梯度（摄氏度/百米）。
  2. `surface_wind_mps`: 地表风速（米/秒；若输入字段为 `surface_wind_knots`，按 `1 kt = 0.514444 m/s` 换算）。
  3. `shear_index`: 低空风切变指数（无量纲）。
  4. `dewpoint_spread_c`: 温度露点差（摄氏度）。
  5. `slope_deg`: 起降场地坡度角（度）。

## 2. 数值稳定与概率校准公式

### 2.1 Welford 在线方差归一化
给定参考样本序列 $x_1, \dots, x_n$，使用单趟递推维护计数 $n$、均值 $\mu$ 与二阶中心矩 $M_2$：
$$\delta = x_i - \mu_{i-1}, \quad \mu_i = \mu_{i-1} + \frac{\delta}{i}, \quad M_{2,i} = M_{2,i-1} + \delta(x_i - \mu_i)$$
方差 $\sigma^2 = \frac{M_2}{\max(n, 1)}$。推理时使用锁定统计量做单样本独立变换：
$$\hat{x} = \frac{x - \mu}{\sqrt{\max(\sigma^2, 0.0) + \varepsilon}}, \quad \varepsilon = 10^{-8}$$

### 2.2 平移 Softmax、温度缩放与自由能拒识
给定各草坪线性安全打分 $z_i$ 与温度参数 $T > 0$，令 $m = \max_j (z_j / T)$：
$$p_i = \frac{\exp(z_i / T - m)}{\sum_j \exp(z_j / T - m)}$$
全序列对数配分函数为 $\text{LSE}(z/T) = m + \ln \sum_j \exp(z_j / T - m)$。
相对 FP64 参考基线的最大绝对概率误差容限：$\text{atol} < 10^{-6}$。
单个候选的自由能定义为 $E(x) = -T \cdot \ln(1 + \exp(z / T))$（或等价多维类对数和能量 $-T \cdot \text{LogSumExp}(\text{band\_logits} / T)$）；当 $E(x) > \tau_{\text{ood}}$ 时触发分布外拒识标记 `OOD_METEO_REJECTED`。

## 3. 配额守恒与半开时间窗规则

- **最大余额法（Hamilton 方法）**：给定总目标槽位 $K$ 与地形配额权重 $w_t$（$\sum w_t = 1$），先取向下取整基础配额 $q_t = \lfloor K \cdot w_t \rfloor$，再按小数余额 $K \cdot w_t - q_t$ 降序依次补齐余数 $K - \sum q_t$，确保 $\sum_t q_t = K$ 精确守恒。
- **半开逆温安全窗**：对于任意禁飞窗 $[t_{\text{start}}, t_{\text{end}})$，当且仅当 $t_{\text{start}} \le t_{\text{launch}} < t_{\text{end}}$ 时拦截该草坪并附原因码 `THERMAL_BREAK_WINDOW_BLOCKED`。

## 4. 退化原因码表

| 原因码 | 触发模块 | 含义 |
|---|---|---|
| `INVALID_UNIT_OR_SENTINEL` | `aeronaut_pref_prep` | 缺失必需气象字段、非数值哨兵或非法时间格式 |
| `ZERO_VARIANCE_CLAMPED` | `inversion_welford_norm` | 特征方差为零，依赖 `eps` 保护保持零中心输出 |
| `OOD_METEO_REJECTED` | `meadow_safety_ranker` | 气象自由能超出安全分布阈值，拒识不予放行 |
| `TERRAIN_WINDOW_SHUFFLED` | `terrain_div_mix` | 触发滑动窗口同地形连屏打散重排 |
| `THERMAL_BREAK_WINDOW_BLOCKED` | `thermal_break_rerank` | 起飞时刻落入逆温消散或风切变半开禁飞窗 |
| `STALE_CONFIG_RECOMPUTED` | `meadow_rank_journal` | 策略 `config_hash` 已变更，淘汰旧缓存并重新计算 |
| `STORAGE_FALLBACK_MEMORY` | `meadow_rank_journal` | 持久化目录不可写，自动降级为内存账本返回 |
| `EMPTY_RELEVANT_SET` | `balloon_ranking_eval` | 评测样本无正例标签，返回显式空集状态码而非除零 |
