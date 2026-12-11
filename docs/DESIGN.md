# 系统设计文档 (`lfp_tap_accum`)

## 1. 业务背景与问题定义

磷酸铁锂（LFP）正极粉体在多台回转碳化窑并行烧结过程中，每个料斗产出的包覆碳源比（`carbon_coat_ratio`）、窑体转速（`kiln_rpm`）、气氛氧含量（`oxygen_ppm`）与烧结峰值温度（`peak_temp_c`）会按微批或分片异步汇聚。常规浮点梯度累加存在三类工程风险：

1. **分片与乱序漂移**：单条、微批、合批、乱序及多窑分片并行归约在 IEEE-754 双精度下因加法不满足结合律导致参数与残差漂移；当输入附带大基线偏移（如 `1e9 + delta`）时会触发严重有效数字抵消。
2. **异常传感与长尾粉体混淆**：窑段结圈拖慢转速或氧传感尖峰会污染梯度，但高碳包覆、高压实密度（`1.38–1.72 g/cm³`）的优质正极粉体属于正常业务长尾，不能按简单统计极值一刀切剔除。
3. **跨工艺换版串扰与重复提交**：更换碳化配方版本时若未清空旧版本挂起累积量，或网络重试重复提交同一 `batch_id`，会破坏参数一致性；迟到料斗数据发现含水异常时需可追溯撤回。

## 2. 子包 DAG 拓扑与隔离边界

系统由 7 个独立子包和 1 个顶层编排层构成，严格满足无环依赖（DAG）：

```text
hopper_slice
   ├──> carbon_rescale
   │       └──> kiln_sentinel
   │               └──> rotary_combine
   │                       ├──> tap_optimizer
   │                       │       └──> cathode_ledger
   │                       └──> density_diff (依赖 kiln_sentinel / rotary_combine / tap_optimizer)
   └──> pipeline (顶层装配与 CLI / HTTP 入口)
```

- 每个子包固定包含 `__init__.py`、`contracts.py`、`service.py` 三个源码文件。
- 跨子包仅允许导入对方 `contracts` 或 `service`（或包入口导出符号），禁止穿透私有实现。

## 3. 核心数值与事务机制

### 3.1 烧结半开窗口与槽位掩码 (`hopper_slice`)

- 烧结时段采用半开区间 `[start_sec, end_sec)` 裁剪，确保相邻班次窗口在边界秒 `end_sec` 不重复计量。
- 填充槽（`is_padding`）、空料斗（`empty_hopper`）与非有限目标值在接入阶段剥离并记入 `SliceAudit`；微批末尾补齐槽通过显式 `slot_mask` 屏蔽。
- 每条观测以规范键 `(kiln_id, sinter_ts_sec, hopper_id, seq_no)` 排序并去重。

### 3.2 尺度归一化方差与哨兵隔离 (`carbon_rescale`)

- 缺失哨兵（`-999.0`、`-9999.0`、`999999.0`、`None`、`NaN`、`Inf`）完全排除出均值与离散度估计，变换时置零并保留 `missing_mask`。
- 离散度计算先按最大绝对偏差归一化再平方求和，使 `1e120` 不发生平方上溢、`1e-120` 不发生平方下溢；零方差通道自动标记 `is_constant=True` 且 `spread=1.0`，杜绝除零。

### 3.3 高精度锚点平移差值归约 (`rotary_combine`)

- 所有分片与微批均归约为 `ShardAccumulator`，内部在 52 位精度 `Decimal` 上下文下保存以局部锚点 `(anchor_x, anchor_y)` 平移后的一阶与二阶加权中心矩（`shifted_wx`, `shifted_wy`, `shifted_wxx`, `shifted_wxy`, `shifted_wyy`）。
- 合并多个分片时取各分量最小锚点为公共锚点，利用精确平行轴平移公式转换每个分片的一阶与二阶矩后再求和。该归约在数学上满足结合律与交换律，保证单条、微批、合批、乱序与多窑分片五态等价。

### 3.4 版本锁定梯度步进与 WAL 账本 (`tap_optimizer` & `cathode_ledger`)

- `TapOptimizerService` 直接从 `ShardAccumulator` 精确求解加权岭回归梯度与目标函数值，执行防溢出 L2 梯度范数限幅后步进参数。
- 严格版本锁拒绝跨配方混入累积；调用 `switch_recipe_version` 强制清空挂起缓冲并递增 `version_reset_count`。
- `CathodeLedgerService` 使用 SQLite WAL 模式持久化 `carbon_recipes`、`ledger_checkpoint`、`batch_commits` 与 `retraction_log`，提供按 `batch_id` 幂等去重、基于 `expected_revision` 的乐观锁冲突拦截（HTTP 409）以及迟到分片撤回。
- `batch_commits` 额外持久化每批合并后的 `ShardAccumulator` 充分统计量快照、提交时的 `OptimizerConfig` 超参与覆盖全部料斗矩的 `content_digest`（旧库通过 `ALTER TABLE` 在线迁移列，默认空串向后兼容）。
- **撤回即重放**：梯度步进不可逆，撤回不恢复某批的 `state_before` 快照，而是把该批标记为 `retracted` 后从创世状态按修订号顺序重放所有仍入账批次（含逐批超参与配方切换），故中段撤回、连续撤回、重复撤回的结果都与“仅用剩余批次训练”逐位一致。
- **内容冲突**：同 `batch_id` 重试先比对 `content_digest`/配方/分片/键摘要，载荷漂移即抛 `BatchContentConflictError`（HTTP 409）且零写入；完全一致才返回幂等回执。
- **并发与恢复**：账本内 `threading.RLock` 与流水线级互斥锁串行化检查-再-写入临界区，保证并发上报回执修订号连续无丢更新；`recover_checkpoint` 以纯重放支撑交班续训，600 料斗恢复预算为 1 秒 / 8 MiB。

## 4. 后续迭代规划

在当前基线之上，系统预留以下二期扩展方向：

1. **多窑跨班次指数衰减遗忘因子**：在 `ShardAccumulator` 合并接口中引入按烧结时间差加权的衰减系数，平滑衔接长期窑衬老化漂移。
2. **批量多步重放与分支快照对比**：在 `cathode_ledger` 中扩展按修订号区间的批量重放查询，便于离线对比新旧碳化配方的振实密度收敛轨迹。
3. **分窑段残差热区告警**：基于 `density_diff` 残差对账输出按 `kiln_id` 与炉温区间细分残差分布，辅助提前识别局部结圈趋势。
