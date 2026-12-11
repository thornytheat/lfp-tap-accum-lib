# 数据契约与接口规范 (`lfp_tap_accum`)

## 1. 工艺特征与料斗观测字段

配置文件位于 `config/kiln_zones.json` 与 `config/powder_limits.json`。规范特征顺序固定为 4 维：

1. `carbon_coat_ratio`：包覆碳源比例（物理有效区间 `[0.002, 0.085]`）
2. `kiln_rpm`：回转窑体转速，单位 `r/min`（物理有效区间 `[0.3, 12.0]`）
3. `oxygen_ppm`：碳化段气氛氧含量，单位 `ppm`（物理有效区间 `[0.0, 650.0]`）
4. `peak_temp_c`：烧结峰值温度，单位 `°C`（物理有效区间 `[520.0, 880.0]`）

回归目标字段为 `tap_density`（正极粉体振实密度，单位 `g/cm³`，物理有效区间 `[0.75, 1.85]`）。

### 1.1 `HopperReading` 输入字段

| 字段名 | 类型 | 必填 | 说明 |
| --- | --- | --- | --- |
| `kiln_id` | `str` | 是 | 回转碳化窑编号（如 `RCK-01`） |
| `hopper_id` | `str` | 是 | 料斗编号 |
| `sinter_ts_sec` | `int` | 是 | 烧结出料 Unix 秒级时间戳 |
| `seq_no` | `int` | 否 | 料斗采样序号，默认 `0` |
| `carbon_coat_ratio` | `float \| null` | 否 | 包覆碳源比例，允许缺失或哨兵 |
| `kiln_rpm` | `float \| null` | 否 | 窑体转速 |
| `oxygen_ppm` | `float \| null` | 否 | 气氛氧含量 |
| `peak_temp_c` | `float \| null` | 否 | 烧结峰值温度 |
| `tap_density` | `float \| null` | 是 | 振实密度观测值（非正或缺失时剔除） |
| `sample_weight` | `float` | 否 | 料斗质量权重，默认 `1.0`，须 `> 0` |
| `is_padding` | `bool` | 否 | 是否微批补齐占位槽，默认 `false` |
| `empty_hopper` | `bool` | 否 | 是否空料斗采样，默认 `false` |
| `recipe_version` | `str` | 否 | 碳化工艺版本，默认 `carb-v1` |
| `shard_id` | `str` | 否 | 逻辑分片标识，缺省回退 `kiln_id` |

### 1.2 异常裁决与长尾保留规则

- 缺失哨兵集合：`{-999.0, -9999.0, 999999.0}`、`null`、`NaN`、`±Inf`。
- 高碳包覆高压实长尾正极粉体条件：`carbon_coat_ratio >= 0.022`、`1.38 <= tap_density <= 1.72`、`oxygen_ppm <= 220.0`、`kiln_rpm >= 0.75`，满足时保持权重乘数 `1.0` 且不受分片尖峰误隔离。
- 氧传感尖峰（`oxygen_ppm >= 420.0`）或结圈拖速（`kiln_rpm < 0.75`）降权为 `0.15`；物理越界样本隔离降权为 `0.0`。
- 单分片样本数 `>= 3` 且异常占比 `>= 50%` 时触发分片隔离（长尾优质粉体除外）。

## 2. HTTP API 规范

### `GET /healthz`
返回 `200 OK`：
```json
{
  "status": "ok",
  "service": "lfp_tap_accum",
  "journal_mode": "wal",
  "ledger_revision": 1,
  "active_recipe_version": "carb-v1"
}
```

### `GET /routes`
返回已注册的全部接口路径及用途说明。

### `POST /cathode/hoppers/align`
请求体：
```json
{
  "batch_id": "batch-20261210-001",
  "recipe_version": "carb-v1",
  "batch_span": 16,
  "shard_id": "multi-kiln",
  "window_start_sec": 1733800000,
  "window_end_sec": 1733803600,
  "expected_revision": 0,
  "verify_parity": true,
  "readings": []
}
```
响应状态码：`200 OK`（成功或幂等重放 `receipt.duplicate=true`）、`400 Bad Request`（参数校验失败）、`409 Conflict`（乐观锁或工艺版本锁冲突）。

### `GET /cathode/ledger?limit=20`
返回检查点修订号、当前参数权重/偏置、已提交/已撤回批次数及近期回执摘要。

### `POST /cathode/shards/retract`
请求体：`{"batch_id": "batch-20261210-001", "reason": "late_moisture_fault"}`。将批次标记为 `retracted`，随后从账本创世状态开始，按入账（修订号）顺序仅重放其余仍为 `committed` 的批次：每批持久化的 `ShardAccumulator` 充分统计量与提交时的优化器超参原样复用，因此撤回后检查点与“只用剩余批次训练”的结果逐位一致，与撤回批次在链中的位置及撤回次数无关。撤回本身占用一个新修订号并写入 `retraction_log`；对已撤回批次重复撤回为幂等无操作。

### `POST /cathode/ledger/recover`
请求体：`{"persist": false}`。交班续训前从所有仍入账的批次重建检查点权重，返回重放批次数、跳过的撤回批次数、恢复后的权重/偏置以及耗时（毫秒）与 `tracemalloc` 内存峰值（KB）。`persist=false`（默认）只读不改账；`persist=true` 以新修订号原子写回。600 料斗规模下恢复耗时须低于 1 秒、内存峰值须低于 8 MiB。

### 重试与内容冲突
按 `batch_id` 重试时，仅当请求携带的料斗有效载荷与已入账回执一致（内容摘要、配方版本、分片、键摘要均相同）才返回幂等重放回执（`receipt.duplicate=true`）。同一 `batch_id` 携带不同料斗数据（即使规范键不变、仅观测值变化）一律返回 `409 Conflict`（`error=batch_content_conflict`），且不写入任何数据、不推进修订号；调用方须更换新批号或先显式撤回旧批次。

### 并发上报
班组并发上报期间，账本在进程内以可重入互斥锁串行化“读修订号→计算→入账”的完整临界区，配合 SQLite WAL 与 `expected_revision` 乐观锁，保证每条回执的修订号唯一且连续、无丢更新；交班续训读取的检查点权重恒等于已确认入账回执串联重放的结果。

### `POST /cathode/rules`
请求体：`{"recipe_version": "carb-v2", "learning_rate": 0.03, "ridge_alpha": 0.02, "max_grad_norm": 3.5, "notes": "..."}`。返回 `201 Created`。

## 3. CLI 规范

- `python3 -m lfp_tap_accum demo [--hoppers 96] [--batch-span 12]`
- `python3 -m lfp_tap_accum bench [--hoppers 600] [--batch-span 32]`
- `python3 -m lfp_tap_accum recover [--hoppers 600] [--batches 20] [--batch-span 10] [--retract-index 7]`
- `python3 -m lfp_tap_accum fault-replay`
- `python3 -m lfp_tap_accum serve [--host 127.0.0.1] [--port 8080] [--db :memory:]`

## 4. 二期契约演进预留

- `ShardAccumulator` 快照 JSON 保留 `shard_id` 与高精度十进制字符串序列化，可直接承载后续跨班次时间衰减归约字段。
- `carbon_recipes` 表结构预留 `notes` 与超参数列，后续可直接扩展多目标振实密度/压实密度联合惩罚权重。
