> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 磷酸铁锂回转碳化窑振实密度微批梯度累积与数值对齐 (`lfp_tap_accum`)

面向磷酸铁锂（LFP）正极材料回转碳化窑生产线的微批梯度累积与数值对齐引擎。系统将多台回转碳化窑的烧结料斗观测转化为版本锁定的正极粉体振实密度加权岭回归参数，并经 SQLite WAL 事务账本记录幂等提交回执与可回滚检查点。

纯 Python 3.11 标准库实现，无任何第三方运行时依赖。

## 本机一键测试与 CLI 探测

直接使用本机 Python 3.11 运行单元测试与端到端探测：

```bash
# 运行全部单元测试（标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 若本机已安装 pytest，也可直接运行
pytest -q

# 端到端对齐演示（含五态等价对拍与幂等重放检验）
PYTHONPATH=src python3 -m lfp_tap_accum demo --hoppers 96 --batch-span 12

# O(N) 吞吐、P95 延迟与 tracemalloc 内存峰值基准
PYTHONPATH=src python3 -m lfp_tap_accum bench --hoppers 600 --batch-span 32

# 撤回后仅用剩余批次重放恢复，校验 1 秒 / 8 MiB 预算
PYTHONPATH=src python3 -m lfp_tap_accum recover --hoppers 600

# 极端数值、传感尖峰、乐观锁冲突与迟到料斗撤回回放
PYTHONPATH=src python3 -m lfp_tap_accum fault-replay
```

启动本机 HTTP 诊断服务：

```bash
PYTHONPATH=src python3 -m lfp_tap_accum serve --host 127.0.0.1 --port 8080 --db ./cathode_ledger.sqlite3
```

## 子系统架构与职责

项目在 `src/lfp_tap_accum/` 下划分为 7 个物理隔离的领域子包，遵循无环依赖拓扑（DAG），跨子包仅通过公开 `contracts` / `service` 衔接：

| 子包 | 核心职责 |
| --- | --- |
| `hopper_slice` | 多料斗采样接入、半开烧结窗口 `[start_sec, end_sec)` 裁剪、空料斗/填充槽掩码与规范键微批切分 |
| `carbon_rescale` | 版本化工艺特征缩放、缺失哨兵隔离、极端尺度 (`1e120`/`1e-120`) 防溢出/下溢变换与零方差保护 |
| `kiln_sentinel` | 结圈降速与氧传感尖峰降权/分片隔离、物理边界裁决及高碳高压实长尾正极粉体保留 |
| `rotary_combine` | 规范键排序 + 52 位精度 `Decimal` 锚点平移差值归约，保障单条/微批/合批/乱序/分片五态等价 |
| `tap_optimizer` | 规则版本锁定的加权岭回归微批梯度累积、换版强制清零隔离与 L2 梯度范数限幅步进 |
| `cathode_ledger` | SQLite WAL 事务账本：碳化工艺版本表、批次幂等去重回执、内容冲突检测、乐观锁、并发互斥与基于剩余批次重放的撤回恢复 |
| `density_diff` | 批前/批后振实密度残差对账、五态等价对拍验证器与线性吞吐/P95/内存基准 |

## HTTP API 路由

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/healthz` | 服务存活、SQLite WAL 状态与当前账本修订号 |
| `GET` | `/routes` | 查询已注册路由清单 |
| `POST` | `/cathode/hoppers/align` | 执行料斗微批对齐、五态校验与幂等提交 |
| `GET` | `/cathode/ledger` | 查询检查点参数快照与近期批次提交记录 |
| `POST` | `/cathode/shards/retract` | 撤回迟到或异常料斗分片，并按剩余入账批次精确重放检查点 |
| `POST` | `/cathode/ledger/recover` | 交班续训前从剩余批次重建检查点（含耗时/内存预算遥测） |
| `POST` | `/cathode/rules` | 注册或更新碳化工艺版本超参数规则 |

详细架构与契约定义见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## 可选容器化部署

如需在单容器中运行 HTTP 服务（宿主机端口 `18549` 映射至容器 `8080`，SQLite WAL 数据卷挂载于 `/data`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18549/healthz
```

停止并清理容器：

```bash
docker compose down
```
