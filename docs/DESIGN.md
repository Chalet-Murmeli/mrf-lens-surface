# 架构与模块设计（DESIGN）

## 1. 总体分层与有向无环依赖图

系统围绕非球面光学透镜磁流变抛光（MRF）的环带面形残差建模拆分为 8 个物理独立的子包。子包之间只通过各自的 `contracts.py` 与 `service.py`（或 `__init__.py` 公开导出）协作，保持严格有向无环图（DAG）：

```text
Level 0: ring_capture          polish_ckpt (SQLite WAL)
              \                    /    |      |
Level 1:       +---> fluid_norm <-+     |      |
                         |              |      |
Level 2:          ribbon_combine        |      |
                     /        \         |      |
Level 3:     dwell_update      | <------+      |
                   \           |               |
Level 4:            +-> figure_sentry <--------+
                   \           |               |
Level 5:            +---> surface_diff <-------+
                               |
Level 6:                  optics_replay
```

入口编排层 `cli.py` 与 `http_api.py` 位于包顶层，仅调用上述子包的公开契约与服务接口，不承载业务算法逻辑。

## 2. 子包职责边界

1. **`ring_capture`（环带采样与窗口过滤）**：
   - 将原始干涉仪环带记录按 `cutoff_ts` 执行前向时间截断；
   - 识别倒角与护边掩码（`masked_edge` 或非正 `aperture_weight`），输出显式有效标记与固定微批切片；
   - 为每条有效样本生成确定性规范坐标键 `(lens_serial, annulus_zone, scan_ts_ns, slot_index)`。
2. **`polish_ckpt`（WAL 版本化状态库）**：
   - 统一维护 SQLite WAL 持久化，开启 `PRAGMA journal_mode=WAL`、`synchronous=NORMAL` 与 `busy_timeout=5000`；
   - 以 `BEGIN IMMEDIATE` 事务实现磁流变液标定版本写入、乐观版本校验、检查点提交、幂等提交日志查重、透镜判定幂等记录（`UNIQUE(batch_id, lens_serial)`）与原子回滚；
   - 隔离已回滚版本的标定参数、检查点、异常标记与透镜判定（仅停用不删除），防止历史脏态泄漏到后续计算，同时保留历史判定供审计追查；
   - 提供 `read_reconcile_snapshot` 在单把锁内原子读取激活标定、最新检查点、异常环带与透镜判定，保证并发回滚下对账视图与在线模型始终对应同一标定版本。
3. **`fluid_norm`（磁流变特征归一化与数值防护）**：
   - 从 `polish_ckpt` 按激活或指定版本号加载标定快照，保证微批与分片引用同一参数版本；
   - 隔离坏点哨兵值与非有限浮点数，按锚点平移后的 Welford 算法估算均值与方差，消除大偏置下的有效位丢失；
   - 对零方差或近常数工艺通道实施方差下界保护，输出稳定零值特征。
4. **`ribbon_combine`（五模式等价环带分片归约器）**：
   - 在单分片归约前，按规范键对样本排序，并使用高精度 `Decimal`（28 位有效精度）定点累积加权特征、预测残差与梯度分子；
   - 分片部分和以可交换、可结合的充分统计量结构（`ShardPartialSum`）传递，使跨环带合并与单点逐条累积严格一致；
   - 掩码槽位在分子、分母与有效计数中精确跳过。
5. **`dwell_update`（驻留敏感度更新器）**：
   - 基于归约后的梯度向量与权重分母计算正则化线性模型梯度，执行全局 L2 范数裁剪与反平方根步长衰减；
   - 通过 `polish_ckpt` 提交带版本锁定的新检查点，并提供批量残差面形预测。
6. **`figure_sentry`（中频纹波与离群环带仲裁器）**：
   - 利用样本集的中位数与绝对中位差（MAD）评估 `pv_error_nm` 与 `rms_removal_nm` 偏离度；
   - 将极端尖峰环带判定为 `quarantine`（有效权重置零），中度纹波判定为 `downweight`（权重折减），并将裁决结果持久化至 `flagged_annuli`。
7. **`surface_diff`（抛光前后对账与透镜挂起）**：
   - 汇总五模式归约偏差、抛光前后 PV/RMS 漂移指标与隔离环带占比；
   - 当残差漂移或离群环带占比超阈值时，对指定 `lens_serial` 给出 `HOLD` 挂起决策；
   - 峰谷误差超限且面形劣化（`rmse_improvement_nm < 0`）的透镜触发在线模型更新闸门，对应批次不得提交新检查点；
   - 必需环带缺测（尤其是外环 `Z03_OUTER`/`Z04_MARGIN`）时给出 `LOCAL_RELEASE` 局部放行并裁定可用环带范围，覆盖完整且质量合格才允许 `RELEASE` 整镜放行；
   - 全部透镜判定按 `(batch_id, lens_serial)` 幂等持久化至 `lens_hold_decisions`，挂起与局部放行结论重启后可查、回滚后历史可溯。
8. **`optics_replay`（等价模糊验证与有界内存压测）**：
   - 构造多批次、多环带与乱序排列，自动校验五种执行形态的数值等价；
   - 复现“标定写入 → 检查点提交 → 回滚 → 再次提交”并发与脏态隔离场景；
   - 使用 `tracemalloc` 验证流式微批归约在样本量增长下的有界内存占用。

## 3. 跨模块状态传播主链路

- `polish_ckpt` 发布并激活第 `v` 版 `FluidCalibration`；
- `fluid_norm` 按版本 `v` 锁定归一化参数，处理由 `ring_capture` 过滤后的有效微批；
- `figure_sentry` 评估环带纹波并对样本施加隔离/降权因子，记录至 `flagged_annuli`；
- `ribbon_combine` 将有效且未被隔离的样本归约为版本绑定的 `ReductionSummary`；
- `dwell_update` 先以纯函数评估候选更新，`surface_diff` 据此生成透镜对账报告并裁定更新闸门：超限劣化批次不提交检查点，其余批次带 `expected_version=v` 原子写入 `surface_checkpoints` 与 `scan_commit_journal`；
- `surface_diff` 将透镜判定幂等写入 `lens_hold_decisions`，并基于原子快照生成对账视图；回滚发生时，所有非活跃版本检查点、异常记录与透镜判定立即从查询视图中剔除（历史数据保留可追查）。

## 4. 后续阶段演进接缝（Phase-2 Seams）

1. **多阶 Zernike / 非球面多项式基函数扩展接缝**：`fluid_norm.contracts.NormalizedAnnulusSample` 与 `ribbon_combine.service.FeatureBasisSpec` 已通过特征名称元组解耦，二期可直接插入径向 Zernike 多项式或斜率梯度基，无需改动归约与持久化协议。
2. **多机台分布式分片合并接缝**：`ribbon_combine.contracts.ShardPartialSum` 仅包含可序列化定点字符串与整数计数，二期可直接跨进程或跨抛光机台通过 JSON/HTTP 交换分片中间态并在汇合节点完成无损合并。
3. **自适应工艺配方回写接缝**：`surface_diff.contracts.LensReconcileReport` 已保留每环带残差漂移与挂起标志，二期可接入 CNC 驻留时间表生成器，在 `RELEASE` 状态下自动导出下一道次抛光驻留路径。
