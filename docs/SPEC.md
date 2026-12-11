# 系统契约与数值规范（SPEC）

## 1. 业务实体与字段契约

单条磁流变抛光（MRF）环带扫描样本由 `AnnulusScanSample` 表示：

| 字段 | 类型 | 单位 / 取值 | 说明 |
|---|---|---|---|
| `lens_serial` | `str` | 非空字符串 | 非球面透镜批次序列号，例如 `ASP-L420-001` |
| `annulus_zone` | `str` | 环带标识 | 同心环带编号，例如 `Z01_CENTER`、`Z02_MID`、`Z03_OUTER`、`Z04_MARGIN` |
| `wheel_rpm` | `float` | rpm | 抛光轮转速 |
| `coil_current_a` | `float` | A | 励磁线圈电流 |
| `ribbon_height_mm` | `float` | mm | 磁流变液缎带高度 |
| `immersion_depth_um` | `float` | um | 透镜压入缎带深度 |
| `dwell_ms` | `float` | ms | 单圈环带驻留时间 |
| `pv_error_nm` | `float` | nm | 峰谷面形误差（Peak-to-Valley） |
| `rms_removal_nm` | `float` | nm | 干涉实测均方根去除量（建模目标） |
| `aperture_weight` | `float` | `>= 0` | 环带有效孔径面积权重 |
| `masked_edge` | `bool` | `True / False` | 倒角与护边掩码标记；为 `True` 时严格零贡献 |
| `scan_ts` | `float` | epoch 秒 | 干涉仪采样时间戳 |

五维工艺特征向量固定顺序：
`("wheel_rpm", "coil_current_a", "ribbon_height_mm", "immersion_depth_um", "dwell_ms")`

## 2. 数值不变量与边界约束

1. **五模式归约等价**：对同一组有效扫描样本，在固定标定版本下分别执行以下五种执行形态：
   - `single`：批大小 1 逐条提交并累加；
   - `micro_batch`：按任意微批大小切分后分片归约；
   - `full_aperture`：全孔径单批一次归约；
   - `shuffled`：随机打乱样本顺序后归约；
   - `annulus_sharded`：按 `annulus_zone` 拆分独立分片并行式累积后再合并。
   各形态输出的特征和、目标加权和、梯度向量与参数更新后权重的最大绝对差必须 `<= 1e-12`。
2. **掩码槽零泄漏**：`masked_edge=True` 或 `aperture_weight <= 0` 的槽位在特征统计、加权分母、有效样本数与梯度更新中的贡献必须精确为 `0.0`。
3. **扫描窗口时间截止**：给定 `cutoff_ts` 时，任何 `scan_ts > cutoff_ts` 的未来扫描记录在 `ring_capture` 阶段剔除，不参与标定拟合、归一化与权重更新。
4. **大偏置中心化与零方差防护**：
   - 当干涉基准存在 `1e9` 量级平移偏置时，先以锚点中心化再做 Welford 递推方差，避免平方差相消。
   - 通道样本方差低于 `1e-12` 时，标准差钳位保护，归一化输出恒为 `0.0`，不产生 `NaN` 或 `Inf`。
   - 干涉仪坏点哨兵值（`abs(v) >= 9999.0`、`-9999.0`、`NaN`、`Inf` 或负值物理量）在统计前隔离并以标定均值回填，同时记入故障掩码。
5. **中频纹波离群裁决与梯度裁剪**：
   - `figure_sentry` 基于稳健中位数与 MAD 识别异常 `pv_error_nm` 与 `rms_removal_nm`，超出隔离阈值的环带置为 `quarantine`（有效权重归零），轻度超限置为 `downweight`（权重折减）。
   - `dwell_update` 对归约后的梯度向量实施全局 L2 范数裁剪（默认上限 `max_grad_norm = 5.0`），并按步数执行反平方根步长衰减。
6. **幂等提交与版本回滚隔离**：
   - `polish_ckpt` 使用 SQLite WAL 模式持久化五张表：`fluid_calibrations`、`surface_checkpoints`、`scan_commit_journal`、`flagged_annuli`、`lens_hold_decisions`。
   - 重复提交相同 `batch_id` 且内容哈希一致时直接返回已提交检查点，不重复累计步数；相同 `batch_id` 但内容哈希不同时抛出冲突错误。
   - 回滚至历史 `calibration_version` 时，原子停用其后的标定、检查点、异常环带标记与透镜判定记录（仅停用不删除，历史判定仍可追查），并强制后续计算绑定激活版本。
7. **超限劣化批次在线模型更新闸门**：
   - 每个批次先以纯函数方式评估候选更新（`apply_reduction_pure`），再按透镜计算对账报告。
   - 当某透镜同时满足 `max_pv_error_nm > max_pv_hold_nm`（峰谷超限）且 `rmse_improvement_nm < 0`（面形劣化）时，判定该批次为超限劣化批次，`dwell_update` 不得提交新检查点，在线模型保持原状态；闸门结论与透镜判定一并持久化。
   - 被拦截批次按 `batch_id` 幂等记录：重启后重试同一批次仅返回已记录结论，不会改写在线模型；同 `batch_id` 不同内容哈希返回冲突。
8. **环带覆盖裁定与分级放行**：
   - 整镜放行（`RELEASE`/`FULL`）以质量指标合格且 `required_zones` 全部环带具有效测量为前提。
   - 外环（默认 `Z03_OUTER`、`Z04_MARGIN`）或其他必需环带缺测时，判定为 `LOCAL_RELEASE`/`LOCAL`，系统裁定可用范围为已测环带集合（`usable_zones`），局部修形可继续，但 `full_release_allowed = False`。
   - 质量挂起（`HOLD`/`NONE`）优先于覆盖判定；无有效样本的透镜直接挂起（`insufficient_active_samples`）。
9. **对账快照一致性**：`surface_diff` 汇总对账时，激活标定版本、在线模型最新检查点、异常环带标记与透镜判定在同一存储锁内原子读取；并发回滚期间，对账视图与在线模型始终对应同一标定版本。

## 3. SQLite 持久化表结构

- `fluid_calibrations(version INTEGER PRIMARY KEY, created_ts REAL, active INTEGER, rolled_back INTEGER, anchor_offsets_json TEXT, means_json TEXT, stds_json TEXT, variance_floor REAL, note TEXT)`
- `surface_checkpoints(checkpoint_id INTEGER PRIMARY KEY AUTOINCREMENT, calibration_version INTEGER, step INTEGER, weights_json TEXT, bias REAL, grad_norm REAL, effective_weight REAL, active INTEGER, created_ts REAL, batch_id TEXT)`
- `scan_commit_journal(commit_key TEXT PRIMARY KEY, batch_id TEXT UNIQUE, payload_hash TEXT, calibration_version INTEGER, checkpoint_id INTEGER, accepted_count INTEGER, masked_count INTEGER, cutoff_dropped INTEGER, created_ts REAL)`
- `flagged_annuli(flag_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT, calibration_version INTEGER, lens_serial TEXT, annulus_zone TEXT, scan_ts REAL, action TEXT, severity REAL, reason TEXT, active INTEGER)`
- `lens_hold_decisions(decision_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_id TEXT, payload_hash TEXT, calibration_version INTEGER, checkpoint_step INTEGER, lens_serial TEXT, decision TEXT, release_scope TEXT, full_release_allowed INTEGER, model_update_blocked INTEGER, pre_rmse_nm REAL, post_rmse_nm REAL, max_pv_error_nm REAL, measured_zones_json TEXT, missing_zones_json TEXT, usable_zones_json TEXT, hold_reasons_json TEXT, active INTEGER, created_ts REAL, UNIQUE(batch_id, lens_serial))`

## 4. HTTP API 与 CLI 契约

### HTTP 路由（默认端口 `18484`）

| 方法与路径 | 说明 |
|---|---|
| `GET /healthz` | 返回服务存活状态、激活标定版本与当前检查点步数 |
| `GET /routes` | 返回全部已注册路由与请求说明 |
| `POST /api/optics/scans` | 提交环带扫描微批（支持 `batch_id`、`cutoff_ts`、`expected_version`、`recalibrate`、`records`），先评估超限劣化闸门再决定是否提交在线模型，返回提交结果、闸门结论与对账摘要 |
| `GET /api/optics/calibrations` | 返回所有标定版本及激活状态 |
| `POST /api/optics/rollback` | 请求体 `{"target_version": int, "reason": str}`，原子回滚标定、检查点与透镜判定 |
| `GET /api/optics/reconcile` | 支持可选 `?lens_serial=...` 与 `?include_history=1`，基于原子快照返回面形对账摘要、PV/RMS 漂移、透镜挂起/局部放行决策与历史判定 |

### CLI 子命令

- `python3 -m mrf_lens_surface.cli demo`：生成合成非球面环带抛光数据，运行五模式等价校验、提交与对账摘要。
- `python3 -m mrf_lens_surface.cli bench --items 600 --batches 30`：运行吞吐与 `tracemalloc` 峰值内存压测。
- `python3 -m mrf_lens_surface.cli fault-replay`：执行边界故障回放（时间截止、掩码零贡献、大偏置、零方差、离群纹波、幂等重放与版本回滚）。
- `python3 -m mrf_lens_surface.cli serve --host 127.0.0.1 --port 18484`：启动标准库 `ThreadingHTTPServer`。
