> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# mrf_lens_surface — 非球面光学透镜磁流变抛光面形微批分片聚合与批不变建模

面向精密非球面光学透镜磁流变抛光（MRF）工艺的环带驻留微批聚合与面形残差建模引擎，纯 Python 3.11 标准库实现，零第三方依赖。

## 本机纯 Python 快速验证与 CLI 探测

在仓库根目录直接运行全量单元测试与命令行探测（无需安装额外依赖）：

```bash
# 运行全部 66 条单元测试（标准库 unittest）
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 若本机装有 pytest，亦可直接运行
PYTHONPATH=src pytest -q

# 运行端到端环带抛光微批示范（含 5 种切批/乱序/分片等价校验）
PYTHONPATH=src python3 -m mrf_lens_surface.cli demo

# 运行吞吐与有界内存基准测试
PYTHONPATH=src python3 -m mrf_lens_surface.cli bench --items 600 --batches 30

# 运行故障回放（未来时间戳截断、掩码边带零贡献、大偏置基准、标定回滚隔离、离群纹波裁决）
PYTHONPATH=src python3 -m mrf_lens_surface.cli fault-replay

# 启动本机 HTTP 诊断与提交服务（默认监听 18484）
PYTHONPATH=src python3 -m mrf_lens_surface.cli serve --host 127.0.0.1 --port 18484
```

## 业务对象与数值不变量

- **业务样本对象**：磁流变抛光环带扫描记录，包含 `lens_serial`、`annulus_zone`、`wheel_rpm`、`coil_current_a`、`ribbon_height_mm`、`immersion_depth_um`、`dwell_ms`、`pv_error_nm`、`rms_removal_nm`、`aperture_weight`、`masked_edge`、`scan_ts`。
- **五模式归约等价**：单点逐条、微批切分、全孔径整批、乱序重排与按环带分片归约在规范键排序与高精度定点累积下保持数值一致。
- **边带掩码与时间截止**：倒角/护边掩码槽（`masked_edge=True` 或权重非正）在特征与分母上严格零贡献；超过截止窗口的未来干涉扫描在进入归一化与梯度累积前剔除。
- **超限劣化批次闸门**：批次先纯函数评估候选更新；凡峰谷误差超限且面形劣化的透镜触发闸门，该批次不改写在线模型，结论幂等持久化，重启后重试仅返回已记录判定。
- **环带覆盖分级放行**：必需环带缺测（尤其外环 `Z03_OUTER`/`Z04_MARGIN`）时判定 `LOCAL_RELEASE` 并由系统裁定可用环带范围；覆盖完整且质量合格才允许 `RELEASE` 整镜放行；挂起与局部放行结论持久化，重启可查、回滚后历史可溯。
- **标定版本锁定与回滚隔离**：基于 SQLite WAL 持久化磁流变液标定版本、模型检查点、幂等提交日志、异常环带清单与透镜判定记录，支持乐观锁、原子回滚与对账快照一致性。

## 子包架构与 HTTP 接口

8 个独立子包位于 `src/mrf_lens_surface/` 下，依赖关系为严格有向无环图（详见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)）：

- `ring_capture`：环带扫描微批切分、边带掩码过滤与扫描时间截止。
- `polish_ckpt`：SQLite WAL 版本化标定库、检查点持久化、幂等提交日志与原子回滚。
- `fluid_norm`：磁流变液工艺特征大偏置中心化、坏点哨兵隔离、零方差防护与标定版本绑定。
- `ribbon_combine`：规范坐标键排序的多环带分片高精度归约器。
- `dwell_update`：驻留时间敏感度梯度累积、L2 范数裁剪与步长衰减调度。
- `figure_sentry`：中频纹波与离群环带检测、隔离与降权裁决。
- `surface_diff`：抛光前后五模式对账摘要、PV/RMS 漂移指标、超限劣化更新闸门与异常透镜挂起/局部放行裁定。
- `optics_replay`：五模式等价模糊测试、标定回滚脏态回放与有界内存压测。

HTTP 服务（默认端口 `18484`）暴露以下端点：

- `GET /healthz`：服务健康检查与当前激活标定版本。
- `GET /routes`：路由清单与方法说明。
- `POST /api/optics/scans`：提交环带微批扫描记录并执行幂等更新与对账。
- `GET /api/optics/calibrations`：查询磁流变液标定版本历史与激活状态。
- `POST /api/optics/rollback`：按目标版本执行原子回滚并隔离失效检查点。
- `GET /api/optics/reconcile`：基于原子快照汇总透镜面形对账、漂移、挂起/局部放行决策（支持 `?include_history=1` 追查历史判定）。

## 可选容器化启动

如需在单容器环境中运行 HTTP 服务（兼容 Apple Silicon arm64 与 x86_64，无外部数据库容器）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18484/healthz
```
