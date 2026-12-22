# Phase 1.6 GPU 资源调度

GPU 监控、SQLite 租约和进程间文件锁接入现有任务调度器。Phase 1.6 的部署模型仍为 Linux 单机、单服务实例、单执行器。每个 GPU 使用独立的锁，设备标识使用 NVML UUID。macOS 或驱动不可用时，服务会正常启动，状态接口会显示空设备列表与原因，CPU Mock 可以继续执行。

## 配置与设备选择

在 `config.yaml` 的 `gpu` 部分配置设备，或通过 `DF_GPU__` 环境变量覆盖，例如 `DF_GPU__ALLOWED_DEVICES='["GPU-…"]'`。允许列表为空时允许所有可见设备。索引便于本地使用，生产配置优先填写 UUID，避免设备重新排序导致选择变化。

| 参数 | 默认值 | 含义 |
| --- | --- | --- |
| `enabled` | `true` | 启用 GPU 任务分配 |
| `allowed_devices` | `[]` | 允许的 UUID 或非负索引 |
| `max_concurrent_jobs_per_device` | `1` | 本阶段只允许 1 |
| `exclusive_mode` | `true` | 本阶段只允许独占 |
| `min_free_vram_mb` | `1024` | 模型所需显存之外保留的空闲显存，单位 MiB |
| `lease_heartbeat_seconds` | `5` | 活动租约心跳间隔 |
| `lease_timeout_seconds` | `30` | 心跳失效期限，必须大于心跳间隔 |
| `acquisition_timeout_seconds` | `300` | 获取设备的最长等待时间 |
| `monitor_interval_seconds` | `2` | 监控缓存与等待复查间隔 |
| `lock_directory` | `storage.root/runtime/gpu-locks` | 同机协调进程共用的本地目录 |

执行器通过 `resource_request(model_config)` 声明 GPU 需求、可空的预计显存、可选首选 UUID、独占模式及资源类型。资源请求基于服务端引擎及模型快照。显存估计缺失时仍检查保留空间并采用独占策略。NVML 样本反映采样时的空闲显存，无法保证 CUDA 后续分配成功。

## 领取与结束

1. GPU 任务进入 `waiting_gpu`。预检查包括 UUID、允许列表、样本是否过期、显存以及计算进程列表。存在计算进程或无法确认进程列表时，调度器等待并记录原因。超出期限返回 `GPU_ACQUISITION_TIMEOUT`，等待可被取消。
2. 获取 UUID 对应的非阻塞 `flock` 后刷新 NVML，再在短 SQLite 事务中校验当前任务、attempt、claim token 并写入租约。部分唯一索引让每个 UUID 和每个 attempt 最多保留一个活动或阻塞租约。数据库写入失败会关闭文件锁。等待和推理期间都不持有 SQLite 写事务。
3. 执行器从上下文接收 UUID、索引和租约 ID。租约心跳校验 lease token 及任务所有权。取消或执行超时后，文件锁持续持有，直到释放回调确认停止并持久化租约结果。GPU 执行器的 `release(context)` 只有确认本地和外部 GPU 工作都结束时才应返回 `True`。
4. 已确认结束的租约记为 `released`。确认失败、执行权丢失、异常退出后的残留租约会保持阻塞。只有任务和租约检查成功后才会提交输出。文件锁文件会保留，操作系统在持有者正常退出或崩溃时关闭锁。

## 异常恢复与诊断

服务启动检查活动租约。发现同一 UUID 的文件锁已无人持有时，将残留租约标记为 `OWNER_LOCK_MISSING` 并保留。心跳过期在状态 API 中显示为 `GPU_LEASE_HEARTBEAT_EXPIRED`，设备继续不可分配。旧迁移记录缺少 UUID 和 attempt，升级后作为 `LEGACY_LEASE_UNCONFIRMED` 保留并阻塞设备分配，直到人工核对。

解除阻塞需要运维在独占维护窗口按租约 ID、attempt 与 PID 核对记录，确认执行器及其子进程或远端推理确实已结束。确认后先备份 SQLite，再按审核过的维护方案将指定租约标记为 `released` 并记录释放时间。PID 可能被复用，单个空进程快照或锁可获取也不足以确认停止。独立运行的 Tela、ComfyUI 和其他 CUDA 进程只能通过 NVML 观察。SQLite 与 `flock` 只协调共用同一数据库、同一锁目录并遵循本协议的进程。保留锁文件，且将锁目录置于可靠的本地文件系统。

- `GET /v1/gpu/status` 返回 NVML 状态、采集时间、设备显存与利用率、温度、驱动、可观察的计算进程、当前租约与任务、等待队列数量，以及阻塞原因。不可获取的字段返回 `null`。
- `GET /v1/gpu/leases?offset=0&limit=50` 返回租约历史，包含获取、心跳、到期和释放时间。两条接口均要求 Bearer API Key。
- `scripts/doctor.sh` 输出当前 NVML 采样、锁目录和 Alembic head。

## 验证范围

macOS 可使用 `.venv/bin/python -m pytest -q tests/test_gpu_monitor.py tests/test_gpu_leases.py tests/test_gpu_process_lock.py tests/test_gpu_scheduler.py` 运行模拟设备和真实独立子进程互斥测试。测试注入的监控器只供测试环境使用。

Linux RTX 4090 实机仍需验证 NVML 驱动、进程和显存读数、UUID 选择及实际 CUDA 显存压力下的等待，以及真实引擎退出或取消后的 GPU 释放确认。
