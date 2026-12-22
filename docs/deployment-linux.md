# Linux 单机部署

目标是 Linux 单机、一张 RTX 4090 24 GB、一个 DramaForge-Server 实例和一个 Uvicorn worker。RTX 4090 驱动、Tela 环境和权重目录由部署者管理。Phase 1 的服务可以在无 GPU 的机器启动。真实 Tela 及 H3 推理接入留到 Phase 2。

## 安装

准备 Python 3.11 或更新版本及其 venv、pip，Python 自带的 SQLite 需为 3.35 或更新版本。另备系统 FFmpeg 和 ffprobe。当前工程验证使用 macOS 上的 Python 3.13.18，Linux 和其他 Python 小版本尚待部署验证。先确认这些命令都可运行。

```bash
python3 --version
ffmpeg -version
ffprobe -version
cp .env.example .env
chmod 600 .env
# 编辑 .env，设置独立 API Key 和 DF_ENVIRONMENT=production
./scripts/install.sh --gpu
```

`install.sh` 在已有可用的 `.venv` 中安装应用。未创建时使用系统 Python 或 `DF_INSTALL_PYTHON` 建立环境。默认只安装运行依赖，`--gpu` 安装可选 NVML Python 接口，`--dev` 安装 pytest、Ruff 和 mypy。已有环境可用 `./scripts/install.sh --check` 做只读诊断。若 venv 或 FFmpeg 缺失，使用发行版的软件包安装相应系统组件。

## 配置和目录

- 默认监听 `127.0.0.1:8766`。可用 `DF_HOST`、`DF_PORT` 和 `DF_LOG_LEVEL` 覆盖。YAML 样例在 `configs/config.example.yaml`，默认读项目根的 `config.yaml`，也可设置 `DF_CONFIG_FILE`。进程环境变量优先级高于 `.env`，两者优先于 YAML。
- 生产启动拒绝空密钥及样例密钥。业务请求使用 `Authorization: Bearer <API Key>`。通过反向代理或内网接入，配置 TLS 和访问规则后再显式决定是否监听 `0.0.0.0`。不要把密钥放进命令行参数或代理访问日志。
- 设置 `DF_STORAGE_ROOT` 和 `DF_DATABASE_URL`，分别明确指定数据根与 SQLite 文件。例如 `/var/lib/dramaforge` 和 `sqlite+aiosqlite:////var/lib/dramaforge/database/dramaforge.db`。服务用户须拥有读写权限。资产目录和临时目录须使用同一个本地文件系统。
- 数据根下包含 `assets/`、`temp/`、`jobs/`、`logs/`、`runtime/` 和 `backups/`。默认 GPU 锁在 `runtime/gpu-locks/`，后台日志在 `logs/server.log`。保留运行目录及锁文件，日志轮转放在受控维护时间。
- 权重单独存放在模型目录，区别于服务和媒体目录。Phase 2.1 由本服务启动 Tela CLI，配置 `DF_TELA__EXECUTABLE` 与 `DF_TELA__MODEL_ROOT`。旧 `DF_TELA_URL` 已弃用。用 `scripts/tela-doctor.sh --output ./tela-capabilities-linux.json` 保存脱敏版本和帮助报告，详情见 [Tela CLI](tela-cli.md)。

## 迁移和运行

```bash
./scripts/migrate.sh current
./scripts/migrate.sh head
./scripts/migrate.sh upgrade
./scripts/doctor.sh
./scripts/start.sh --foreground
```

首次部署先迁移空库。升级已部署实例时先停止服务，确认没有其他数据库写入者，再执行升级。若现有库落后，迁移工具会先做完整性验证通过的 SQLite 快照。引导命令 `start.sh --migrate` 可显式选择同一流程；默认启动要求数据库已在 head。遇到有表却无版本的库，先核对来源和结构，保留原库及备份，避免直接登记为 head。

```bash
./scripts/start.sh --background
./scripts/status.sh
tail -n 100 /var/lib/dramaforge/logs/server.log
./scripts/stop.sh --timeout 30
./scripts/restart.sh --background
```

前台和后台均等待本实例的 `/ready`。前台日志写终端，后台日志写入数据根。后台重启请指定 `--background`，重启先等待原实例退出。停止由持有实例锁的进程自行处理；陈旧 PID 不用于发送信号。只有明确指定 `stop.sh --force` 且正常停止超时才会请求强制退出。强停后检查中断任务和阻塞 GPU 租约。

状态命令退出码 0 表示运行健康，3 表示未启动，1 表示健康异常或前次退出不干净。端口不可用时先确认是否有另一个服务占用，再修正配置。诊断中的 NVML 警告允许 CPU 开发流程继续；在 Linux 环境检查驱动和服务用户访问权限。接口可用性以 `/v1/capabilities` 为准。

## 备份、恢复和清理

```bash
./scripts/backup.sh
# 或将数据库备份保存在独立卷
./scripts/backup.sh --directory /mnt/backup/dramaforge
```

命令使用 SQLite Online Backup API 读取已提交数据，包括尚在 WAL 中的提交。每次创建独立文件并执行 `PRAGMA quick_check`。数据库快照不包含媒体或配置。

要获得一致的完整备份，停止服务及所有资产和数据库写入者，备份 SQLite、全部 `storage_root` 业务文件、自定义 YAML 和敏感的 `.env`，并分别保管权重和外部推理配置。恢复前同样停止所有写入者，先打包现场的数据库及其 WAL/SHM 文件，人工校验备份与媒体归档属于同一批次，再恢复数据库快照和媒体。不要将旧数据库的 WAL/SHM 与恢复后的快照混放。资产记录可能包含绝对文件路径，恢复优先使用相同的存储路径。用 `migrate.sh current` 和 `doctor.sh` 检查后再启动。受控孤立文件清理命令见 [媒体资产说明](media-assets.md)。

## Linux RTX 4090 实机清单

1. 运行 `nvidia-smi`，核对 GPU 型号、驱动及当前计算进程。
2. 运行 `scripts/doctor.sh`。对照 NVML 和 `nvidia-smi` 的 UUID 与显存读数，允许采样时刻造成的空闲显存差异。
3. 检查 GPU 锁目录的权限和所在本地文件系统。所有协作进程使用相同数据库及锁目录。
4. 使用 Bearer API Key 请求 `GET /v1/gpu/status` 和 `GET /v1/gpu/leases`。核对设备、允许列表、计算进程和阻塞原因。
5. Phase 2 使用真实 GPU 测试执行器或推理引擎确认低显存时进入 `waiting_gpu`，以及任务结束或取消后确认 GPU 实际释放。模拟数据只用于本地工程验收。
