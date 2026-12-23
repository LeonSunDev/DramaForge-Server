# Linux 单机部署

服务以单实例、单 Uvicorn worker 模式运行。基础服务可在无 GPU 环境运行。Linux RTX 4090 实机验收按 [Phase 2 实机验收指南](phase2-acceptance.md)执行。

## 一键安装

准备 Python 3.11+ 及其 `venv`、SQLite 3.35+、FFmpeg 和 ffprobe。安装器优先使用可用的 uv，否则使用虚拟环境中的 pip。系统缺少这些工具时，通过系统包管理器安装。

```bash
git clone https://github.com/LeonSunDev/DramaForge-Server.git
cd DramaForge-Server
bash scripts/install.sh --gpu
bash scripts/start.sh --background
```

安装器创建或复用 `.venv`，初始化缺失的 `.env`、`config.yaml` 和 `models.yaml`，生成所需的 API Key，准备数据目录，迁移数据库并执行诊断。Linux 首次使用 `--gpu` 时默认选择 `production`，监听地址默认为 `127.0.0.1:8766`。用 `DF_INSTALL_PYTHON` 指定创建新虚拟环境的解释器。

```bash
bash scripts/install.sh --gpu \
  --storage-root /data/dramaforge \
  --model-root /model \
  --port 8766 \
  --start
```

请先由部署者挂载数据盘并授予服务账户读写权限。默认使用项目内的 `./data`。安装器会报告文件系统及剩余空间。已有独立 SQLite 路径保持有效，新建配置默认使用所选数据根下的绝对 SQLite 路径。

| 参数 | 用途 |
| --- | --- |
| `--gpu` / `--dev` | 安装 NVML 或开发依赖，可同时使用。 |
| `--storage-root PATH` / `--model-root PATH` | 设置本地数据根和模型根。相对路径以项目目录为基准。 |
| `--tela-bin PATH` | 选择已安装的 Tela 可执行文件，也可传入 PATH 命令。 |
| `--host HOST` / `--port PORT` / `--environment ENV` | 设置监听地址、端口和运行环境。 |
| `--start` | 安装成功后后台启动服务，并核验同一托管实例的 `/health` 和 `/ready`。已有的健康实例会复用。 |
| `--non-interactive` / `--show-key` | 前者禁止自动展示新生成的密钥，后者显式展示当前有效密钥。 |
| `--check` / `--help` | 使用现有虚拟环境做只读诊断，或查看帮助。 |

## 配置、安全与验收

- 进程环境变量优先于 `.env`，后者优先于 YAML。默认读取项目内的 `config.yaml`，可通过进程环境中的 `DF_CONFIG_FILE` 指向其他 YAML。安装参数用于初始化新配置。若与现有有效值冲突，先明确编辑对应设置再重试。
- 安装器保留现有配置和密钥，并将项目的 `.env` 设为 `0600`。有效的环境变量或 YAML 密钥继续生效。已有配置只含示例密钥时，需先换成独立密钥。首次交互安装可以显示一次新密钥。重复安装和非交互安装只在显式传入 `--show-key` 时显示完整密钥。
- 数据根下包含 `database/`、`assets/`、`temp/`、`jobs/`、`logs/`、`runtime/` 和 `backups/`。资产和临时目录须在同一本地文件系统。后台日志位于 `logs/server.log`，诊断报告保存在 `runtime/diagnostics/install-*/tela-capabilities.json`。
- 诊断结果按 `PASS`、`WARN`、`FAIL` 和 `NOT VERIFIED` 报告。缺少 Tela、GPU 或权重时，基础安装仍可完成。Tela 版本和帮助检查不会执行推理。真实推理需要部署者提供驱动、Tela CLI 和权重，完成 [H3 实机验收](phase2-acceptance.md)后再启用模型。
- 服务默认仅在回环地址监听。需要远程连接时，先配置 TLS 和访问限制。业务接口使用 `Authorization: Bearer <API Key>`。

## 更新与运维

运行同一安装命令即可更新依赖并检查数据库。数据库已到 Alembic head 时跳过迁移。存在待执行迁移时，安装器会检查托管实例、存储锁和已开始的 SQLite 写事务，并在变更前验证现有库的备份。维护窗口内需先停止服务以及所有可能写库的外部工具。

```bash
bash scripts/status.sh
bash scripts/stop.sh
bash scripts/install.sh --gpu
bash scripts/start.sh --background
```

后台启动由就绪检查确认。要在前台运行，使用 `bash scripts/start.sh --foreground`。遇到未知版本或有表却无版本的数据库，应先核对来源及结构。迁移和恢复工具见[数据库迁移](database-migrations.md)。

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
5. 按实机验收指南使用真实 GPU 测试执行器或推理引擎，确认低显存时进入 `waiting_gpu`，以及任务结束或取消后确认 GPU 实际释放。模拟数据只用于本地工程验收。
