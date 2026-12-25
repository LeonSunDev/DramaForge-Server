# Linux 单机部署

服务以单实例、单 Uvicorn worker 模式运行。基础服务可在无 GPU 环境运行。GPU 实机验收按 [Phase 2 实机验收指南](phase2-acceptance.md)执行；RTX 3080 Ti 12 GB 和 RTX 4090 24 GB 都可作为目标，项目不强制要求某个显卡型号或 24 GB 显存。

## 一键安装

准备 Python 3.11+ 及其 `venv`、SQLite 3.35+。`scripts/install.sh` 会先验证已配置的 FFmpeg 和 ffprobe；缺少默认工具时，会按 Ubuntu/Debian、Fedora/RHEL 或 Arch 使用对应包管理器安装，macOS 使用 Homebrew。Linux 非 root 账户需要 `sudo`。已有 `DF_FFMPEG_BINARY` / `DF_FFPROBE_BINARY` 自定义路径会保留；无效的自定义路径会明确报错。`--check` 和 `scripts/doctor.sh` 只验证，不安装系统依赖。Python 包安装器优先使用可用的 uv，否则使用虚拟环境中的 pip。

```bash
git clone https://github.com/LeonSunDev/DramaForge-Server.git
cd DramaForge-Server
bash scripts/install.sh --gpu --start
```

安装器创建或复用 `.venv`，初始化缺失的 `.env`、`config.yaml` 和 `models.yaml`，生成 API Key，准备数据目录，迁移数据库并执行诊断。Linux 首次使用 `--gpu` 时默认选择 `production`，监听地址默认为 `127.0.0.1:8766`。`--gpu` 还会检查 Tela CLI；没有兼容 CLI 时，从维护者的阿里云 OSS 镜像下载 Tela v0.5.26 源码 ZIP，并使用其中的 `install.sh` 安装 CLI。OSS 镜像提供 v0.5.26 的 Linux 和 Windows CLI 包；本服务按驱动选择 Linux cu128 或 cu134 包。下载阶段会显示已接收大小和可用的百分比。安装器接受 v0.5.24 和 v0.5.26。确认后的绝对路径保存到项目 `.env` 的 `DF_TELA__EXECUTABLE`，服务和诊断共用该配置。切换版本后建议测试推理。CLI 放在被 Git 忽略的 `tools/tela/` 下。用 `DF_INSTALL_PYTHON` 指定创建新虚拟环境的解释器。

安装器不会安装 NVIDIA 驱动、CUDA Toolkit、PyTorch 或 ComfyUI，仅在选择下载时获取模型权重，也不会启动 `tela serve`。Tela v0.5.24/v0.5.26 的官方发布资源要求至少 CUDA 12.8 / R570；驱动报告 CUDA 13.0 及以上时至少需要 R580。构建选择仍交给 Tela 安装器。输入模型挂载目录时，安装器会在项目 `model/` 内创建文件软链接；原权重保留在挂载目录。新建 Tela 与模型配置保持禁用，直到完成真实 GPU 验收。macOS 会跳过不支持的 GPU CLI 自动安装，CPU Mock 开发流程不受影响。

```bash
bash scripts/install.sh --gpu \
  --storage-root /data/dramaforge \
  --model-mount /mnt/models \
  --port 8766 \
  --start
```

请先由部署者挂载数据盘并授予服务账户读写权限。默认使用项目内的 `./data`。安装器会报告文件系统及剩余空间。已有独立 SQLite 路径保持有效，新建配置默认使用所选数据根下的绝对 SQLite 路径。

| 参数 | 用途 |
| --- | --- |
| `--gpu` / `--dev` | 安装 NVML 或开发依赖，可同时使用。 |
| `--face` | 安装 CPU 人脸检测和时序遮罩所需的 OpenCV 依赖，见[人脸遮罩指南](face-masks.md)。 |
| `--storage-root PATH` | 设置本地数据根。相对路径以项目目录为基准。 |
| `--model-mount PATH` | 可选的现有模型挂载目录。安装器递归查找配置中的文件，在项目 `model/` 下按类别创建软链接；省略时交互询问，回车跳过。 |
| `--download-models required\|all` | 下载缺失的基础 H3 权重，或同时尝试下载已登记的可选 LoRA 和 SeedVR2 权重。 |
| `--model-source huggingface\|modelscope` | 选择下载平台，默认 Hugging Face。 |
| `--tela-bin PATH` | 优先选择已安装的 Tela 可执行文件，也可传入 PATH 命令。路径必须通过版本与帮助检查，无效时安装失败。 |
| `--install-tela` | 允许在检测到不兼容 CLI 时安装独立的 latest CLI。可用 `--tela-version VERSION` 指定版本，不会覆盖原有二进制。 |
| `--skip-tela` | 跳过自动下载和安装，仅完成基础服务安装。 |
| `--tela-version VERSION` | 安装指定版本。默认使用官方 main 安装器的 `latest`；安装检查支持 `0.5.24` 和 `0.5.26`。需结合 `--gpu` 或 `--install-tela`。 |
| `--tela-install-dir PATH` | 设置 Tela 安装前缀。默认 `tools/tela/`；另一个版本会使用独立前缀。 |
| `--host HOST` / `--port PORT` / `--environment ENV` | 设置监听地址、端口和运行环境。 |
| `--start` | 安装成功后后台启动服务，并核验同一托管实例的 `/health` 和 `/ready`。已有的健康实例会复用。 |
| `--non-interactive` / `--show-key` | 前者跳过交互询问并隐藏新生成的密钥，后者显式展示当前有效密钥。 |
| `--check` / `--help` | 使用现有虚拟环境做只读诊断，或查看帮助。检查不会下载、安装或改写配置。 |

## 按需下载模型

安装时可选择 Hugging Face 或 ModelScope。交互模式默认跳过下载，无人值守时需明确传入参数。

```bash
bash scripts/install.sh --model-mount /mnt/models --download-models required --model-source modelscope --non-interactive
bash scripts/install.sh --download-models all --model-source huggingface --non-interactive
```

安装器先链接挂载盘中按配置文件名找到的权重，再下载缺失文件。基础范围包含配置中的 H3 图片、FL2VA、Ref2VA 及其编码器和 VAE，即使配置暂时关闭也会准备。全部范围还包括配置中的 LoRA 和超分权重。没有登记来源的可选文件会提示手动安装。所选平台缺少文件或网络失败时安装会报错，可修复后重试。平台 SDK 负责缓存和断点续传，文件保存在 `model/.downloads/` 并链接到对应类别目录。已有文件不覆盖。

下载仅发生在安装阶段。Hugging Face 下载会比对可用的大小和 SHA-256 元数据，两个平台都会检查 safetensors 文件结构。可通过环境变量 `HF_TOKEN` 或 `MODELSCOPE_API_TOKEN` 为需要认证的仓库提供令牌。部分第三方仓库仅在一个平台提供，安装器不会自动切换来源。请提前检查磁盘空间和各权重的许可。自定义模型及未登记的量化版本需自行准备。

## 配置、安全与验收

- 进程环境变量优先于 `.env`，后者优先于 YAML。默认读取项目内的 `config.yaml`，可通过进程环境中的 `DF_CONFIG_FILE` 指向其他 YAML。安装参数用于初始化新配置。若与现有有效值冲突，先明确编辑对应设置再重试。
- 安装器保留现有密钥，并将项目的 `.env` 设为 `0600`。有效的环境变量或 YAML 密钥继续生效。已有配置只含示例密钥时，需先换成独立密钥。首次交互安装可以显示一次新密钥。重复安装和非交互安装只在显式传入 `--show-key` 时显示完整密钥。
- 模型根目录使用项目内的 `model/`。提供挂载路径后，安装器将挂载目录登记为允许的权重来源，并按配置文件名创建软链接。旧的项目 `model` 若为目录软链接，会先保留为 `.model-link-backup-*`。本地 `models.yaml` 中的旧路径会转换为类别路径，原文件备份为 `models.yaml.bak-*`。进程中已有的 `DF_TELA__MODEL_ROOT` 和 `DF_TELA__MODEL_ALLOWED_ROOTS` 会优先于 `.env`，重启前请清除冲突的导出值。
- 安装器按 `models.yaml` 中配置的文件名查找权重并链接到 `model/` 下对应目录，包含 H3 模型依赖及 `upscale_models/` 中的 SeedVR2 checkpoint。已知 H3 LoRA 和适配器发现记录仍写入 `model/h3-lora-catalog.json`；未配置的可选权重跳过。SeedVR2 profiles 默认关闭，需由部署者配置并在目标机器验收后启用。
- 数据根下包含 `database/`、`assets/`、`temp/`、`jobs/`、`logs/`、`runtime/` 和 `backups/`。资产和临时目录须在同一本地文件系统。后台日志位于 `logs/server.log`，诊断报告保存在 `runtime/diagnostics/install-*/tela-capabilities.json`。
- Tela 检测顺序为显式 `--tela-bin`、配置的 `DF_TELA__EXECUTABLE`、PATH、`$HOME/.local/bin/tela`、`/usr/local/bin/tela`、项目管理目录。每个候选必须可执行，并成功回答版本、主帮助和 `render --help`。安装检查接受 v0.5.24 和 v0.5.26。无 CLI 时，安装器从维护者 OSS 获取 Tela v0.5.26 源码 ZIP；CLI 压缩包在 OSS 有对应版本时优先从 OSS 下载，失败时回退到官方 GitHub Releases。确认后的绝对路径保存到 `.env` 的 `DF_TELA__EXECUTABLE`，服务和诊断共用。模型验收证据绑定实际 CLI 版本，切换版本后需重新验收。若已有其他版本的 CLI，安装器不会自动覆盖；可明确传入 `--install-tela` 安装分离版本。
- 诊断结果按 `PASS`、`WARN`、`FAIL` 和 `NOT VERIFIED` 报告。缺少 Tela、GPU 或权重时，基础服务可使用 `--skip-tela` 安装。Tela 版本和帮助检查不会执行推理，也不会调用 `tela serve`。真实推理需要本机 NVIDIA 驱动、Tela CLI 和可选下载或自行准备的权重，可按需使用 [H3 实机测试](phase2-acceptance.md) 检查输出。驱动或 CUDA 不兼容、网络失败、安装器返回非零状态时，`--gpu` 安装以非零状态退出。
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

## 显存预算、低显存配置与实机验收

安装摘要读取 NVML 的 GPU UUID、型号、CUDA compute capability、总显存、空闲显存和驱动版本，并读取系统总内存与可用内存。初始预算建议为 8 GB 显存→6 GiB、12 GB→10 GiB、16 GB→14 GiB、24 GB→20 GiB；其他规格按当前空闲显存扣除安全预留计算。候选值不是推理承诺，也不会强制要求 RTX 4090 或 24 GB。

每个模型配置可设置 `vram_budget`、`ram_budget`、`spill_dir` 和 `quant`。例如 12 GB 卡可从 `vram_budget: 10gib` 起步，24 GB 卡可从 `vram_budget: 20gib` 起步；以实测任务为准。自定义预算会保留，并在 GPU 租约获取时和进程启动前复核 NVML 空闲显存。INT8 预设要求匹配 INT8/ConvRot 权重；INT4 预设使用 `dit: w4a8`、`text: int4`，要求对应 INT4 权重。安装器的内置下载列表不包含 INT4 权重，服务不会转换权重。v0.5.24 的 `--vram-budget`、`--ram-budget` 和 `--spill-dir` 由[官方版本文档](https://github.com/sfumato-ai/tela/blob/v0.5.24/docs/cli.md)确认；实际 CLI 的 render help 也必须列出所配置的参数。

示例模型默认 `enabled: true`。启用 Tela 引擎后无需填写 `verification`。执行器检查权重路径、量化配置和请求参数。租约仍独占一张 GPU；外部计算进程、显存不足或状态未知时，任务继续等待，不会启动推理。

可在 `gpu.rental_hourly_rate` 和 `gpu.rental_currency` 中填写 GPU 租用单价。真实任务元数据和验收报告记录 CLI 运行时长、采样显存峰值、利用率和估算费用；不配置单价时费用显示为空。收集两张 GPU 的成功实机验收报告后运行：

```bash
bash scripts/compare-gpu-performance.sh rtx-3080-ti-acceptance.json rtx-4090-acceptance.json
```

脚本只比较相同模型、生成参数、权重指纹、量化方式及预算下的成功实测任务。性能数值来自报告中的任务计时和 NVML 采样，缺少采样或租用单价时会明确标为未测/未配置。

## GPU 实机验收清单

1. 运行 `nvidia-smi`，核对 GPU 型号、驱动及当前计算进程。
2. 运行 `scripts/doctor.sh`。对照 NVML 和 `nvidia-smi` 的 UUID 与显存读数，允许采样时刻造成的空闲显存差异。
3. 检查 GPU 锁目录的权限和所在本地文件系统。所有协作进程使用相同数据库及锁目录。
4. 使用 Bearer API Key 请求 `GET /v1/gpu/status` 和 `GET /v1/gpu/leases`。核对设备、允许列表、计算进程和阻塞原因。
5. 按实机验收指南使用真实 GPU 测试执行器或推理引擎，确认低显存时进入 `waiting_gpu`，以及任务结束或取消后确认 GPU 实际释放。模拟数据只用于本地工程验收。
