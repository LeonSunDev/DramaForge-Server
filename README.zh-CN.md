# DramaForge-Server

[English](README.md) | [简体中文](README.zh-CN.md)

DramaForge-Server 是由 Tela CLI 驱动的统一 AI 媒体生成服务，提供图片与视频生成、持久化任务调度、GPU 资源管理和媒体资产管理。

面向 DramaForge Desktop 及其他可调用 HTTP API 的应用，支持自托管和本地优先推理。

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57)
![Tela CLI](https://img.shields.io/badge/Inference-Tela%20CLI-3949AB)
![NVIDIA CUDA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900)
![Self-hosted](https://img.shields.io/badge/Deployment-Self--hosted-475569)
![Development status](https://img.shields.io/badge/Status-In%20development-EAB308)

[快速开始](#快速开始) · [核心功能](#核心功能) · [API 接口](#api-接口) · [项目文档](#项目文档)

## 项目介绍

DramaForge-Server 将本地图片和视频推理封装为带身份认证的 HTTP API。客户端可以上传源素材、提交耗时任务、查看进度并下载经过校验的产物。持久化任务队列和 GPU 独占租约负责单机推理调度，为 AI 动画、漫剧、短剧及其他影视内容制作流程提供推理基础设施。

服务直接启动 Tela CLI 子进程并使用本地安装的权重。找不到 Tela CLI 时，Linux GPU 安装器从维护者的阿里云 OSS 镜像下载 Tela v0.5.26 源码 ZIP，并使用其中的 `install.sh`；随后按 NVIDIA 驱动选择 cu128/cu134 CLI 包，优先从 OSS 下载，失败时回退到 GitHub Releases。OSS 镜像提供 v0.5.26 的 Linux 和 Windows 包；本服务安装 Linux 包。安装检查接受 v0.5.24 和 v0.5.26。可按需运行实机测试评估 CLI 和权重。安装器会把确认后的绝对路径保存到项目 `.env` 的 `DF_TELA__EXECUTABLE`，供服务和诊断共用。下载时会显示已接收字节数；服务端提供文件总大小时也会显示百分比。安装器可按需下载模型权重，不会启动 `tela serve`，也不依赖单独运行的 Tela Server。DramaForge Desktop 通过 HTTP API 接入，其他客户端也可直接调用服务端 API。

## 为什么使用 DramaForge-Server

- **统一媒体和推理 API。** 素材上传一次即可通过资产 ID 在多个任务中复用，产物和元数据也通过同一 REST API 获取。
- **持久化执行。** SQLite 保存任务、事件和执行记录。客户端可以使用幂等键、取消、显式重试和重启恢复机制管理长耗时请求。
- **协调本地推理。** GPU 独占租约、受控子进程和离线模型访问让部署者掌控设备使用、文件路径和模型权重。
- **可复用的适配器。** 新适配器通过引擎注册表与执行接口复用任务调度、GPU 分配和资产发布流程。

## 核心功能

| 模块 | 已实现能力 |
| --- | --- |
| **图片生成** | 文生图、单参考图和多参考图生成，保留参考图顺序。支持服务端预设及参数限额、Seed 持久化，以及发布前的 PNG 解码和尺寸校验。 |
| **视频生成** | FL2VA 支持文生视频、首帧、尾帧和首尾帧条件生成。Ref2VA 支持有序参考输入。两者均支持原生音频和无声输出。Ref2VA 可在明确配置后使用参考视频。独立音频轨也需单独配置，用于没有参考视频的任务。 |
| **视频后处理** | H3 FaceFix 接受源视频和同步遮罩视频，可选角色参考图；CPU 人脸检测与跨帧跟踪生成羽化遮罩。SeedVR2 对已上传视频执行 2 倍超分。任务复用持久化队列和资产衍生关系。 |
| **视频时间轴** | 固定 24 fps，帧数须符合 `17k + 5`。时长请求向上对齐到支持的帧数。发布前校验 MP4 的 H.264 编码、尺寸、帧率、帧数、时长和音轨数量。 |
| **任务调度** | SQLite 持久化队列，支持优先级排序、原子领取、执行所有权和心跳、幂等提交、取消、重试及启动恢复。执行期间采集有界 CLI 日志，客户端可轮询最近的日志和任务事件。 |
| **GPU 管理** | 通过 NVML 监控 NVIDIA 设备、UUID、空闲显存和计算状态。独占租约和跨进程文件锁协调设备访问。显存条件未满足时任务可等待。进程退出或 GPU 状态无法确认时，调度器可保留阻塞租约。 |
| **媒体资产** | 上传图片、视频和音频，提取元数据、验证媒体结构并按 SHA256 内容去重。支持单区间 Range 下载、受保护或被引用资产的删除限制、来源和衍生关系、容量检测及带预览的离线清理。 |
| **部署与运维** | Python 虚拟环境安装，服务前台和后台运行控制，健康和就绪检查，Alembic 迁移、SQLite 在线备份、环境诊断及 Bearer API Key 认证。 |

## 系统架构

```mermaid
flowchart TD
    client["客户端应用"] --> api["FastAPI REST API"]
    api --> jobs["任务服务"]
    api --> models["模型注册表与 H3 配置"]
    api --> assets["资产服务"]
    api --> gpu["GPU 资源管理器"]
    jobs --> db[("SQLite")]
    db --- events["任务事件与执行记录"]
    db --> scheduler["任务调度器"]
    scheduler --> gpu
    gpu --> locks["独占租约与文件锁"]
    locks --> db
    gpu --> nvml["NVML 监控"]
    nvml --> device["NVIDIA GPU"]
    scheduler -->|取得 GPU 资源后| engine["推理引擎适配器"]
    models --> engine
    engine --> cli["Tela CLI 执行器"]
    cli --> device
    scheduler -->|产物校验后发布| assets
    assets --> db
    assets --> storage[("本地媒体存储")]
    assets --> validation["Pillow and ffprobe"]
    cli --> ffmpeg["FFmpeg 编码"]
```

## 支持的模型

以下模型配置来自 [`configs/models.example.yaml`](configs/models.example.yaml)，均为 `enabled: true`。运行无需填写 `verification`。

| 模型及配置 ID | 模态 | 支持的任务 | 适配器 | 实现状态 | 实机验收 |
| --- | --- | --- | --- | --- | --- |
| MiniMax H3 Image INT8 · `h3-image-int8` | 图片 | 文生图、单参考图、多参考图 | H3 Image / Tela CLI | 已实现 · 本地模拟推理测试 | 待验收 |
| MiniMax H3 FL2VA INT8 · `h3-fl2va-int8` | 视频 | 文本、首帧、尾帧、首尾帧 | H3 FL2VA / Tela CLI | 已实现 · 本地模拟推理测试 | 待验收 |
| FL2VA LightX2V 8-step · `h3-fl2va-turbo-int8` | 视频 | 同 FL2VA，使用 LightX2V LoRA 预设 | H3 FL2VA / Tela CLI | 已实现 · 本地模拟推理测试 | 待验收 |
| MiniMax H3 Ref2VA INT8 · `h3-ref2va-int8` | 视频 | 单个或多个有序参考输入 | H3 Ref2VA / Tela CLI | 已实现 · 本地模拟推理测试 | 待验收 |
| Ref2VA Pika 6-step · `h3-ref2va-pika-int8` | 视频 | 同 Ref2VA，使用 Pika LoRA 预设 | H3 Ref2VA / Tela CLI | 已实现 · 示例配置已在本地校验 | 待验收 |
| SeedVR2 3B INT8 / 7B Sharp FP16 · `seedvr2-3b-int8` / `seedvr2-7b-sharp-fp16` | 视频后处理 | 2 倍视频超分 | Tela CLI `--upscaler` | 已接入 · 示例配置默认关闭 | 待验收 |

**已实现（Implemented）**指服务端适配器和预设已实现。**本地测试（Locally Tested）**涵盖配置校验和模拟 CLI、模拟 GPU 执行，可生成用于测试的 PNG 和 MP4。**实机验收（Hardware Verified）**可在目标 Linux 环境运行真实推理并保存测试报告。服务运行无需验收记录。RTX 3080 Ti 12 GB 和 RTX 4090 24 GB 均可作为目标，项目不强制要求其中任一型号。**计划中（Planned）**的功能见[开发路线](#开发路线)。

## 技术栈

| 层次 | 组件 |
| --- | --- |
| 运行时和 HTTP | Python 3.11+、asyncio、FastAPI、Uvicorn、Pydantic、Pydantic Settings |
| 持久化 | SQLAlchemy asyncio、aiosqlite、SQLite、Alembic |
| 媒体与推理 | Pillow、FFmpeg、ffprobe、Tela CLI、NVIDIA CUDA 和 NVML |
| 开发工具 | pytest、pytest-asyncio、Ruff、mypy |

## 系统要求

| 环境 | 要求 |
| --- | --- |
| **本地开发** | macOS 或 Linux，带 `venv` 和 `pip` 的 Python 3.11+，Python 内置 SQLite 3.35+，PATH 中包含 FFmpeg 和 ffprobe。开发用 Mock 引擎可在 CPU 上运行，无需 Tela 或 GPU。 |
| **GPU 推理** | Linux、目标 Tela 构建支持的 NVIDIA GPU 和驱动、NVML、Tela CLI（安装检查接受 v0.5.24 和 v0.5.26；可通过 `--tela-version VERSION` 指定版本）和本地模型权重。按实际模型和工作负载预留显存、系统内存及磁盘空间。当前模型映射和验收记录绑定 Tela **v0.5.24**；使用 v0.5.26 时请检查 CLI 兼容性。RTX 3080 Ti 12 GB 与 RTX 4090 24 GB 都可验收。 |

## 快速开始

### 安装并启动

```bash
git clone https://github.com/LeonSunDev/DramaForge-Server.git
cd DramaForge-Server
bash scripts/install.sh --gpu --start
```

安装器创建或复用 `.venv`，初始化缺失配置和 API Key，检查 NVIDIA 驱动及 CUDA 兼容性，安装 Python 依赖，迁移 SQLite，并将脱敏的 Tela 诊断报告保存到 `runtime/diagnostics/`。Linux x86_64 且 NVIDIA 驱动受支持时，`--gpu` 会复用 v0.5.24 或 v0.5.26；找不到 Tela 时，从阿里云 OSS 下载 Tela v0.5.26 源码 ZIP，并运行其中的 `install.sh` 获取对应 CLI。OSS 镜像提供 v0.5.26 的 Linux 和 Windows CLI 包；本服务按驱动选择并安装 Linux 包。下载期间会显示已接收字节数和可用百分比。确认后的绝对路径保存到 `.env` 的 `DF_TELA__EXECUTABLE`，供服务和诊断共用。版本变化后建议重新测试推理。macOS 会跳过不支持的 GPU CLI 下载，CPU Mock 开发仍可使用。安装器不会安装驱动或 CUDA Toolkit。可选下载模型权重，不会自动启用 Tela 引擎，也不会启动 `tela serve`。服务默认监听 `127.0.0.1:8766`。

安装阶段会运行 FFmpeg 和 ffprobe 的版本检查。默认工具不可用时，安装器会根据系统使用包管理器（Ubuntu/Debian 使用 apt-get，Fedora/RHEL 使用 dnf 或 yum，Arch 使用 pacman，macOS 使用 Homebrew）。Linux root 用户直接安装，其他用户通过 sudo 安装。自定义的 `DF_FFMPEG_BINARY` 和 `DF_FFPROBE_BINARY` 路径会保留并要求通过验证。`--check` 和 `scripts/doctor.sh` 只检查，不安装系统依赖。

安装时可选择从 Hugging Face 或 ModelScope（魔搭）下载缺失的配置权重。例如

```bash
bash scripts/install.sh --model-mount /mnt/models --download-models required --model-source modelscope
bash scripts/install.sh --download-models all --model-source huggingface
```

`required` 包含已配置的 H3 基础图片和视频权重，`all` 还尝试下载已登记来源的 LoRA 和 SeedVR2 权重。默认来源为 `huggingface`。交互安装会询问是否下载及来源，直接回车跳过。非交互安装需显式指定 `--download-models`。已有文件和挂载软链接会复用。下载保存在 `model/.downloads/`，中断后可重新运行。部分可选权重没有登记来源或在所选平台不可用，需要手动准备。下载前请确认磁盘空间及各模型许可。详见[部署说明](docs/deployment-linux.md)。

新建模型配置默认启用。Tela 引擎需在服务配置中启用。安装时可输入已有模型挂载目录，安装器只为配置中的权重创建软链接；直接回车会跳过模型处理。使用 `--skip-tela` 可只安装基础服务；`--check` 只读检查且不会安装或修改配置；检测到不兼容 CLI 时，可用 `--install-tela` 安装独立版本。使用 `--tela-version 0.5.26` 可指定版本，`--tela-install-dir PATH` 可指定独立安装前缀。

安装摘要会列出 GPU UUID、架构、总显存与空闲显存、驱动、系统内存和初始预算建议：8 GB 显存建议 6 GiB，12 GB 建议 10 GiB，16 GB 建议 14 GiB，24 GB 建议 20 GiB。其他显存规格按实际空闲显存并预留安全空间计算。这些数值仅供初始配置，可保留 `vram_budget: auto`；独占 GPU 租约会在执行前复核空闲显存。模型可配置 Tela 的 `ram_budget` 与 `spill_dir`。INT8/INT4 预设要求权重类型匹配，服务不会下载 INT4 权重或转换 INT8 权重。Tela v0.5.24 官方[版本化 CLI 文档](https://github.com/sfumato-ai/tela/blob/v0.5.24/docs/cli.md)包含 `--vram-budget`、`--ram-budget`、`--spill-dir` 和 H3 INT4 量化说明。

首次部署到已挂载且可写的数据盘时，可指定数据目录和已有模型挂载目录。`--start` 会验证托管实例的 `/health` 和 `/ready` 均可用。

```bash
bash scripts/install.sh --gpu \
  --storage-root /data/dramaforge \
  --model-mount /mnt/models \
  --port 8766 \
  --start
```

安装器保留已有配置值和模型文件。安装参数与已有配置冲突时会报错。进程环境变量仍优先于 `.env` 和 YAML。无人值守安装可用 `--non-interactive`，在可信终端显式查看有效密钥可用 `--show-key`，只读诊断可用 `--check`。[安装参数与部署说明](docs/deployment-linux.md)

### 使用 CPU Mock 引擎在本地运行

首次配置纯 CPU 开发环境时，在同一项目目录运行：

```bash
bash scripts/install.sh --environment development
bash scripts/start.sh --foreground
```

在另一个终端检查服务就绪状态并提交 Mock 任务。先在客户端终端将 `DF_API_KEY` 设为服务当前配置的值。

```bash
base=http://127.0.0.1:8766
curl -fsS "$base/health"
curl -fsS "$base/ready"

curl -fsS "$base/v1/dev/mock-jobs" \
  -H "Authorization: Bearer $DF_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"parameters":{"example":true}}'
```

使用返回的 `job_id` [查询状态并下载结果](#查询取消或下载任务)。完成的 Mock 任务会生成一张测试用 PNG。

### 配置 Linux GPU 推理

安装成功表示基础服务与诊断流程已准备就绪。新生成的模型配置默认启用，Tela 引擎可在服务配置中启用。

模型根目录是项目根目录下的 `model/`。输入挂载目录后，安装器会递归按配置中的权重文件名查找，并在 `model/diffusion_models/`、`model/text_encoders/`、`model/vae/`、`model/loras/` 下创建文件软链接；挂载目录内部可以是任意层级，不复制权重。找不到、重复或已有冲突的文件会提示，已有文件不会覆盖。安装器也会查找 Pika H3 Flex、LightX2V Turbo、AnyFlow 2、MMH3 RealismSlider V1、pi-H3 1.5、CodecOPSD 和 TaoMate-RefVSR，找到的文件记录在 `model/h3-lora-catalog.json`，缺少的可选权重跳过。清单中的权重需按对应流程配置后使用。直接回车跳过模型处理。首次生成 `models.yaml` 时，安装器会根据可见 NVIDIA GPU 中显存最小的一张卡设置初始 VRAM 预算；未检测到 GPU 时保留 `auto`。模型文件被 Git 忽略，不会随源码上传。

1. 准备受支持的 NVIDIA 驱动。安装器依次检查 `--tela-bin`、已配置的 `DF_TELA__EXECUTABLE`、PATH、`$HOME/.local/bin/tela`、`/usr/local/bin/tela` 和受项目管理的目录。可执行文件必须真实存在，并通过版本、主帮助和 `render --help` 检查；安装检查接受 v0.5.24 和 v0.5.26。确认的绝对路径保存到项目 `.env` 的 `DF_TELA__EXECUTABLE`，服务和后续诊断共用。建议在目标环境测试模型推理。已有其他版本的 CLI 不会被替换，可用 `--install-tela` 安装独立版本，或用 `--skip-tela` 只安装基础服务。
2. 根据实际安装的权重编辑生成的 `models.yaml`。可按需参考 [Linux 实机测试指南](docs/phase2-acceptance.md) 测试推理。
3. 将所需模型的 `enabled` 和 `tela.enabled` 设为 `true`。重启服务并检查需要认证的 `/v1/capabilities`。

已有安装若 H3 Image 配置的权重路径仍为空，可在项目目录运行 `bash scripts/fix-h3-image-paths.sh`。脚本会备份 `models.yaml`，只修正 H3 Image 的 checkpoint、文本编码器和 VAE 路径，保留模型启用状态。

使用 `bash scripts/status.sh`、`bash scripts/stop.sh` 和 `bash scripts/restart.sh --background` 控制服务。如需升级数据库结构，重新安装前应先停止服务和其他数据库写入者。迁移工具会在修改已有数据库前创建经过校验的 SQLite 备份。[Linux 单机部署](docs/deployment-linux.md)

## 配置说明

进程环境变量优先于 `.env`，两者均优先于 YAML。服务默认读取项目根目录的 `config.yaml`。要选择其他 YAML 文件，请在进程环境中设置 `DF_CONFIG_FILE`。修改服务设置或模型配置后重启服务。

| 文件 | 用途 |
| --- | --- |
| [`.env.example`](.env.example) | 环境变量模板，含 API Key 占位符、监听地址、数据库、存储、媒体工具、调度器及可选 GPU 和 Tela 设置。 |
| [`configs/config.example.yaml`](configs/config.example.yaml) | 对应的 YAML 服务配置模板。可用环境变量覆盖 YAML 配置。 |
| [`configs/models.example.yaml`](configs/models.example.yaml) | 部署者管理的模型 ID、本地权重、量化方式、显存/内存预算、spill 目录、预设、限额。 |
| [`configs/models.low-vram.example.yaml`](configs/models.low-vram.example.yaml) | 默认启用的 INT4 图片/视频配置示例，包含匹配的本地权重路径及 10 GiB 初始预算。 |

| 模块 | 设置及默认值 |
| --- | --- |
| 服务和认证 | `DF_HOST=127.0.0.1`、`DF_PORT=8766`、`DF_ENVIRONMENT=development`、`DF_LOG_LEVEL` 和 `DF_API_KEY`。首次初始化配置时，如果没有有效密钥，安装器会生成密钥。 |
| 数据库和存储 | `DF_DATABASE_URL` 和 `DF_STORAGE_ROOT`。新安装默认在所选数据根下配置 SQLite 的绝对路径。使用可写路径，并将资产与临时文件放在同一本地文件系统。 |
| 媒体 | `DF_FFMPEG_BINARY`、`DF_FFPROBE_BINARY`、上传和媒体限额，以及控制上传容量阈值的 `DF_MIN_FREE_BYTES`。 |
| Tela CLI 和模型 | `DF_TELA__ENABLED`、`DF_TELA__EXECUTABLE`、`DF_TELA__MODEL_ROOT` 和 `DF_TELA__MODELS_FILE`。图片和视频推理超时分别由 `DF_TELA__EXECUTION_TIMEOUT_SECONDS` 和 `DF_TELA__VIDEO_EXECUTION_TIMEOUT_SECONDS` 设置。 |
| GPU | `gpu.allowed_devices`（UUID 或设备索引）、`gpu.min_free_vram_mb`、租约时间及可选锁目录。`gpu.rental_hourly_rate` 与 `gpu.rental_currency` 可选，用于按实测运行时长估算任务费用。每张 GPU 使用一个独占租约，并在启动前复核空闲显存。 |
| 任务调度 | `DF_JOB_MAX_ATTEMPTS`、`DF_JOB_EXECUTION_TIMEOUT_SECONDS`、`DF_SCHEDULER_POLL_INTERVAL_SECONDS` 和 `DF_SCHEDULER_SHUTDOWN_TIMEOUT_SECONDS`。 |

示例模型配置默认启用，Tela 引擎需在服务配置中启用。启用后服务检查权重、CLI 和 GPU，执行时继续校验参数并调度独占 GPU。实机测试可记录耗时、显存及利用率；可用 `bash scripts/compare-gpu-performance.sh 3080ti.json 4090.json` 对比报告。

## API 接口

[Swagger UI](http://127.0.0.1:8766/docs) · [OpenAPI JSON](http://127.0.0.1:8766/openapi.json)

所有 `/v1` 路由均使用 `Authorization: Bearer <DF_API_KEY>`。健康检查、就绪检查和 API 文档在配置的监听地址上无需认证。

| 用途 | 方法和路径 |
| --- | --- |
| 存活和就绪检查 | `GET /health`、`GET /ready` |
| 服务和引擎状态 | `GET /v1/system/info`、`GET /v1/capabilities`、`GET /v1/engines/tela/status` |
| 模型列表和能力卡 | `GET /v1/models`、`GET /v1/models/{model_id}` |
| 生成图片与视频 | `POST /v1/images/generations`、`POST /v1/videos/generations` |
| 人脸遮罩、H3 视频人脸修复、SeedVR2 超分 | `POST /v1/videos/face-masks`、`POST /v1/videos/face-fix`、`POST /v1/videos/upscale` |
| 任务列表和详情 | `GET /v1/jobs`、`GET /v1/jobs/{job_id}` |
| 取消和重试 | `POST /v1/jobs/{job_id}/cancel`、`POST /v1/jobs/{job_id}/retry` |
| 执行记录、日志和主产物 | `GET /v1/jobs/{job_id}/attempts`、`GET /v1/jobs/{job_id}/logs`、`GET /v1/jobs/{job_id}/content` |
| 上传和查询资产 | `POST /v1/assets`、`GET /v1/assets/{asset_id}` |
| 下载和删除资产 | `GET /v1/assets/{asset_id}/content`、`DELETE /v1/assets/{asset_id}` |
| 资产关系 | `GET /v1/assets/{asset_id}/sources`、`GET /v1/assets/{asset_id}/derivations` |
| GPU 状态和租约 | `GET /v1/gpu/status`、`GET /v1/gpu/leases` |
| 存储状态 | `GET /v1/storage/status` |
| 提交开发 Mock 任务 | `POST /v1/dev/mock-jobs`（开发和测试环境） |

### 上传参考图

在服务端项目目录执行示例，并在客户端终端设置 `DF_API_KEY`。准备一张名为 `reference.png` 的本地静态 PNG，或按实际情况修改路径。multipart 字段名为 `file`，首次上传和去重响应都会返回资产 `id`。

```bash
base=http://127.0.0.1:8766
reference_id=$(curl -fsS "$base/v1/assets" \
  -H "Authorization: Bearer $DF_API_KEY" \
  -F 'file=@reference.png;type=image/png' |
  .venv/bin/python -c 'import json, sys; print(json.load(sys.stdin)["id"])')
```

### 提交图片和视频任务

以下三条 H3 示例要求配置并启用对应模型 ID，并使用配置限额内的参数。使用开发机器时，可通过 [CPU Mock 流程](#使用-cpu-mock-引擎在本地运行)测试调度和下载。

**文生图**

```bash
curl -fsS "$base/v1/images/generations" \
  -H "Authorization: Bearer $DF_API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: h3-text-image-01' \
  -d '{"model_id":"h3-image-int8","prompt":"A ceramic bowl on a wooden table","width":1024,"height":1024,"seed":42}'
```

**单参考图生成**

```bash
curl -fsS "$base/v1/images/generations" \
  -H "Authorization: Bearer $DF_API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: h3-ref-image-01' \
  -d '{"model_id":"h3-image-int8","prompt":"Reimagine this scene at dusk","width":1024,"height":1024,"seed":42,"reference_asset_ids":["'"$reference_id"'"]}'
```

多参考图生成时，将多个资产 ID 按需要的顺序填入 `reference_asset_ids`。

**FL2VA 无声文生视频**

```bash
curl -fsS "$base/v1/videos/generations" \
  -H "Authorization: Bearer $DF_API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: h3-fl2va-video-01' \
  -d '{"model_id":"h3-fl2va-int8","mode":"text_to_video","prompt":"Ripples move across a lake at dusk","width":768,"height":512,"frames":73,"seed":42,"audio_mode":"none"}'
```

生成接口返回 HTTP `202 Accepted`，JSON 示例为 `{"job_id":"<job-id>","status":"queued","idempotent_reuse":false}`。仅对相同请求复用 `Idempotency-Key`，同一键用于不同请求体会返回 HTTP `409`。

### 查询、取消或下载任务

```bash
job_id='<job_id from submission>'
curl -fsS "$base/v1/jobs/$job_id" -H "Authorization: Bearer $DF_API_KEY"
```

轮询任务详情，查看 `status`、`progress` 和 `output_asset_id`。当排队或执行中的任务仍可取消时，可运行以下命令。

```bash
curl -fsS -X POST "$base/v1/jobs/$job_id/cancel" \
  -H "Authorization: Bearer $DF_API_KEY"
```

任务达到 `completed` 后即可下载主产物。图片或 Mock 任务保存为 `result.png`，视频任务保存为 `result.mp4`。

```bash
curl -fsS "$base/v1/jobs/$job_id/content" \
  -H "Authorization: Bearer $DF_API_KEY" -o result.png
```

## 项目结构

```text
DramaForge-Server/
├── app/
│   ├── main.py       # FastAPI 初始化、服务路由与启动流程
│   ├── api/          # 生成接口的请求处理
│   ├── config/       # 环境变量与 YAML 配置
│   ├── database/     # 异步 SQLite 模型及数据访问层
│   ├── engines/      # 引擎接口、Mock 引擎与 Tela 适配器
│   ├── gpu/          # NVML、设备策略、锁与租约
│   ├── media/        # 媒体探测与校验
│   ├── ops/          # 服务生命周期、诊断和运维命令
│   ├── services/     # 资产发布与资产关系
│   ├── storage/      # 清理与存储锁
│   └── tasks/        # 持久化任务状态和调度器
├── configs/          # 服务和模型配置模板
├── migrations/       # Alembic 迁移版本
├── scripts/          # 安装和服务控制命令
├── tests/            # 单元测试和集成测试
└── docs/             # 部署、API 和验收流程
```

## 开发指南

将开发依赖安装到项目虚拟环境中。本地测试使用临时数据库和存储目录、CPU Mock 引擎，以及用于 H3 集成测试的模拟 CLI 和 GPU。请安装 FFmpeg 和 ffprobe，供测试生成及检查媒体样本。

```bash
./scripts/install.sh --dev
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy app
.venv/bin/python -m compileall app
```

修改数据库结构时，将配置指向开发数据库，生成迁移版本并在审查后执行。[数据库迁移](docs/database-migrations.md)

```bash
.venv/bin/python -m alembic revision --autogenerate -m "describe schema change"
./scripts/migrate.sh upgrade
```

## 开发路线

- [x] FastAPI 核心服务
- [x] 数据库结构和迁移
- [x] 媒体资产管理
- [x] 持久化任务调度
- [x] GPU 独占资源管理
- [x] Tela CLI 执行引擎
- [x] H3 Image 适配器
- [x] H3 Video 适配器
- [x] H3 FaceFix（调用方提供源视频和同步遮罩）
- [x] SeedVR2 视频超分接入
- [x] 部署和运维工具
- [x] DramaForge Desktop API 集成
- [ ] 按需进行 Linux GPU 实机验收
- [ ] 真实图片和视频生成基准测试
- [x] 视频人脸检测和跟踪
- [x] 时序人脸遮罩生成
- [ ] 批量推理优化

## 项目文档

| 主题 | 指南 |
| --- | --- |
| 部署与运维 | [Linux 单机部署](docs/deployment-linux.md) · [数据库迁移](docs/database-migrations.md) |
| 媒体与调度 | [媒体资产](docs/media-assets.md) · [持久化任务调度](docs/job-scheduler.md) · [GPU 调度](docs/gpu-scheduler.md) |
| 推理配置 | [Tela CLI 集成](docs/tela-cli.md) · [Tela CLI 能力](docs/tela-cli-capabilities.md) · [H3 Image](docs/h3-image.md) · [H3 Video](docs/h3-video.md) |
| 视频后处理 | [H3 FaceFix 与 SeedVR2](docs/video-postprocessing.md) · [视频人脸跟踪与遮罩](docs/face-masks.md) |
| 验收情况 | [Phase 1 验收](docs/phase1-acceptance.md) · [Phase 2 Linux 实机验收](docs/phase2-acceptance.md) · [Phase 2 开发状态](PHASE2_STATUS.md) · [Phase 3 视频后处理](PHASE3_STATUS.md) |

## 安全说明

- API 使用共享 Bearer Key，生产环境需要使用非占位密钥。服务默认监听回环地址。需要远程访问时，先配置 TLS 和访问限制，再对外开放服务。
- 部署者选择可信的 Tela 可执行文件并管理模型路径。客户端只提交资产 ID 和生成参数。服务在每次执行的独立目录中隔离输入和输出，构造参数数组并直接启动 CLI，无需 Shell。
- 执行器在启动 Tela 前核验任务所有权和 GPU 独占租约。无法确认进程退出或 GPU 状态时，租约可能保持阻塞。
- Tela 使用配置好的本地权重离线运行，禁用自动下载。部署方式为单实例自托管，使用一个服务 worker 和共享资产存储。

## 贡献指南

欢迎提交 Issue 报告缺陷或提出功能需求。报告缺陷时请写明复现步骤、相关版本并附脱敏日志。提出需求时请描述工作流和期望的 API 行为。提交 Pull Request 时说明改动、运行开发检查，并同步更新 API 示例与中英文 README。附上相关测试结果，并注明推理检查使用的是模拟设备还是真实硬件。

## 致谢

DramaForge-Server 是独立集成项目。感谢 [Tela](https://github.com/sfumato-ai/tela)、[MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3)、[MiniMax H3 Image](https://github.com/MiniMax-AI/MiniMax-H3-Image)、[FastAPI](https://fastapi.tiangolo.com/)、[SQLAlchemy](https://www.sqlalchemy.org/)、[FFmpeg](https://ffmpeg.org/) 和 [Pillow](https://python-pillow.org/)。

## 许可证

版权所有 © 2026 LeonSunDev。DramaForge-Server 自身源码（包括 Tela 适配器）采用 Apache License 2.0。[许可证全文](LICENSE) · [版权声明](NOTICE)

项目采用的 Apache-2.0 不覆盖独立 Tela 推理引擎、MiniMax H3 或 H3 Image 模型权重及其他第三方组件。使用或再分发这些组件时，须遵守对应的上游许可证。[第三方许可声明](THIRD_PARTY_NOTICES.md)
