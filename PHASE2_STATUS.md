# Phase 2 状态

## Phase 2.1 Tela CLI 基础执行器

DramaForge-Server 使用纯 Tela CLI 架构。此前的 Tela HTTP 适配预留已移除，旧配置键仅用于兼容读取。Phase 1 的数据库、任务状态机、资产处理及 GPU 租约继续使用，Alembic head 为 `e56117ac409a`。

- 基础执行器使用受控 argv、独立进程组、有界实时日志、实际退出状态和取消、超时回收。
- 调度器在独占租约及当前 attempt 所有权检查后允许启动子进程。不能确认相关进程及 GPU 停止时，保留阻塞租约和工作目录。
- 输出需满足受控路径和媒体验证才会通过现有资产服务发布。CPU Mock 在开发和测试环境仍可使用。
- 当前 macOS 的 `command -v tela` 无结果。实跑 `tela-doctor.sh` 返回 `TELA_NOT_INSTALLED` 和 `NVMLError_LibraryNotFound`，未执行真实 Tela 命令。沙箱不允许读取 `ps`，旧服务进程诊断报告未知。
- 以下阶段才适配并在 Linux RTX 4090 上验证实际 H3 参数、权重、真实推理及取消后 GPU 释放。Phase 2.1 的模拟 CLI 和模拟 GPU 测试不作为实机证据。

### 实际验证

- pytest 收集 114 项，114 项通过，包含上一阶段 93 项和本轮新增 21 项。真实子进程测试覆盖实时 stdout/stderr、受限日志、退出码、独立进程组、取消与超时、宽限期后强制终止。
- 模拟 GPU 调度测试验证等待租约前不启动子进程、成功产物登记、零退出码但文件缺失或无效时失败、取消及超时资源释放、终止无法确认时阻塞租约。
- Ruff 通过，mypy 检查 43 个源码文件通过，compileall 与 `bash -n scripts/tela-doctor.sh` 退出码均为 0。诊断 JSON 实际保存到临时目录，权限为 `0600`。当前版本 head 经 Alembic 工具确认为 `e56117ac409a`。

说明见 [Tela CLI](docs/tela-cli.md) 与 [能力证据](docs/tela-cli-capabilities.md)。

## Phase 2.2 H3 Image

- `POST /v1/images/generations` 支持文生图、单参考图和多参考图。参考图使用已验证的静态图片资产，按请求顺序复制到 attempt。随机 Seed 在首次入队时保存，幂等请求和重试沿用该 Seed。
- 使用 Tela v0.5.24 文档确认的单帧渲染、提示词文件、重复 `--ref`、Euler 和 INT8 CLI 映射。活跃租约和任务所有权检查通过后启动子进程。输出通过真实 PNG 解码、单帧和尺寸检查后才由 AssetService 发布并关联任务。
- 配置支持多个默认关闭的 H3 Image 模型。模型和能力 API 分别呈现文档、实现、目标 CLI 帮助检查和操作者实机验收状态。模型启用需匹配 CLI 版本、帮助、配置权重指纹、可调度设备 UUID 与已验收任务类型。
- Alembic head 仍为 `e56117ac409a`。任务和资产复用现有表。

### 本轮文件

- 新增 `app/api/v1/images.py`、`app/engines/tela/models/{__init__,catalog,h3_image}.py`、`tests/test_h3_image_api.py`、`tests/test_h3_image_config.py`、`docs/h3-image.md`。
- 修改 `app/main.py`、`app/config/settings.py`、`app/engines/base.py`、`app/engines/tela/{capabilities,command_builder}.py`、`app/tasks/{runner,service}.py`。
- 更新 `.env.example`、`configs/{config,models}.example.yaml`、`README.md`、`README.zh-CN.md`、`docs/tela-cli.md`、`docs/tela-cli-capabilities.md` 和本文件。

### 实际验证

| 命令 | 结果 |
| --- | --- |
| `.venv/bin/python -m pytest --collect-only -q` | 145 项，新增 31 项 |
| `.venv/bin/python -m pytest -q` | 145 通过、0 失败，89 条依赖弃用警告 |
| `.venv/bin/python -m ruff check .` | All checks passed |
| `.venv/bin/python -m mypy app` | Success，47 个源码文件 |
| `.venv/bin/python -m compileall app` | 退出码 0 |

模拟子进程与模拟 GPU 覆盖真实 PNG 文件生成、输出登记与下载、参考图原始字节和顺序、提示词文件处理、Seed 复用、运行中取消和重试。不可用模型、帮助旗标不匹配、权重变化、无 GPU、异常输出均有回归测试。

本地缺少 Tela 和 NVIDIA GPU。目标 Linux 二进制的帮助、INT8 权重可运行性、实际支持的参数范围、参考条件、负向提示词效果、显存峰值和取消后 GPU 回收待实机验收。默认 H3 Image 配置保持禁用。实机命令和开启流程见 [H3 Image](docs/h3-image.md#linux-实机验收)。

## Phase 2.3 H3 Video

- `POST /v1/videos/generations` 复用现有 Bearer 认证、幂等提交、SQLite 调度、GPU 独占租约、任务取消重试、资产登记及下载。FL2VA 支持文生视频、首帧、尾帧和首尾帧。Ref2VA 支持有序参考输入。参考视频和外部单音轨需要各自的目标组合验收。
- v0.5.24 映射使用固定 24 fps 和 `17k + 5` 帧数。请求时长向上对齐，任务保留原始值、实际执行帧数及计划时长。基础 Euler、LightX2V 8 步、Pika 6 步预设分别绑定 LoRA 和采样参数。视频 CLI 默认超时为 3600 秒，可单独配置。
- 验收按配置、生成模式、参考媒体数、音频和负向提示词组合记录，复用 CLI 版本、帮助、权重指纹与 GPU UUID 匹配。模型 API 只列出通过当前安装检查的可用组合。
- MP4 发布前核对真实视频流、H.264、宽高、帧率、帧数、视频流时长和音轨状态。缺失帧数时执行有超时的 ffprobe 帧计数。记录音频编码、采样率、声道和可观测的音视频起止时间差。
- 新增 `app/api/v1/videos.py`、`app/engines/tela/models/h3_video.py`、`app/media/video_output.py`、`tests/test_h3_video.py` 和 `docs/h3-video.md`。
- 修改 `app/main.py`、`app/api/v1/images.py`、`app/config/settings.py`、`app/engines/base.py`、`app/engines/tela/engine.py`、`app/engines/tela/models/{catalog,h3_image}.py`、`app/media/{probe,types}.py`、`app/tasks/{runner,service}.py`，同步更新模型、启动配置示例、README 和 Tela CLI 文档。
- 临时 SQLite 迁移和资产回归继续通过，Alembic head 保持 `e56117ac409a`。

| 本地验证 | 实际结果 |
| --- | --- |
| `pytest --collect-only -q` | 收集 164 项，新增 19 项 |
| `pytest -q` | 164 通过，0 失败，106 条依赖弃用警告 |
| `ruff check .` | All checks passed |
| `mypy app` | Success，50 个源码文件 |
| `compileall app` | 退出码 0 |

测试使用独立模拟 CLI、模拟 GPU 和 FFmpeg 实际生成的小尺寸 MP4，覆盖参数映射、时间轴、音频、封面流拒绝、取消、超时、重试和下载。四个视频模型示例均默认禁用。本地缺少目标 Tela CLI 与 NVIDIA GPU，真实权重加载、各模式画面和音频表现、实际显存峰值及 GPU 回收待 [RTX 4090 实机验收](docs/h3-video.md#rtx-4090-实机验收)。

## Phase 2.4 Linux 验收工具与性能观测

- `scripts/tela-doctor.sh` 导出系统、依赖、CPU 架构、内存与磁盘、目标版本和帮助、缺失参数、模型依赖与 NVML 信息的脱敏 JSON。已有模型路径可通过显式模型目录白名单使用受控符号链接。
- `scripts/tela-accept.sh` 在 Linux 本机持有与服务相同的存储锁后，使用现有 SQLite 队列、GPU 锁与租约、CLI 监督进程和资产发布机制执行专用验收任务。基准计划支持重复与交替执行。取消、超时及无法确认终止时遵守现有 GPU 回收规则。
- 报告记录排队、GPU 等待、CLI 启动和监督总时长、媒体校验、发布、任务总时长、产物元数据与 GPU 前后及采样状态。尚未核实的模型加载、推理、VAE 和编码分项返回 `null`。峰值为整卡占用的样本最大值。
- 真实候选要求产物合格、租约释放、GPU 空闲并看到 CLI PID 在目标设备上。候选绑定当前配置、权重指纹及执行参数组合。操作者核对结果后手工启用，工具不改模型启用状态。模拟报告不生成启用候选。
- 新增 `app/ops/tela_acceptance.py`、`app/ops/tela_diagnostics.py`、`scripts/tela-accept.sh`、`configs/tela-acceptance.example.json`、`tests/test_tela_acceptance.py` 与 `docs/phase2-acceptance.md`。
- 修改 `app/config/settings.py`、`app/api/v1/{images,videos}.py`、`app/engines/tela/{command_builder,doctor,engine,executor}.py`、`app/engines/tela/models/{catalog,h3_image,h3_video}.py`、`app/tasks/{runner,service}.py`、`configs/config.example.yaml`、`.env.example`、`docs/h3-image.md`、`docs/h3-video.md` 及本文件。
- Alembic head 仍为 `e56117ac409a`。本地诊断使用临时 SQLite 地址及存储配置，返回 `Darwin`、`TELA_NOT_INSTALLED` 和 `NVMLError_LibraryNotFound`，并列出五个模型示例。未生成真实推理验收结果。

| 命令 | 实际结果 |
| --- | --- |
| `.venv/bin/python -m pytest --collect-only -q` | 收集 171 项，新增 7 项 |
| `.venv/bin/python -m pytest -q` | 171 通过，0 失败，109 条依赖弃用警告 |
| `.venv/bin/python -m ruff check .` | All checks passed |
| `.venv/bin/python -m mypy app` | Success，52 个源码文件 |
| `.venv/bin/python -m compileall app` | 退出码 0 |

RTX 4090 上的目标 CLI、实际权重、图片和视频各模式、连续运行耗时、GPU 映射及回收均待 [Linux 实机验收](docs/phase2-acceptance.md)。`--shots` / `--guides` 分析已记录，批量吞吐和中途失败行为待实机数据。
