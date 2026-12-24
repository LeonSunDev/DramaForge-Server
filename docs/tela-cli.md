# Tela CLI 推理执行器

DramaForge Desktop 通过 DramaForge-Server 的 HTTP API 提交任务。服务用现有 SQLite 队列和 GPU 租约调度独立 Tela CLI 子进程，直接使用服务控制的本地输入和输出文件。部署只需 Tela CLI 可执行文件及目标模型目录。旧的 `DF_TELA_URL` 和 YAML `tela.url` 仍可读取，已弃用且不会建立连接。独立运行的旧 Tela Server 或其他 CUDA 进程可能阻止取得租约。

`scripts/install.sh --gpu` 会在 Linux x86_64 上检测 CLI；安装检查接受 v0.5.24 和 v0.5.26。缺少时从维护者 OSS 获取 Tela v0.5.26 源码 ZIP，并运行其中的 `install.sh`；随后从 OSS 获取 v0.5.26 的 cu128/cu134 CLI 归档，失败时回退 GitHub。OSS 同时提供 Windows x86_64 的 cu128/cu134 ZIP 包；DramaForge-Server 当前安装器仅部署 Linux 包。确认的绝对路径写入项目 `.env` 的 `DF_TELA__EXECUTABLE`，供服务、诊断和后续启动使用。验收记录绑定实际 CLI 版本和权重，切换版本后需重新验收。安装器不会安装系统驱动、模型框架或模型权重。CPU 开发可继续使用 Mock 引擎。

```bash
bash scripts/install.sh --gpu --start
bash scripts/install.sh --gpu --skip-tela
bash scripts/install.sh --install-tela --tela-version 0.5.24 --tela-install-dir tools/tela-v0.5.24
bash scripts/install.sh --check
```

默认检测顺序是 `--tela-bin`、已配置的 `DF_TELA__EXECUTABLE`、PATH、`$HOME/.local/bin/tela`、`/usr/local/bin/tela`、项目管理的 Tela 目录。CLI 必须能运行并通过版本、主帮助和 `render --help` 检查。确认后，绝对路径存入 `.env`。兼容的 v0.5.24 和 v0.5.26 会复用；其他版本会报告原因和建议版本，不会覆盖。`--install-tela` 可在独立目录安装 latest CLI，也可结合 `--tela-version VERSION` 指定版本；模型验收记录仍须按实际 CLI 版本及权重指纹复核。若 `tela.enabled` 已开启，安装器会保留已有可执行文件与模型验收配置。

`--check` 是只读操作，不下载、安装或写入配置。`--gpu --skip-tela` 允许只装基础服务。macOS 跳过 GPU CLI 自动安装，不影响 CPU Mock。首次安装不会自动启用推理模型或启动 `tela serve`。

## 配置及实机诊断

`configs/config.example.yaml` 中的 `tela` 配置默认关闭。`.env` 中的 `DF_TELA__EXECUTABLE` 可保存确认过的绝对路径，包括独立工具目录或虚拟环境的 `bin/tela`。裸命令只在 PATH 的绝对目录中查找。服务端负责设置 `model_root`；可选 `working_directory` 是管理员控制的启动目录，默认让推理进程在当前 attempt 目录运行。通过 `tela.models_file` 加载 H3 Image 与 H3 Video 配置。启用条件和 Linux 验收命令见 [H3 Image](h3-image.md)。

```bash
command -v tela
DF_TELA__EXECUTABLE=/srv/tela/.venv/bin/tela ./scripts/tela-doctor.sh
DF_TELA__EXECUTABLE=/srv/tela/.venv/bin/tela ./scripts/tela-doctor.sh --output ./tela-capabilities-linux.json
```

诊断读取版本和帮助，只有主帮助列出 `render` 或 `doctor` 时才查询各自帮助。另采集模型目录是否存在、NVML、驱动、GPU UUID、显存及可观察的旧服务进程。进程清单无法读取时标为未知。脱敏报告可保存为新文件供操作者核对。参数证据见 [CLI 能力表](tela-cli-capabilities.md)。

## 低显存预算与量化

NVML 报告 GPU UUID、CUDA compute capability、总/空闲显存和驱动；安装报告还包含系统总内存与可用内存。初始 VRAM budget 建议为 8 GB 卡 6 GiB、12 GB 卡 10 GiB、16 GB 卡 14 GiB、24 GB 卡 20 GiB。非标准容量根据空闲显存并预留空间建议。预算只是配置起点，GPU 租约在执行前使用新鲜 NVML 样本检查实际空闲显存；任务仍遵循独占租约和外部进程检测。

模型配置使用 Tela 参数 `vram_budget`、可选 `ram_budget` 和可选绝对路径 `spill_dir`。配置为 `auto` 时不传 RAM 或 spill 参数。帮助可能省略可用参数，服务依据绑定 CLI、权重和配置的实机验收记录允许运行。v0.5.24 的参数和 H3 INT4 类型见 [官方 v0.5.24 CLI 文档](https://github.com/sfumato-ai/tela/blob/v0.5.24/docs/cli.md)。支持配置 `dit: int8`/`dit: w4a8` 与 `text: int8`/`text: int4`；weight filename 必须和选择的权重布局一致。服务不下载 INT4 文件，不转换 INT8 权重。

验收时必须设置固定数值 `vram_budget`。验收记录同时绑定 GPU UUID、CLI 版本和 SHA256、权重指纹、量化配置、预算、profile 指纹及实测参数；不同 GPU 或预算不复用原记录。执行元数据记录实测 CLI 时长、采样显存峰值及 GPU 利用率。可在 `gpu.rental_hourly_rate`/`gpu.rental_currency` 设置运营者掌握的单价，费用估算为该单价乘以任务实测 CLI 时长。用 `scripts/compare-gpu-performance.sh` 对比 RTX 3080 Ti 与 RTX 4090 的成功真实验收记录。

## 安全执行与租约

- 映射由服务端代码持有，校验结构化参数、模型 ID、checkpoint 与 attempt 树。子进程接收独立 argv，保留引号、换行及 Unicode 字符。H3 Image 把原文写入 attempt 独占的私有文件，并向 CLI 传递由服务生成的 `@file` 引用。输入使用 attempt 副本，输出只从 `output/` 中选取普通文件并由 AssetService 验证媒体及登记。
- 进程启动前核验当前 claim、独占 GPU 租约和新鲜 NVML 状态。用租约 UUID 设置 CUDA 环境变量 `CUDA_VISIBLE_DEVICES`，只传必要的运行时环境。Tela 离线和模型根设置见 [v0.5.24 模型目录和离线说明](https://github.com/sfumato-ai/tela/blob/v0.5.24/docs/cli.md#model-directory--weights)。路径校验约束服务生成的路径。配置的可信 CLI 仍以服务用户权限运行。
- 服务以独立 session 启动进程组内的监督进程，由监督进程启动 Tela。取消、超时和服务控制管道关闭走同一流程。监督进程只向自身所在组发 TERM，并在宽限期结束后必要时对同组发 KILL。服务读取实际 CLI PID、PGID、退出码及回收状态。历史 PID 只用于诊断。
- 确认进程组停止后，再用新的 NVML 样本核对所租 GPU 的计算进程。进程停止无法确认、设备状态未知或还有计算进程时，任务转为 `interrupted` 并保留阻塞租约。进程组无法证明主动脱离 session 的工作结束，目标 CLI 的进程树行为仍需实机验证。

## 日志与结果

实时读取 stdout 和 stderr，将有界日志写入 `logs/tela.log`。`log_buffer_bytes` 限制写盘量和内存缓存。进程摘要保存在 `logs/tela-execution.json`，SQLite 中的 job、attempt 和 lease 记录可追溯所有权。claim token 保留在 SQLite。阶段通过既有任务日志 API 返回，Tela 任务还提供最近五次 attempt 的受限日志。未知终止状态会保留现场，确认安全时清理提示词文件、参考图和输出副本，已发布资产继续由资产模块管理。

目标版本尚无验证过的百分比格式，`progress` 保持 `null`。退出码为 0 且文件存在也需要进一步校验媒体内容。每个 attempt 启动新的 Tela 进程，可能重复加载模型并增加延迟。批量与跨进程模型复用须在目标版本和实际负载下核对。

Phase 2.2 的图片任务只接收一张能实际解码的静态 PNG。尺寸必须等于任务快照中的宽高。后处理通过现有资产事务保存 PNG、SHA256 和媒体元数据，并同时登记任务输出关联。

Phase 2.3 在同一个执行器中映射 FL2VA / Ref2VA，视频使用独立执行超时和 MP4 结果校验。按模式和音频组合开放模型的步骤见 [H3 Video](h3-video.md)。
