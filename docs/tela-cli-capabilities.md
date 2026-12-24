# Tela CLI 能力证据

Phase 2.2 与 Phase 2.3 的映射依据是 [Tela v0.5.24 官方 CLI 参考](https://github.com/sfumato-ai/tela/blob/v0.5.24/docs/cli.md)。本地 macOS 未安装 Tela，也未取得目标 Linux 二进制的帮助输出。测试中的帮助、GPU 和渲染产物来自独立模拟进程与模拟设备。

| 能力 | v0.5.24 文档及服务端处理 |
| --- | --- |
| H3 Image 静态输出 | `render`、`--frames 1`、`--size`、`-o`。服务要求真实可解码的一帧 PNG，宽高与请求一致。 |
| 图片参考 | 以重复 `--ref` 传入有序图片副本。实机分别确认单参考和多参考。 |
| 提示词、CFG 与 Seed | `--prompt @file`、`--prompt-neg`、`--cfg`、`--seed`。负向提示词要求 CFG 大于 1，随机 Seed 由服务生成并固化。 |
| 采样、权重和内存 | 配置使用 `--steps`、`--sampler euler`、`--checkpoint`、`--text-encoder`、INT8 量化、`--lora none`、`--vram-budget`。 |
| 图片 VAE 与离线 | `--image-vae auto` 使用隔离模型根中的 VAE。服务校验预期 VAE 文件及指纹，传递 `--models`、`--offline`、`--preview off` 和 `--metadata none`。 |
| 日志与进度 | 服务解析 CLI 输出中的采样步数或匹配请求步数的 tqdm 进度条。识别后通过任务接口返回 `progress`（0～1）和 `current_stage: tela_sampling`。无法识别时进度为 `null`。 |
| H3 视频 | FL2VA 的首尾帧与 Ref2VA 的重复 `--ref` 使用独立参数。固定 24 fps 和 `17k + 5` 帧规则来自版本文档及源码。音频和参考组合单独验收。详见 [H3 Video](h3-video.md)。 |
| H3 Canvas、Mask、FaceFix | `--canvas`、`--mask`、`--facefix` 已映射到 `POST /v1/videos/face-fix`。服务校验同步遮罩、24 fps 和 `17k + 5` 帧，并保留源音轨。可先用 `POST /v1/videos/face-masks` 检测、跟踪并生成遮罩。 |
| SeedVR2 视频超分 | `--upscaler <checkpoint>:x2:vae=...:quant=...:color-fix=...` 已映射到 `POST /v1/videos/upscale`。SeedVR2 checkpoint 与 VAE 由部署者本地安装并在模型配置中启用。 |
| 批量、跨进程模型复用 | 未在目标版本和负载上验证。每个 attempt 启动独立 CLI。 |

`tela-doctor.sh` 导出目标版本、帮助结果和帮助中出现的参数名。帮助可能省略可用参数，诊断不会据此阻止模型运行。模型运行要求启用引擎和模型、权重及 CLI 可访问、GPU 可用。可选的实机测试见 [Linux 验收](h3-image.md#linux-实机验收)。
