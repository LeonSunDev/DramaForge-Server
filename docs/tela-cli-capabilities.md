# Tela CLI 能力证据

Phase 2.2 与 Phase 2.3 的映射依据是 [Tela v0.5.24 官方 CLI 参考](https://github.com/sfumato-ai/tela/blob/v0.5.24/docs/cli.md)。本地 macOS 未安装 Tela，也未取得目标 Linux 二进制的帮助输出。测试中的帮助、GPU 和渲染产物来自独立模拟进程与模拟设备。

| 能力 | v0.5.24 文档及服务端处理 |
| --- | --- |
| H3 Image 静态输出 | `render`、`--frames 1`、`--size`、`-o`。服务要求真实可解码的一帧 PNG，宽高与请求一致。 |
| 图片参考 | 以重复 `--ref` 传入有序图片副本。实机分别确认单参考和多参考。 |
| 提示词、CFG 与 Seed | `--prompt @file`、`--prompt-neg`、`--cfg`、`--seed`。负向提示词要求 CFG 大于 1，随机 Seed 由服务生成并固化。 |
| 采样、权重和内存 | 配置使用 `--steps`、`--sampler euler`、`--checkpoint`、`--text-encoder`、INT8 量化、`--lora none`、`--vram-budget`。 |
| 图片 VAE 与离线 | `--image-vae auto` 使用隔离模型根中的 VAE。服务校验预期 VAE 文件及指纹，传递 `--models`、`--offline`、`--preview off` 和 `--metadata none`。 |
| 日志与进度 | CLI 日志可查询。尚无经过验证的推理百分比协议，`progress` 为 `null`。 |
| H3 视频 | FL2VA 的首尾帧与 Ref2VA 的重复 `--ref` 使用独立参数。固定 24 fps 和 `17k + 5` 帧规则来自版本文档及源码。音频和参考组合单独验收。详见 [H3 Video](h3-video.md)。 |
| Canvas、Mask、FaceFix、SeedVR2 | 保留 Phase 2.1 诊断基础，暂无可调度映射。 |
| 批量、跨进程模型复用 | 未在目标版本和负载上验证。每个 attempt 启动独立 CLI。 |

`tela-doctor.sh` 导出目标版本、帮助结果和帮助中出现的参数名。部分可用参数不会出现在帮助中。模型卡片的 `cli_help_confirmed` 仅表示所需参数是否全部出现在帮助中。可运行性依据绑定当前二进制、权重、任务和 GPU 的实机验收记录。能力接口只执行帮助探测和安装检查。真实推理步骤见 [Linux 验收](h3-image.md#linux-实机验收)。
