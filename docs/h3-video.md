# H3 Video 视频任务

Phase 2.3 在现有 Tela CLI 执行器上接入 FL2VA 和 Ref2VA。默认示例提供基础 FL2VA、两种 LightX2V 8 步权重、基础 Ref2VA 和 Pika 6 步。配置、CLI 版本与帮助探测、本地模拟测试、Linux 实机记录分别提供独立证据。[v0.5.24 CLI 参考](https://github.com/sfumato-ai/tela/blob/v0.5.24/docs/cli.md) · [v0.5.24 H3 时间轴源码](https://github.com/sfumato-ai/tela/blob/v0.5.24/native/src/models/h3/geometry.cpp)

## 配置和 CLI 映射

复制 [模型配置示例](../configs/models.example.yaml)，通过 `tela.models_file` 或 `DF_TELA__MODELS_FILE` 指向该文件。配置读取后重启生效。DiT、文本编码器和 LoRA 使用受控本地路径。此版本以 `--video-vae` 指定 INT8 Video VAE，Video VAE 解码与 BigVGAN FP32 Audio VAE 使用严格模型根中示例所列文件。验证源必须是实际安装文件和加载日志。保留模型目录只读，部署从模型来源和加载记录核对量化布局。文件名和 SHA256 只定位、比对文件。

| 模式 | 模型家族 | 输入 |
| --- | --- | --- |
| `text_to_video` | FL2VA | 无参考输入 |
| `image_to_video` | FL2VA | `first_frame_asset_id` → `--first-frame` |
| `last_frame_to_video` | FL2VA | `last_frame_asset_id` → `--last-frame` |
| `first_last_frame` | FL2VA | 同时传入两个参数，可复用同一图片资产 |
| `reference_to_video` | Ref2VA | `reference_asset_ids` 和可选 `reference_video_asset_ids` → 重复 `--ref`，同类保持提交顺序，先图后视频 |

FL2VA 的三个帧条件模式也可以带普通参考输入：在同一个请求中保留对应 `mode` 和首/尾帧 asset ID，再加入 `reference_asset_ids`。服务会把帧条件映射到 `--first-frame` / `--last-frame`，把普通参考按顺序重复映射到 `--ref`。此组合由 Tela v0.5.24 CLI 支持。参考数量由模型配置的限额控制。首帧/尾帧图片不能重复作为普通图片参考。默认 FL2VA 示例最多接受 9 张普通图片参考。

服务器复制经验证的图像和媒体文件原始字节。Tela 会按画布宽高比裁剪关键帧，也可能缩放参考图以适配内部限制。预设由服务端绑定。基础版用 Euler、无 LoRA、`--shift 6/3` 和 `--steps`。LightX2V 使用 Euler、8 步、CFG 1、`--shift 6/3` 和固定 Knots。Pika 使用 LCM、6 步、CFG 1、`--shift 12/3` 和对应 Knots。蒸馏配置只传 `--knots`，客户端可提交与预设一致的步数和采样器。负向提示词只开放给已单独验收的基础配置，且 CFG 大于 1。

示例为 768p Turbo 和 ComfyUI 版 Turbo 分别提供模型入口，各自绑定一个 LoRA；Pika Flex 使用 Ref2VA 的 Pika 入口。请将对应权重放在 `model/loras/`，或配置受控本地路径。两个 Turbo 入口使用相同采样预设；非 ComfyUI 权重需确认 Tela 能加载其格式并在目标 GPU 上验收。已有 `models.yaml` 不会随示例自动更新，可从示例复制所需入口。

CLI 使用独立 argv，由子进程读取 attempt 内的提示词文件。输出路径固定为 attempt 的 `output/result.mp4`，设置 `--offline`、`--preview off`、`--metadata none`。`tela.video_execution_timeout_seconds` 和 `DF_TELA__VIDEO_EXECUTION_TIMEOUT_SECONDS` 独立控制视频 CLI 超时，默认 3600 秒。租约释放需要进程组终止及新鲜 NVML 确认。状态不明时保留工作目录及阻塞租约。

## API 与时间轴

`POST /v1/videos/generations` 使用 Bearer API Key，返回 HTTP 202、`job_id` 和状态。各输入必须使用 `POST /v1/assets` 返回的 ID。`reference_video_asset_ids` 的数量受配置和逐组合实机记录限制。`audio_mode` 支持 `generate` 或 `none`。选择 `forced` 时需启用该组合，并提交一份单音轨、时长匹配的独立音频资产。CLI 使用 `--audio <staged-file>`。此模式与参考视频互斥。原生音频结果包含一条音轨；无声模式要求零音轨。

首尾帧与多图参考请求示例：

```json
{
  "model_id": "h3-fl2va-int8",
  "mode": "first_last_frame",
  "first_frame_asset_id": "opening-asset-id",
  "last_frame_asset_id": "ending-asset-id",
  "reference_asset_ids": ["character-asset-id", "scene-asset-id"],
  "lora_ids": ["cinematic", "soft-light"]
}
```

视频 LoRA 通过模型配置中的 `additional_loras` allowlist 管理，不接受请求直接传路径。每项配置 `id`、`name`、受控目录中的 `path` 和 `strength`（大于 0、最多 4）；请求中的 `lora_ids` 按数组顺序附加多个 `--lora <path>:<strength>:fold`。原有预设 LoRA 保持固定并先加载。`GET /v1/models/{id}` 返回配置的 `available_loras`。请求可按顺序选择配置中的 LoRA，组合由模型参数校验。

LoRA 路径也可相对于 `model/`。可选 LoRA 文件缺失时，基础模型仍可使用；选择缺失的 LoRA 会返回 `TELA_WEIGHTS_UNAVAILABLE`。示例中的 `realism-slider` 需要本地存在对应权重。

模型配置示例：

```yaml
additional_loras:
  - id: cinematic
    name: Cinematic
    path: loras/cinematic.safetensors
    strength: 0.8
  - id: soft-light
    name: Soft Light
    path: loras/soft_light.safetensors
    strength: 1.0
```

H3 固定 24 fps，无可配置的 `--fps`。宽高必须为 32 的倍数且符合配置限额。Tela 的 H3 视频画布上限为 768 × 1344，模型配置保留这一上限。服务端启用 Spark 并将单次生成上限设为 651 帧，约 27.1 秒。Ref2VA 最多接收 9 张图片、3 段参考视频，参考视频合计不超过 15 秒。只提供时长时，按每秒 24 帧向上取到可执行帧数，例如 5 秒对应 124 帧。两者同时传入时需要一致。任务参数同时返回原始时长、显式帧数（若提供）、执行帧数和计划时长。Seed 省略、null 或 -1 时由服务固定，幂等重放和重试使用首次入队的值。

```bash
base=http://127.0.0.1:8766
curl -fsS "$base/v1/videos/generations" \
  -H "Authorization: Bearer $DF_API_KEY" -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: fl2va-smoke-01' \
  -d '{"model_id":"h3-fl2va-int8","mode":"text_to_video","prompt":"湖面泛起微波","width":768,"height":512,"frames":73,"seed":42,"audio_mode":"none"}'
```

查询 `GET /v1/jobs/{id}`、`/attempts`、`/logs`，下载 `/content`，取消和重试用 `POST /cancel` 或 `POST /retry` 的任务子路径。目录与能力接口分开列出已配置模式及 `available_cases`。`available_cases` 展示各模式的基础组合，实际请求按配置限额校验。

结果登记前运行结构检查，要求 H.264 MP4 包含一个普通视频流，校验宽高、24 fps、精确帧数和视频流时长。缺少容器帧数时通过有超时限制的 ffprobe 计数。时长允许一帧加 1 ms 容差。音轨存在时记录编码、采样率、声道、音视频起点和终点差（流时间戳可用时）。这些数据描述容器时间轴；画质、人物一致性和口型同步由实机人工验收。

## RTX 4090 实机验收

在独占租约下验证 FL2VA、LightX2V、首尾帧、Ref2VA 与各音频组合。使用本机 `scripts/tela-accept.sh` 验证真实 MP4、进程回收和显存采样。 完整命令、计划、报告和模型启用流程见 [Phase 2.4 Linux 实机验收](phase2-acceptance.md)。
