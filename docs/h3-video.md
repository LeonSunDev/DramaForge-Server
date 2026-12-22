# H3 Video 视频任务

Phase 2.3 在现有 Tela CLI 执行器上接入 FL2VA 和 Ref2VA。默认示例提供基础 FL2VA、LightX2V 8 步、基础 Ref2VA 和 Pika 6 步，四个模型均为禁用。配置、CLI 版本与帮助探测、本地模拟测试、Linux 实机记录分别提供独立证据。[v0.5.24 CLI 参考](https://github.com/sfumato-ai/tela/blob/v0.5.24/docs/cli.md) · [v0.5.24 H3 时间轴源码](https://github.com/sfumato-ai/tela/blob/v0.5.24/native/src/models/h3/geometry.cpp)

## 配置和 CLI 映射

复制 [模型配置示例](../configs/models.example.yaml)，通过 `tela.models_file` 或 `DF_TELA__MODELS_FILE` 指向该文件。配置读取后重启生效。DiT、文本编码器和 LoRA 使用受控本地路径。此版本以 `--video-vae` 指定 INT8 Video VAE，Video VAE 解码与 BigVGAN FP32 Audio VAE 使用严格模型根中示例所列文件。验证源必须是实际安装文件和加载日志。保留模型目录只读，部署从模型来源和加载记录核对量化布局。文件名和 SHA256 只定位、比对文件。

| 模式 | 模型家族 | 输入 |
| --- | --- | --- |
| `text_to_video` | FL2VA | 无参考输入 |
| `image_to_video` | FL2VA | `first_frame_asset_id` → `--first-frame` |
| `last_frame_to_video` | FL2VA | `last_frame_asset_id` → `--last-frame` |
| `first_last_frame` | FL2VA | 同时传入两个参数，可复用同一图片资产 |
| `reference_to_video` | Ref2VA | `reference_asset_ids` 和可选 `reference_video_asset_ids` → 重复 `--ref`，同类保持提交顺序，先图后视频 |

服务器复制经验证的图像和媒体文件原始字节。Tela 会按画布宽高比裁剪关键帧，也可能缩放参考图以适配内部限制。预设由服务端绑定。基础版用 Euler、无 LoRA、`--shift 6/3` 和 `--steps`。LightX2V 使用 Euler、8 步、CFG 1、`--shift 6/3` 和固定 Knots。Pika 使用 LCM、6 步、CFG 1、`--shift 12/3` 和对应 Knots。蒸馏配置只传 `--knots`，客户端可提交与预设一致的步数和采样器。负向提示词只开放给已单独验收的基础配置，且 CFG 大于 1。

CLI 使用独立 argv，由子进程读取 attempt 内的提示词文件。输出路径固定为 attempt 的 `output/result.mp4`，设置 `--offline`、`--preview off`、`--metadata none`。`tela.video_execution_timeout_seconds` 和 `DF_TELA__VIDEO_EXECUTION_TIMEOUT_SECONDS` 独立控制视频 CLI 超时，默认 3600 秒。租约释放需要进程组终止及新鲜 NVML 确认。状态不明时保留工作目录及阻塞租约。

## API 与时间轴

`POST /v1/videos/generations` 使用 Bearer API Key，返回 HTTP 202、`job_id` 和状态。各输入必须使用 `POST /v1/assets` 返回的 ID。`reference_video_asset_ids` 的数量受配置和逐组合实机记录限制。`audio_mode` 支持 `generate` 或 `none`。选择 `forced` 时需启用该组合，并提交一份单音轨、时长匹配的独立音频资产。CLI 使用 `--audio <staged-file>`。此模式与参考视频互斥。原生音频结果包含一条音轨；无声模式要求零音轨。

H3 固定 24 fps，无可配置的 `--fps`。宽高必须为 32 的倍数且符合配置限额。显式帧数须满足 `17k + 5`。只提供时长时，按每秒 24 帧向上取到可执行帧数，例如 5 秒对应 124 帧。两者同时传入时需要一致。任务参数同时返回原始时长、显式帧数（若提供）、执行帧数和计划时长。Seed 省略、null 或 -1 时由服务固定，幂等重放和重试使用首次入队的值。

```bash
base=http://127.0.0.1:8766
curl -fsS "$base/v1/videos/generations" \
  -H "Authorization: Bearer $DF_API_KEY" -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: fl2va-smoke-01' \
  -d '{"model_id":"h3-fl2va-int8","mode":"text_to_video","prompt":"湖面泛起微波","width":768,"height":512,"frames":73,"seed":42,"audio_mode":"none"}'
```

查询 `GET /v1/jobs/{id}`、`/attempts`、`/logs`，下载 `/content`，取消和重试用 `POST /cancel` 或 `POST /retry` 的任务子路径。目录与能力接口分开列出已配置模式及 `available_cases`。已验证的组合按模式、参考图数、参考视频数、音频模式及是否使用负向提示词区分。

结果登记前运行结构检查，要求 H.264 MP4 包含一个普通视频流，校验宽高、24 fps、精确帧数和视频流时长。缺少容器帧数时通过有超时限制的 ffprobe 计数。时长允许一帧加 1 ms 容差。音轨存在时记录编码、采样率、声道、音视频起点和终点差（流时间戳可用时）。这些数据描述容器时间轴；画质、人物一致性和口型同步由实机人工验收。

## RTX 4090 实机验收

1. 选用空闲设备，设置可信的 `TELA_BIN` 和 `MODEL_ROOT`，保存目标 CLI 版本与帮助。使用专用验收窗口，既有 GPU 作业按现场运维流程处理。

   ```bash
   export TELA_BIN=/srv/tela/bin/tela MODEL_ROOT=/model
   DF_TELA__EXECUTABLE="$TELA_BIN" DF_TELA__MODEL_ROOT="$MODEL_ROOT" \
     ./scripts/tela-doctor.sh --output ./tela-capabilities-linux.json
   "$TELA_BIN" --version
   "$TELA_BIN" render --help
   nvidia-smi -L
   nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
   ```

2. 按所选配置填写 `CHECKPOINT`、`ENCODER`、`VIDEO_VAE`、`AUDIO_VAE` 和（如需）`LORA` 变量。核对真实权重来源和 INT8 ConvRot 兼容性。使用 `sha256sum "$TELA_BIN" "$CHECKPOINT" "$ENCODER" "$VIDEO_VAE" "$AUDIO_VAE"`，使用 LoRA 时另算 LoRA 的 SHA256。设定空闲卡的 `GPU_UUID`。首次验证使用离线 CLI 记录实际加载及输出。下列 Bash 数组用于基础 FL2VA 的 73 帧验证。

   ```bash
   run=$(mktemp -d)
   printf '%s\n' '湖面泛起微波' > "$run/prompt.txt"
   common=(render --models "$MODEL_ROOT" --checkpoint "$CHECKPOINT" --text-encoder "$ENCODER"
     --video-vae "$VIDEO_VAE" --quant dit=int8 --quant text=int8
     --quant vae-video-enc=int8 --quant vae-video-dec=int8
     --size 768x512 --frames 73 --seed 42 --vram-budget 20gb
     --crf 16 --video-codec libx264 --preview off --offline --metadata none
     --prompt "@$run/prompt.txt")
   base_schedule=(--lora none --sampler euler --cfg 1 --shift 6/3 --steps 25)
   CUDA_VISIBLE_DEVICES="$GPU_UUID" COMFYUI_MODELS=off TELA_OFFLINE=1 \
     /usr/bin/time -v "$TELA_BIN" "${common[@]}" "${base_schedule[@]}" --audio none -o "$run/fl-silent.mp4"
   ffprobe -v error -show_format -show_streams "$run/fl-silent.mp4"
   ```

3. 为不同组合使用独立路径和日志。重复执行基础 FL2VA 原生音频；再执行首帧、尾帧、首尾帧和复用同一首尾帧。切换 LightX2V 检查点配置后使用对应 `--lora "$LORA:1.0:fold"`、Euler、CFG 1、shift 6/3 及 `--knots 1.0,0.976744,0.947368,0.909091,0.857143,0.782609,0.666667,0.461538,0.0`。Ref2VA 分别用单个及重复 `--ref` 验证图片次序和条件。Pika 用配置中的 LCM 和对应 6 步 schedule。参考视频、独立音频、负向提示词如需开放，分别验证相同组合和实际输入限制。用 `ffprobe` 和 `ffmpeg -v error -i "$run/fl-silent.mp4" -f null -` 核对产物。确认输出尺寸、实际帧率、帧数与音轨模式。

4. 只把实际通过的组合填入各自模型的 `verification`。示例字段如下。蒸馏模型同时填写 `lora_sha256`。缩小配置范围至现场验证的参数。启用 `tela.enabled` 及对应 profile 后重启，用上述 API 分别重复验证并实际下载。

   ```yaml
   verification:
     cli_version: "0.5.24"
     cli_sha256: "<binary SHA256>"
     checkpoint_sha256: "<DiT SHA256>"
     text_encoder_sha256: "<encoder SHA256>"
     video_vae_sha256: "<video VAE SHA256>"
     audio_vae_sha256: "<audio VAE SHA256>"
     weight_layout: int8-convrot
     gpu_uuid: "<GPU UUID>"
     cases:
       - {mode: text_to_video, audio_mode: none}
       - {mode: first_last_frame, audio_mode: generate}
   ```

5. 按模型和组合记录 CLI 版本、GPU UUID、权重指纹、量化与实际参数、分辨率、帧数、音视频时长、加载耗时、推理耗时及总耗时。使用 `nvidia-smi --id="$GPU_UUID" --query-gpu=timestamp,memory.used --format=csv -lms 200` 记录显存采样峰值。提交足够长的 API 任务，确认 CLI 已进入执行后调用取消。使用 `nvidia-smi` 和 `GET /v1/gpu/leases` 确认无残留计算进程且租约释放；保存 attempt 日志和终态。无法确认结束时保持阻塞并核对进程树。
