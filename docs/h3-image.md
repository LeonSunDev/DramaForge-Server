# H3 Image 图片任务

Phase 2.2 将三种图片任务接到现有的 SQLite 队列、独占 GPU 调度和资产库，使用 Tela v0.5.24 CLI。模型示例默认关闭，本地测试以独立模拟进程生成 PNG。Linux 上的实际推理、边界尺寸、耗时、峰值显存及取消后的 GPU 回收仍待验收。[Tela v0.5.24 官方 CLI 参考](https://github.com/sfumato-ai/tela/blob/v0.5.24/docs/cli.md)

## 模型配置

以 [模型配置示例](../configs/models.example.yaml) 为模板。用 `tela.models_file` 或 `DF_TELA__MODELS_FILE` 指向操作者管理的 YAML。每个配置使用唯一的模型 ID，可共用同一安装中的权重。服务启动时读取配置，编辑后需重启服务。权重使用 `tela.model_root` 下的普通本地文件。

当前配置支持 DiT 与文本编码器的 INT8 ConvRot。实际类型由操作者核对上游权重来源和目标 CLI 加载记录。文件名和指纹用于定位和比对安装。图片 VAE 使用 `--image-vae auto`。严格模型根中的 `vae/ostris_h3_image_vae_fp16.safetensors` 优先于 `vae/minimax_h3_image_vae_fp16.safetensors`。`settings.image_vae_path` 记录目标运行日志确认的实际选择。增加一个优先级更高的 VAE 后，旧记录会失效。

配置的宽高倍数、像素、步数、CFG 和参考图限制是部署限额。按实机验证过的输入范围调整 `defaults` 和 `limits`。参考图仅接受已验证的静态 JPEG、PNG 或 WebP，服务将原文件按顺序复制到每次执行的工作目录。

模型需要同时满足启用、全部权重可访问、目标二进制的版本及帮助兼容、文件 SHA256 与实机验收记录一致、目标 GPU 可被 NVML 识别且允许调度。空闲状态和实际显存余量由调度器在拿租约时复核。首次检查完整权重的指纹会有磁盘开销。进程内缓存使用文件身份、大小及时间戳判断何时重新计算。

## API

发送 `POST /v1/images/generations`，使用 Bearer 认证，返回 HTTP 202 和任务 ID。零张、一张、两张及以上参考图分别对应 `text_to_image`、`image_to_image`、`multi_reference_image`。通过 `POST /v1/assets` 取得参考图 ID 填入 `reference_asset_ids`。列表顺序与 Tela 的图片编号一致。

`prompt` 保留原文和换行。服务将原文放入私有的 attempt 文本文件，即使用户提示词从 `@` 开始也会作为内容传入。可选字段有 `negative_prompt`、`width`、`height`、`steps`、`seed`、`cfg`、`sampler`。使用负向提示词需要对应的实机验收记录和有效 CFG > 1。Seed 省略、为 `null` 或为 `-1` 时，服务生成 0 到 2147483647 的实际 Seed 并持久化。幂等重放和重试保留首次提交的 Seed。相同 `Idempotency-Key` 对应其他请求内容时返回 409。

```bash
base=http://127.0.0.1:8766
curl -fsS "$base/v1/images/generations" \
  -H "Authorization: Bearer $DF_API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: h3-smoke-01' \
  -d '{"model_id":"h3-image-int8","prompt":"一张摆着青瓷碗的木桌","width":1024,"height":1024,"steps":6,"seed":42,"cfg":1,"reference_asset_ids":[]}'
```

使用返回的 ID 查询 `GET /v1/jobs/{job_id}`、`/attempts`、`/logs`。完成后可从 `/content` 下载 PNG。取消和重试使用 `POST /v1/jobs/{job_id}/cancel` 和 `POST /v1/jobs/{job_id}/retry`。模型和输入资产找不到返回 404，请求参数或参考图不符合要求返回 422，模型关闭或缺少验收证据返回 409，找不到已验收的调度设备返回 503。

`GET /v1/models`、`GET /v1/models/{model_id}`、`GET /v1/capabilities` 和 `GET /v1/engines/tela/status` 提供可用任务类型及证据状态。模型卡的 `available_tasks` 只列出当前可提交的验收模式。权重、提示词文件和输出路径由服务器管理。只有实际退出成功且 PNG 解码、帧数、宽高符合要求时，才会发布资产和完成任务。

## Linux 实机验收

1. 设置 `TELA_BIN` 为目标 Tela 可执行文件的绝对路径。用服务账户执行诊断，保存目标帮助和 GPU UUID。检查 `nvidia-smi` 的计算进程，选择专用或已空闲设备。现场已有任务按原管理流程处理。诊断只观察旧服务进程。

   ```bash
   export TELA_BIN=/srv/tela/bin/tela
   DF_TELA__EXECUTABLE="$TELA_BIN" ./scripts/tela-doctor.sh --output ./tela-capabilities-linux.json
   "$TELA_BIN" --version
   "$TELA_BIN" render --help
   nvidia-smi -L
   nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
   ```

2. 根据权重来源和目标 CLI 日志核对 INT8 ConvRot DiT、INT8 ConvRot Qwen3-VL 文本编码器，以及列出的 2D 图片 VAE。下方变量均指向已安装的本地文件。记录这些文件与所用二进制的指纹。

   ```bash
   test -r "$CHECKPOINT" && test -r "$TEXT_ENCODER" && test -r "$IMAGE_VAE"
   sha256sum "$TELA_BIN" "$CHECKPOINT" "$TEXT_ENCODER" "$IMAGE_VAE"
   ```

3. 在具备专有 GPU 访问权的验收窗口执行首次离线 CLI 测试。先设定 `MODEL_ROOT`、`CHECKPOINT`、`TEXT_ENCODER`、`IMAGE_VAE` 和 `GPU_UUID`。下列数值是验收样例。按现场检查确认目标尺寸、步数及显存预算。服务的接入门槛依赖这一实机记录。

   ```bash
   smoke_dir=$(mktemp -d)
   printf '%s\n' '一张摆着青瓷碗的木桌' > "$smoke_dir/prompt.txt"
   CUDA_VISIBLE_DEVICES="$GPU_UUID" TELA_OFFLINE=1 COMFYUI_MODELS=off \
     /usr/bin/time -v "$TELA_BIN" render --models "$MODEL_ROOT" \
     --checkpoint "$CHECKPOINT" --text-encoder "$TEXT_ENCODER" \
     --quant dit=int8 --quant text=int8 --lora none --image-vae auto \
     --vram-budget 20gb --frames 1 --size 1024x1024 --steps 6 --seed 42 \
     --cfg 1 --sampler euler --preview off --offline --metadata none \
     --prompt "@$smoke_dir/prompt.txt" -o "$smoke_dir/result.png"
   ffprobe -v error -show_entries stream=codec_name,width,height "$smoke_dir/result.png"
   ```

   核对日志中的 VAE 路径和权重加载类型。需要开放参考图能力时，用真实临时参考图逐个测试 `--ref` 和重复 `--ref`，核对编号及次序。需要开放负向提示词时，单独实测 `--prompt-neg @file` 和 CFG > 1。

4. 只将通过的任务类型写入 `verification.tasks`。复制下方字段到模型配置并填入实际值，确认 `text_encoder` 和 `settings.image_vae_path`，随后启用模型与 `tela.enabled` 并重启。测试 GPU UUID、权重或 CLI 版本变动后重新验收。

   ```yaml
   verification:
     cli_version: "0.5.24"
     cli_sha256: "<tela binary sha256>"
     checkpoint_sha256: "<checkpoint sha256>"
     text_encoder_sha256: "<text encoder sha256>"
     image_vae_sha256: "<auto-selected VAE sha256>"
     weight_layout: int8-convrot
     gpu_uuid: "<GPU UUID from nvidia-smi>"
     tasks: [text_to_image]
     negative_prompt: false
   ```

5. 通过上面的 API 提交最小文生图任务，轮询直到完成并下载。使用 Pillow 或 FFmpeg 实际解码图片并检查尺寸。再上传单张和多张参考图，用相应资产 ID 重复测试。用不同幂等键提交不同输入。

   ```bash
   curl -fsS "$base/v1/models/h3-image-int8" -H "Authorization: Bearer $DF_API_KEY"
   curl -fsS "$base/v1/jobs/$job_id/attempts" -H "Authorization: Bearer $DF_API_KEY"
   curl -fsS "$base/v1/jobs/$job_id/content" -H "Authorization: Bearer $DF_API_KEY" -o "$smoke_dir/api-result.png"
   ffmpeg -v error -i "$smoke_dir/api-result.png" -f null -
   ```

6. 用 `nvidia-smi --id="$GPU_UUID" --query-gpu=timestamp,uuid,memory.used --format=csv -lms 200` 在负载期间记录显存采样峰值。记录 CLI 日志中可观察的加载和推理时间，以及 attempt 的实际总时长。目标日志缺少分项时间时标为未知。提交一个足够长的已验证任务，等待 CLI 启动后调用取消接口，同时检查 attempt、进程和 `GET /v1/gpu/leases`。确认进程退出且计算进程清空后，租约应释放。无法确认结束时已有调度机制会保留阻塞租约。
