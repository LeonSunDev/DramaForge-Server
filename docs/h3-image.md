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

在独占租约下验证文生图、单参考和多参考，按每种实际尺寸、采样参数和参考图数量验收。使用本机 `scripts/tela-accept.sh` 生成产物、性能记录和待人工确认的启用候选。 完整命令、计划、报告和模型启用流程见 [Phase 2.4 Linux 实机验收](phase2-acceptance.md)。
