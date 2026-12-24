# 视频人脸跟踪与时序遮罩

`POST /v1/videos/face-masks` 从已上传的 MP4 生成无声 H.264 遮罩视频。服务逐帧或按间隔检测人脸，通过位置匹配、运动预测、平滑和短时插值维持轨迹；镜头切换时重置活动轨迹。遮罩为羽化椭圆，白色区域供 FaceFix 重绘，黑色区域保留。

## 安装与配置

```bash
bash scripts/install.sh --face
# 已有虚拟环境也可直接安装可选依赖
.venv/bin/python -m pip install -e '.[face]'
```

需要 FFmpeg 的 `libx264` 编码器。默认使用 OpenCV 随包提供的 Haar 正脸检测器。可在 `config.yaml` 中指定本地 [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) ONNX 权重以使用 DNN 检测：

```yaml
face_masks:
  yunet_model: /mnt/models/face_detection_yunet_2023mar.onnx
  score_threshold: 0.85
```

`yunet_model: null` 使用 Haar。配置 YuNet 后，权重缺失或无法加载时会报告不可用；服务不会自动下载权重。重启服务后通过 `GET /v1/capabilities` 查看 `video_postprocessing.face_masks`。

## 提交任务

```json
{
  "video_asset_id": "source-video-asset-id",
  "min_face_size": 32,
  "detection_interval": 1,
  "max_gap_frames": 8,
  "padding": 1.5,
  "feather_px": 12,
  "max_faces": 16
}
```

接口使用 Bearer 认证，支持 `Idempotency-Key`，返回 `job_id`。通过 `GET /v1/jobs/{job_id}` 获取 `output_asset_id`；`GET /v1/jobs/{job_id}/attempts` 的 `result_metadata` 包含轨迹数、检测覆盖帧数和镜头切换数。遮罩作为源视频的衍生资产保存。未检测到人脸时任务返回 `NO_FACES_DETECTED`。

`detection_interval` 控制检测间隔，`max_gap_frames` 至少为间隔减一；短时漏检会预测位置，重新检测后插值。`padding` 扩大脸框，`feather_px` 控制边缘模糊。默认处理所有检测到的人脸，最多保留每次检测中面积最大的 `max_faces` 张脸。轨迹按位置关联，不进行身份识别；遮挡、交叉、侧脸和风格化画面可能需要人工检查遮罩。

输入须为未旋转、偶数尺寸、恒定帧率的 MP4，最多一条音轨，1–60 fps、最长 120 秒、最大 3840 边长和 8.3 百万像素。服务拒绝帧率元数据不一致的素材。任务在 CPU 上执行，使用现有队列和取消机制。

## 接入 FaceFix

将遮罩任务的 `output_asset_id` 作为 `POST /v1/videos/face-fix` 的 `mask_asset_id`，同时传入原视频的 `video_asset_id`。生成的遮罩已羽化，可在 FaceFix 请求中设置 `mask_feather_px: 0`，避免再次模糊。FaceFix 仍要求源视频符合所选 H3 配置的 24 fps、`17k + 5` 帧和尺寸限制。可先下载遮罩检查覆盖范围，再提交修复。
