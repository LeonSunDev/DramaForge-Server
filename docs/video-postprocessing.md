# Video post-processing

The server exposes two post-processing jobs through the same authenticated, persistent queue, GPU lease, cancellation, retry and output asset flow used by H3 generation.

## H3 FaceFix

`POST /v1/videos/face-fix` applies Tela's H3 canvas/mask FaceFix operation to an existing video. The caller uploads the source video, a synchronized grayscale or black/white mask video, and optionally one or more static identity reference images to `/v1/assets` first.

```json
{
  "model_id": "h3-ref2va-pika-int8",
  "video_asset_id": "source-video-asset-id",
  "mask_asset_id": "mask-video-asset-id",
  "reference_asset_ids": ["character-reference-asset-id"],
  "prompt": "Refine the face with natural eyes and skin detail matching the reference.",
  "seed": 42,
  "denoise": 0.65,
  "crop_size": "auto",
  "lora_id": null,
  "mask_invert": false,
  "mask_grow_px": 0,
  "mask_feather_px": 12
}
```

The source must be an MP4 with one video stream, at most one audio stream, a known 24 fps timeline, and `17k + 5` frames within the configured H3 profile limit. The mask must be a silent MP4 with the same dimensions, frame rate, frame count and approximately the same duration. White mask pixels are regenerated; black pixels are preserved; grayscale edges blend. Existing source audio is preserved. The output is validated as an H.264 MP4 at the source geometry and timeline, then registered as a derivation of the source asset.

`crop_size` accepts `auto`, `512x512`, `768x768` or `1024x1024`. It controls the FaceFix crop render size; the output retains the source dimensions. Larger crops can require more GPU memory. Try 512 first and compare results with 768 using the same seed.

`lora_id` is optional. To enable a FaceSwap LoRA, install compatible H3 Ref2VA weights under an allowed model root, add the file and strength to the profile's `additional_loras`, and test FaceFix with the actual Tela binary, checkpoint and GPU. The [FaceSwap H3 Ref2VA model card](https://huggingface.co/UntMods/FaceSwap_MiniMaxH3_REF2VA) describes the trigger and usage. Include the trigger in the prompt when required. After acceptance, add its ID to that profile's `face_fix_lora_ids` and restart the server. See the commented example in `configs/models.example.yaml`. The client only lists approved IDs with locally available weights. Approval is an operator signoff, not an automatic compatibility test. The server never downloads weights. Test distilled/Pika profiles separately before approving them.

This endpoint accepts an explicit mask. Generate one from the source with `POST /v1/videos/face-masks`, then pass its output asset ID as `mask_asset_id`. See [video face tracking and masks](face-masks.md) for installation, limits and tuning.

## Video face tracking and masks

`POST /v1/videos/face-masks` detects faces on CPU, associates boxes across frames and publishes a synchronized, silent MP4 mask. The default OpenCV Haar detector uses its bundled cascade; operators can configure a local YuNet ONNX model. Install the optional `face` extra and use the [face mask guide](face-masks.md) for parameters and constraints. Tracking uses geometry and does not identify people.

## SeedVR2 video upscaling

`POST /v1/videos/upscale` runs a configured SeedVR2 profile on one uploaded MP4. The first implementation supports 2x output and `lab`, `wavelet`, `adain` or disabled color correction.

```json
{
  "model_id": "seedvr2-3b-int8",
  "video_asset_id": "source-video-asset-id",
  "scale": 2,
  "color_fix": "lab"
}
```

Profiles live under the optional `upscalers` key in `models.yaml`; examples for SeedVR2 3B INT8 and 7B Sharp are in `configs/models.example.yaml`. The deployment operator installs and configures the checkpoint and SeedVR2 VAE under the managed model root. The server does not download model weights. A profile appears available only when Tela, both weights and an allowed GPU are present.

SeedVR2 output must be an H.264 MP4 at twice the source dimensions, with the source frame rate, frame count when reported, and audio-stream count preserved. Outputs are registered as source derivations. The service limits input duration and dimensions per profile.

## Verification boundary

The API and CLI mappings target the Tela v0.5.24 documented `--facefix` and `--upscaler seedvr2` interfaces. Local source integration does not attest that a particular Tela binary, checkpoint set or GPU has passed hardware acceptance. Check `GET /v1/models/{model_id}` and `GET /v1/capabilities` before submitting; run the Linux acceptance workflow against the deployment's actual CLI and weights before enabling a production profile.
