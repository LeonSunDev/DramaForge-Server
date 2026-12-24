# Phase 3 status: video post-processing

## H3 FaceFix

- Added `POST /v1/videos/face-fix` on the existing persistent job queue and Tela engine.
- The request uses a configured H3 Ref2VA profile, source MP4, synchronized silent mask MP4, optional ordered static reference images, prompt, seed and mask modifiers.
- Submission validates source/mask dimensions, 24 fps, frame count, H3 `17k + 5` timeline, duration, managed storage and reference image profiles.
- The CLI mapping uses `--canvas`, `--mask`, `--facefix`, configured H3 weights/LoRA, and preserves source audio. A successful result is validated and registered as a derivation of the source video.
- `POST /v1/videos/face-masks` generates the mask from a source video through the same queue on CPU. OpenCV Haar or an operator-configured YuNet model detects faces; geometric tracking, smoothing, gap interpolation, cut resets and feathering produce a synchronized mask asset. Pass its output ID to FaceFix. See [the mask guide](docs/face-masks.md).
- Tracking does not identify people. Detection quality on occluded, profile or stylized faces requires review on representative footage.

## SeedVR2

- Added `POST /v1/videos/upscale` for configured SeedVR2 3B INT8 and 7B Sharp profiles.
- The initial request supports 2x output and `lab`, `wavelet`, `adain` or disabled color correction.
- Profiles are optional under `upscalers` in the model YAML. Weights remain operator-managed under the configured Tela model root. Profiles are disabled by default in the example configuration.
- Input videos are checked against the configured duration and side limits. The output is validated for dimensions, MP4/H.264, source timing and audio stream count, then linked to its source asset.

## Acceptance boundary

Both operations use the Tela v0.5.24 documented CLI interface and the existing job/GPU/asset lifecycle. The current workspace has not completed a real Linux Tela/GPU acceptance run for these operations. A configured model is listed as available only when the matching CLI, required weights and an allowed GPU are present. Operators must still check each target checkpoint and real output before enabling profiles for production.
