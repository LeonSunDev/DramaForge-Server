# DramaForge-Server

[English](README.md) | [简体中文](README.zh-CN.md)

A unified AI media generation server powered by Tela CLI, featuring image and video generation, persistent task scheduling, GPU resource management, and media asset management.

Self-hosted, local-first inference for DramaForge Desktop and any application that can call an HTTP API.

[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57)
![Tela CLI](https://img.shields.io/badge/Inference-Tela%20CLI-3949AB)
![NVIDIA CUDA](https://img.shields.io/badge/GPU-NVIDIA%20CUDA-76B900)
![Self-hosted](https://img.shields.io/badge/Deployment-Self--hosted-475569)
![Development status](https://img.shields.io/badge/Status-In%20development-EAB308)

[Quick Start](#quick-start) · [Features](#features) · [API Reference](#api-reference) · [Documentation](#documentation)

## Overview

DramaForge-Server exposes local image and video inference through an authenticated HTTP API. Clients can upload source media, submit long-running jobs, monitor progress, and download validated results. A persistent queue and exclusive GPU leases coordinate inference on a single server. The service provides infrastructure for animation, motion comics, short dramas, and other video production workflows.

DramaForge-Server launches Tela CLI subprocesses directly with locally installed weights. When no Tela CLI is found, the Linux GPU installer fetches Tela's v0.5.26 source ZIP from the maintainer's Alibaba OSS mirror and uses its `install.sh`; it then gets the selected cu128/cu134 CLI archive from the OSS mirror when available, falling back to GitHub Releases. The OSS mirror provides v0.5.26 Linux and Windows packages; this server installer uses the Linux archive. Installed CLI versions v0.5.24 and v0.5.26 pass the installer checks. Hardware acceptance is optional for inference. The installer saves the verified absolute executable path to `.env` as `DF_TELA__EXECUTABLE`. An existing incompatible CLI is left in place. The installer can optionally download model weights and never starts `tela serve`. The service has no dependency on a separate Tela Server. DramaForge Desktop integrates through the HTTP API, which other clients can also call directly.

## Why DramaForge-Server

- **One REST API for media and inference.** Upload an asset once, reference it by ID in multiple jobs, and retrieve results and metadata through the same service.
- **Durable execution.** SQLite persists jobs, events, and attempts. Idempotency keys, cancellation, explicit retries, and restart recovery help clients manage long-running requests.
- **Coordinated local inference.** Exclusive GPU leases, controlled subprocess execution, and offline model access give operators control of device use, file paths, and weights.
- **Reusable adapters.** The engine registry and execution interface let new adapters reuse scheduling, GPU allocation, and asset publication.

## Features

| Area | Implemented behavior |
| --- | --- |
| **Image generation** | Text-to-image and single- or multi-reference image generation with ordered references. Server-defined presets and limits, persisted seeds, and PNG decoding and dimension checks before publication. |
| **Video generation** | FL2VA handles text, first-frame, last-frame, and first-and-last-frame conditioning. Ref2VA handles ordered references. Both support native audio or silent output. An explicitly configured Ref2VA profile can use video references. A separate configuration can use a single external audio track without video references. |
| **Video post-processing** | H3 FaceFix accepts a source video and synchronized mask video, with optional identity references. CPU face tracking generates feathered masks. SeedVR2 upscales an uploaded video by 2x. Jobs reuse the persistent queue and asset derivations. |
| **Video timeline** | Fixed 24 fps and `17k + 5` frames. A duration request rounds up to a supported frame count. MP4 validation checks H.264, dimensions, frame rate, frame count, duration, and audio stream count. |
| **Job scheduling** | Persistent SQLite queue with priority ordering, atomic claims, attempt ownership and heartbeats, idempotent submission, cancellation, retry, and startup recovery. The runner captures bounded CLI logs during execution and exposes recent output and job events through polling. |
| **GPU management** | NVML monitoring of NVIDIA devices, UUIDs, free VRAM, and compute state. Exclusive leases and cross-process file locks coordinate device use. Jobs can wait for eligible VRAM. The scheduler can retain a blocking lease if process termination or GPU state is uncertain. |
| **Media assets** | Image, video, and audio uploads with metadata extraction, structural validation, and SHA256 content deduplication. Single-range downloads, deletion guards for protected and referenced assets, source and derivation records, capacity checks, and offline cleanup with a dry run. |
| **Operations** | Python virtual environment installer, foreground and background service controls, health and readiness checks, Alembic migrations, SQLite online backups, environment diagnostics, and Bearer API key authentication. |

## Architecture

```mermaid
flowchart TD
    client["Client applications"] --> api["FastAPI REST API"]
    api --> jobs["Job service"]
    api --> models["Model registry and H3 profiles"]
    api --> assets["Asset service"]
    api --> gpu["GPU resource manager"]
    jobs --> db[("SQLite")]
    db --- events["Job events and execution attempts"]
    db --> scheduler["Job scheduler"]
    scheduler --> gpu
    gpu --> locks["Exclusive leases and file locks"]
    locks --> db
    gpu --> nvml["NVML monitoring"]
    nvml --> device["NVIDIA GPU"]
    scheduler -->|After GPU allocation| engine["Inference engine adapter"]
    models --> engine
    engine --> cli["Tela CLI executor"]
    cli --> device
    scheduler -->|Validated output publication| assets
    assets --> db
    assets --> storage[("Local media storage")]
    assets --> validation["Pillow and ffprobe"]
    cli --> ffmpeg["FFmpeg encoding"]
```

## Supported Models

These profiles are supplied in [`configs/models.example.yaml`](configs/models.example.yaml) with `enabled: true`. Runtime does not require `verification`.

| Model and profile ID | Modality | Supported tasks | Adapter | Implementation status | Hardware verification |
| --- | --- | --- | --- | --- | --- |
| MiniMax H3 Image INT8 · `h3-image-int8` | Image | Text-to-image, single-reference, multi-reference | H3 Image / Tela CLI | Implemented · locally tested with simulated inference | Pending |
| MiniMax H3 FL2VA INT8 · `h3-fl2va-int8` | Video | Text, first frame, last frame, first and last frame | H3 FL2VA / Tela CLI | Implemented · locally tested with simulated inference | Pending |
| FL2VA LightX2V 8-step · `h3-fl2va-turbo-int8` | Video | Same FL2VA modes with the LightX2V LoRA preset | H3 FL2VA / Tela CLI | Implemented · locally tested with simulated inference | Pending |
| MiniMax H3 Ref2VA INT8 · `h3-ref2va-int8` | Video | Single or multiple ordered references | H3 Ref2VA / Tela CLI | Implemented · locally tested with simulated inference | Pending |
| Ref2VA Pika 6-step · `h3-ref2va-pika-int8` | Video | Same Ref2VA mode with the Pika LoRA preset | H3 Ref2VA / Tela CLI | Implemented · example profile validated locally | Pending |

**Implemented** refers to the server adapters and presets. **Locally tested** refers to configuration checks and simulated CLI/GPU execution that can produce fixture PNG and MP4 files. **Hardware verified** requires recorded real inference on the target Linux installation. Hardware acceptance reports record the tested GPU, CLI, weights, and settings for reference. RTX 3080 Ti 12 GB and RTX 4090 24 GB are both supported targets; neither is a project-wide requirement. **Planned** work is tracked in the [roadmap](#roadmap).

## Technology Stack

| Layer | Components |
| --- | --- |
| Runtime and HTTP | Python 3.11+, asyncio, FastAPI, Uvicorn, Pydantic, Pydantic Settings |
| Persistence | SQLAlchemy asyncio, aiosqlite, SQLite, Alembic |
| Media and inference | Pillow, FFmpeg, ffprobe, Tela CLI, NVIDIA CUDA and NVML |
| Development | pytest, pytest-asyncio, Ruff, mypy |

## System Requirements

| Environment | Requirements |
| --- | --- |
| **Local development** | macOS or Linux, Python 3.11+ with `venv` and `pip`, SQLite 3.35+ in Python, FFmpeg and ffprobe on PATH. The development Mock engine runs on CPU and requires neither Tela nor a GPU. |
| **GPU inference** | Linux, an NVIDIA GPU and driver supported by the chosen Tela build, NVML, Tela CLI (installer checks accept v0.5.24 and v0.5.26; `--tela-version VERSION` selects a release), and local model weights. Allow enough VRAM, system RAM, and disk for the selected model and workload. Current model mappings and acceptance records reference Tela **v0.5.24**; v0.5.26 needs fresh hardware acceptance. RTX 3080 Ti 12 GB and RTX 4090 24 GB are supported targets, subject to per-profile hardware acceptance. |

## Quick Start

### Install and start

```bash
git clone https://github.com/LeonSunDev/DramaForge-Server.git
cd DramaForge-Server
bash scripts/install.sh --gpu --start
```

The installer creates or reuses `.venv`, initializes missing configuration files and an API key, checks the NVIDIA driver and CUDA compatibility, installs Python dependencies, migrates SQLite, and saves a sanitized Tela diagnostic report under `runtime/diagnostics/`. On Linux x86_64 with a supported NVIDIA driver, `--gpu` reuses a CLI at v0.5.24 or v0.5.26 or installs one when Tela is not found. It fetches Tela's v0.5.26 source ZIP from Alibaba OSS, then uses the source installer to choose the cu128/cu134 CLI archive. OSS mirrors provide the v0.5.26 CLI packages for Linux and Windows; this server uses the Linux package. Download progress reports received bytes and percentage when the server provides a total size. The confirmed absolute executable path is saved in `.env` as `DF_TELA__EXECUTABLE`. Inference requires enabled profiles and accessible matching weights. On macOS the GPU Tela download is skipped so CPU Mock development remains available. The installer does not install a driver or CUDA Toolkit, enable the Tela engine, or start `tela serve`. Model downloads are optional. The default listener is `127.0.0.1:8766`.

During installation, FFmpeg and ffprobe are checked with their version commands. If the default tools are unavailable, the installer uses the host package manager (apt-get on Ubuntu/Debian, dnf or yum on Fedora/RHEL, pacman on Arch, or Homebrew on macOS). Linux package installation runs directly as root or through sudo for other users. Custom `DF_FFMPEG_BINARY` and `DF_FFPROBE_BINARY` paths are preserved and must pass verification. `--check` and `scripts/doctor.sh` only validate these tools.

To download missing configured weights, select Hugging Face or ModelScope during interactive installation, or use

```bash
bash scripts/install.sh --model-mount /mnt/models --download-models required --model-source modelscope
bash scripts/install.sh --download-models all --model-source huggingface
```

`required` covers base H3 image and video profiles. `all` also attempts registered LoRA and SeedVR2 weights. Downloads default to Hugging Face and are stored under `model/.downloads/`. Existing files and mounted links are reused. Rerun after interruption to resume through the hub SDK. Some optional weights have no registered source or may be unavailable on the selected hub. Check disk space and upstream licenses before downloading. See [deployment](docs/deployment-linux.md).

New model profiles start enabled. Enable the Tela engine in the service configuration. The installer optionally links configured weights from a mounted directory; press Enter at the prompt to skip all model linking. It leaves the source weights in place. Use `--skip-tela` to install only the base service. `--check` probes the current environment without installing or changing configuration. `--install-tela` permits a separate CLI install when the detected CLI is incompatible. Use `--tela-version 0.5.24` or `--tela-version 0.5.26` to request either supported installer version, and `--tela-install-dir PATH` to set an isolated prefix.

The installer reports GPU UUID, architecture, total and free VRAM, driver, host RAM, and an initial budget suggestion. Starting suggestions are 6 GiB for an 8 GiB card, 10 GiB for 12 GiB, 14 GiB for 16 GiB, and 20 GiB for 24 GiB. Other capacities use reported free VRAM with a reserve. These values are not inference validation. Set each model profile's `vram_budget` before hardware acceptance; exclusive GPU leases recheck live free memory before launch. Profiles can configure Tela's `ram_budget` and `spill_dir`. INT8 and INT4 presets require matching local weights; the server neither downloads INT4 weights nor converts INT8 weights. Tela v0.5.24 documents `--vram-budget`, `--ram-budget`, `--spill-dir`, and H3 INT4 quantization in its [tagged CLI reference](https://github.com/sfumato-ai/tela/blob/v0.5.24/docs/cli.md).

For a fresh installation on a data volume that you already mounted and made writable, specify the storage root and optionally the source directory containing existing model weights. `--start` verifies that the managed service responds to both `/health` and `/ready`.

```bash
bash scripts/install.sh --gpu \
  --storage-root /data/dramaforge \
  --model-mount /mnt/models \
  --port 8766 \
  --start
```

Existing configuration values and model files are preserved. Installation flags that conflict with an existing setting fail with an explanation. Exported settings retain precedence over `.env` and YAML. Use `--non-interactive` for unattended installs, `--show-key` to explicitly display the effective key in a trusted terminal, and `--check` for read-only diagnostics. [Installer and deployment details](docs/deployment-linux.md)

### Run locally with the CPU Mock engine

For a fresh CPU-only development install, use the same checkout and run:

```bash
bash scripts/install.sh --environment development
bash scripts/start.sh --foreground
```

In a second terminal, check readiness and submit a Mock job. Set `DF_API_KEY` in the client shell to the value configured for the service.

```bash
base=http://127.0.0.1:8766
curl -fsS "$base/health"
curl -fsS "$base/ready"

curl -fsS "$base/v1/dev/mock-jobs" \
  -H "Authorization: Bearer $DF_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"parameters":{"example":true}}'
```

Use the returned `job_id` with the [status and download commands](#check-cancel-or-download-a-job). A completed Mock job produces a PNG fixture.

### Configure Linux GPU inference

A successful installation confirms the base service and diagnostics. New model profiles start enabled. Enable the Tela engine in the service configuration.

The model root is `model/` in the project directory. When a mount is supplied, the installer searches it for the filenames in the configured profiles and links them into `model/diffusion_models/`, `model/text_encoders/`, `model/vae/`, `model/loras/`, and `model/upscale_models/`. The mount may have any directory structure. No weights are copied. Missing files and duplicate matches are reported; existing files and links are preserved. Without a mount input, model linking is skipped. When it first creates `models.yaml`, the installer sets an initial VRAM budget from the smallest visible NVIDIA GPU; it leaves budgets at `auto` if no GPU is detected. Git ignores model files.

1. Provision a supported NVIDIA driver. The installer checks Tela candidates in this order: `--tela-bin`, configured `DF_TELA__EXECUTABLE`, PATH, `$HOME/.local/bin/tela`, `/usr/local/bin/tela`, then managed tool directories. Every candidate must exist and pass version, top-level help, and `render --help` checks. Installer checks accept v0.5.24 and v0.5.26. After installation, the verified absolute path is saved to project `.env` as `DF_TELA__EXECUTABLE` for the service and later diagnostics. Model mappings target v0.5.24; check compatibility when using v0.5.26. Existing unsupported binaries are not replaced; use `--install-tela` to add an isolated installation or `--skip-tela` for base service setup.
2. Edit the generated `models.yaml` to match the installed weights. Follow the [Phase 2 Linux acceptance guide](docs/phase2-acceptance.md) for the exact target GPU, binary, weights, and request combinations.
3. Enable the desired profiles and the Tela engine. Restart the service and inspect the authenticated `/v1/capabilities` endpoint.

For an existing installation whose H3 Image weight paths are still empty, run `bash scripts/fix-h3-image-paths.sh` from the project directory. The script backs up `models.yaml`, updates only the H3 Image checkpoint, text encoder, and VAE paths, and preserves the profile's enabled state.

Use `bash scripts/status.sh`, `bash scripts/stop.sh`, and `bash scripts/restart.sh --background` for service control. If a schema upgrade is needed, pause the service and other database writers before reinstalling. The migration takes a verified SQLite backup before changing an existing database. [Linux deployment](docs/deployment-linux.md)

## Configuration

Process environment variables override `.env`, which overrides YAML. The service reads `config.yaml` in the server directory by default. Set `DF_CONFIG_FILE` in the process environment to select another YAML file. Restart the service after changing settings or model profiles.

| File | Purpose |
| --- | --- |
| [`.env.example`](.env.example) | Environment template, including the API key placeholder, bind address, database, storage, media tools, scheduler, and optional GPU and Tela overrides. |
| [`configs/config.example.yaml`](configs/config.example.yaml) | YAML template for the same service settings. Environment variables can override YAML sections. |
| [`configs/models.example.yaml`](configs/models.example.yaml) | Operator-managed model IDs, local weights, quantization, VRAM/RAM budgets, spill directories, presets, limits, and model limits. |
| [`configs/models.low-vram.example.yaml`](configs/models.low-vram.example.yaml) | Disabled INT4 image and video examples with matching local weight paths and a starting 10 GiB budget. |

| Area | Settings and defaults |
| --- | --- |
| Server and authentication | `DF_HOST=127.0.0.1`, `DF_PORT=8766`, `DF_ENVIRONMENT=development`, `DF_LOG_LEVEL`, and `DF_API_KEY`. The installer generates a key for a new local configuration unless a valid key is already configured. |
| Database and storage | `DF_DATABASE_URL` and `DF_STORAGE_ROOT`. A new install uses an absolute SQLite path under the selected storage root. Use writable paths and keep assets and temporary files on the same local filesystem. |
| Media | `DF_FFMPEG_BINARY`, `DF_FFPROBE_BINARY`, upload and media limits, and `DF_MIN_FREE_BYTES` for the upload capacity threshold. |
| Tela CLI and models | `DF_TELA__ENABLED`, `DF_TELA__EXECUTABLE`, `DF_TELA__MODEL_ROOT`, and `DF_TELA__MODELS_FILE`. Configure image and video execution timeouts separately with `DF_TELA__EXECUTION_TIMEOUT_SECONDS` and `DF_TELA__VIDEO_EXECUTION_TIMEOUT_SECONDS`. |
| GPU | `gpu.allowed_devices` (UUIDs or device indices), `gpu.min_free_vram_mb`, lease timing, and an optional lock directory. `gpu.rental_hourly_rate` and `gpu.rental_currency` are optional operator-provided values for measured task cost estimates. The scheduler uses one exclusive lease per GPU and rechecks free VRAM before launch. |
| Scheduler | `DF_JOB_MAX_ATTEMPTS`, `DF_JOB_EXECUTION_TIMEOUT_SECONDS`, `DF_SCHEDULER_POLL_INTERVAL_SECONDS`, and `DF_SCHEDULER_SHUTDOWN_TIMEOUT_SECONDS`. |

Example profiles start enabled. The Tela engine must be enabled in the service configuration. Optional acceptance reports record the GPU UUID, CLI version and digest, weight fingerprints, quantization, VRAM budget, profile, and tested parameters. Runtime does not require a verification record. The acceptance runner samples actual task time, GPU memory, and utilization; set a rental rate to estimate cost. Compare matching real RTX 3080 Ti and RTX 4090 acceptance reports with `bash scripts/compare-gpu-performance.sh 3080ti.json 4090.json`. The comparison prints only measurements present in successful reports. Check image `available_tasks` and video `available_cases` on the model cards, and submit requests within the configured parameter limits.

## API Reference

[Swagger UI](http://127.0.0.1:8766/docs) · [OpenAPI JSON](http://127.0.0.1:8766/openapi.json)

Every `/v1` route uses `Authorization: Bearer <DF_API_KEY>`. Health, readiness, and API documentation are public on the configured listener.

| Purpose | Method and path |
| --- | --- |
| Liveness and readiness | `GET /health`, `GET /ready` |
| Service and engine status | `GET /v1/system/info`, `GET /v1/capabilities`, `GET /v1/engines/tela/status` |
| Model list and capability card | `GET /v1/models`, `GET /v1/models/{model_id}` |
| Image and video generation | `POST /v1/images/generations`, `POST /v1/videos/generations` |
| Face masks, H3 FaceFix and SeedVR2 upscaling | `POST /v1/videos/face-masks`, `POST /v1/videos/face-fix`, `POST /v1/videos/upscale` |
| Job list and status | `GET /v1/jobs`, `GET /v1/jobs/{job_id}` |
| Cancel and retry | `POST /v1/jobs/{job_id}/cancel`, `POST /v1/jobs/{job_id}/retry` |
| Attempts, logs, and primary output | `GET /v1/jobs/{job_id}/attempts`, `GET /v1/jobs/{job_id}/logs`, `GET /v1/jobs/{job_id}/content` |
| Upload and inspect assets | `POST /v1/assets`, `GET /v1/assets/{asset_id}` |
| Download and delete assets | `GET /v1/assets/{asset_id}/content`, `DELETE /v1/assets/{asset_id}` |
| Asset relationships | `GET /v1/assets/{asset_id}/sources`, `GET /v1/assets/{asset_id}/derivations` |
| GPU status and leases | `GET /v1/gpu/status`, `GET /v1/gpu/leases` |
| Storage status | `GET /v1/storage/status` |
| Development Mock submission | `POST /v1/dev/mock-jobs` (development and test environments) |

### Upload a reference image

Run the examples from the server directory and set `DF_API_KEY` in the client shell. Use a local static PNG named `reference.png` or adjust the file path. The multipart field is `file`. Both new and deduplicated uploads return an asset `id`.

```bash
base=http://127.0.0.1:8766
reference_id=$(curl -fsS "$base/v1/assets" \
  -H "Authorization: Bearer $DF_API_KEY" \
  -F 'file=@reference.png;type=image/png' |
  .venv/bin/python -c 'import json, sys; print(json.load(sys.stdin)["id"])')
```

### Submit image and video jobs

The three H3 examples require the matching profile IDs to be configured and enabled. Requests must fit the configured limits. The [CPU Mock path](#run-locally-with-the-cpu-mock-engine) exercises scheduling and download on a development machine.

**Text-to-image**

```bash
curl -fsS "$base/v1/images/generations" \
  -H "Authorization: Bearer $DF_API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: h3-text-image-01' \
  -d '{"model_id":"h3-image-int8","prompt":"A ceramic bowl on a wooden table","width":1024,"height":1024,"seed":42}'
```

**Single-reference image generation**

```bash
curl -fsS "$base/v1/images/generations" \
  -H "Authorization: Bearer $DF_API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: h3-ref-image-01' \
  -d '{"model_id":"h3-image-int8","prompt":"Reimagine this scene at dusk","width":1024,"height":1024,"seed":42,"reference_asset_ids":["'"$reference_id"'"]}'
```

For multi-reference image generation, supply multiple asset IDs in `reference_asset_ids` in the intended order.

**Silent text-to-video with FL2VA**

```bash
curl -fsS "$base/v1/videos/generations" \
  -H "Authorization: Bearer $DF_API_KEY" \
  -H 'Content-Type: application/json' \
  -H 'Idempotency-Key: h3-fl2va-video-01' \
  -d '{"model_id":"h3-fl2va-int8","mode":"text_to_video","prompt":"Ripples move across a lake at dusk","width":768,"height":512,"frames":73,"seed":42,"audio_mode":"none"}'
```

The generation routes return HTTP `202 Accepted` and JSON such as `{"job_id":"<job-id>","status":"queued","idempotent_reuse":false}`. Reuse an `Idempotency-Key` only for the same request. A different payload with the same key returns HTTP `409`.

### Check, cancel, or download a job

```bash
job_id='<job_id from submission>'
curl -fsS "$base/v1/jobs/$job_id" -H "Authorization: Bearer $DF_API_KEY"
```

Poll the job detail for `status`, `progress`, and `output_asset_id`. To cancel a queued or running job, use the following command while the job is still cancelable.

```bash
curl -fsS -X POST "$base/v1/jobs/$job_id/cancel" \
  -H "Authorization: Bearer $DF_API_KEY"
```

When a job reaches `completed`, download its primary output. Use `result.png` for image or Mock jobs and `result.mp4` for video jobs.

```bash
curl -fsS "$base/v1/jobs/$job_id/content" \
  -H "Authorization: Bearer $DF_API_KEY" -o result.png
```

## Project Structure

```text
DramaForge-Server/
├── app/
│   ├── main.py       # FastAPI setup, service routes, and startup
│   ├── api/          # Generation request handlers
│   ├── config/       # Environment and YAML settings
│   ├── database/     # Async SQLite models and repositories
│   ├── engines/      # Engine interface, Mock engine, and Tela adapters
│   ├── gpu/          # NVML, device policy, locks, and leases
│   ├── media/        # Media probing and validation
│   ├── ops/          # Service lifecycle, diagnostics, and maintenance commands
│   ├── services/     # Asset publication and relationships
│   ├── storage/      # Cleanup and storage locking
│   └── tasks/        # Persistent job state and scheduler
├── configs/          # Service and model templates
├── migrations/       # Alembic revision history
├── scripts/          # Installation and service commands
├── tests/            # Unit and integration suites
└── docs/             # Deployment, APIs, and acceptance procedures
```

## Development

Install the development dependencies into the project virtual environment. The local suites use temporary databases and storage, a CPU Mock engine, and simulated CLI and GPU devices for H3 integration. Keep FFmpeg and ffprobe installed so the suite can generate and inspect media fixtures.

```bash
./scripts/install.sh --dev
.venv/bin/python -m pytest -q
.venv/bin/python -m ruff check .
.venv/bin/python -m mypy app
.venv/bin/python -m compileall app
```

For schema changes, point the configuration at a development database, generate a revision, and review it before applying the migration. [Database migrations](docs/database-migrations.md)

```bash
.venv/bin/python -m alembic revision --autogenerate -m "describe schema change"
./scripts/migrate.sh upgrade
```

## Roadmap

- [x] Core FastAPI service
- [x] Database schema and migrations
- [x] Media asset management
- [x] Persistent job scheduler
- [x] Exclusive GPU resource management
- [x] Tela CLI execution engine
- [x] H3 Image adapter
- [x] H3 Video adapters
- [x] H3 FaceFix (caller-supplied source video and synchronized mask)
- [x] SeedVR2 video upscaling integration
- [x] Deployment and operations tools
- [x] DramaForge Desktop API integration
- [ ] Linux GPU hardware validation by GPU UUID and budget
- [ ] Real-world image and video generation benchmarks
- [x] Video face detection and tracking
- [x] Temporal face mask generation
- [ ] Batch inference optimization

## Documentation

| Topic | Guides |
| --- | --- |
| Deploy and operate | [Linux deployment](docs/deployment-linux.md) · [Database migrations](docs/database-migrations.md) |
| Media and scheduling | [Media assets](docs/media-assets.md) · [Job scheduler](docs/job-scheduler.md) · [GPU scheduler](docs/gpu-scheduler.md) |
| Configure inference | [Tela CLI integration](docs/tela-cli.md) · [Tela CLI capabilities](docs/tela-cli-capabilities.md) · [H3 Image](docs/h3-image.md) · [H3 Video](docs/h3-video.md) |
| Video post-processing | [H3 FaceFix and SeedVR2](docs/video-postprocessing.md) · [Face tracking and masks](docs/face-masks.md) |
| Review validation | [Phase 1 acceptance](docs/phase1-acceptance.md) · [Phase 2 Linux acceptance](docs/phase2-acceptance.md) · [Phase 2 development status](PHASE2_STATUS.md) · [Phase 3 post-processing status](PHASE3_STATUS.md) |

## Security

- The API uses a shared Bearer key. Production requires a non-placeholder key. The default listener is loopback. For remote access, configure TLS and access restrictions before exposing the service.
- Operators choose the trusted Tela binary and control model paths. Clients submit asset IDs and generation parameters. The service stages inputs and outputs in separate attempt directories, builds an argument vector, and launches the CLI directly without a shell.
- The runner checks job ownership and the exclusive GPU lease before launching Tela. An unconfirmed process exit or unknown GPU state can keep a lease blocked.
- Tela runs offline using the configured local weights, with automatic downloads disabled. This deployment model is a single self-hosted instance with one server worker and a shared asset store.

## Contributing

Open an Issue for a bug report or feature request. For bugs, include reproduction steps, relevant versions, and sanitized logs. For features, describe the workflow and the expected API behavior. In a pull request, explain what changed, run the development checks, and keep API examples and both README translations in sync. Include the relevant test results and state whether inference checks used simulated devices or real hardware.

## Acknowledgements

DramaForge-Server is an independent integration. Thanks to [Tela](https://github.com/sfumato-ai/tela), [MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3), [MiniMax H3 Image](https://github.com/MiniMax-AI/MiniMax-H3-Image), [FastAPI](https://fastapi.tiangolo.com/), [SQLAlchemy](https://www.sqlalchemy.org/), [FFmpeg](https://ffmpeg.org/), and [Pillow](https://python-pillow.org/).

## License

Copyright 2026 LeonSunDev. DramaForge-Server's own source code, including its Tela adapter, is licensed under the Apache License, Version 2.0. [License text](LICENSE) · [Copyright notice](NOTICE)

The project's Apache-2.0 license does not cover the standalone Tela inference engine, MiniMax H3 or H3 Image model weights, or other third-party components. You must comply with the applicable upstream licenses for the components you use or redistribute. [Third-party notices](THIRD_PARTY_NOTICES.md)
