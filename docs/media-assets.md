# Media assets
`POST /v1/assets` accepts multipart `file` with Bearer auth. Pillow validates PNG/JPEG/WebP. ffprobe validates audio/video streams. GET asset returns persisted metadata; content returns original bytes. Structural validation is not full video decode. Animated images report frame count and animation status, but only the first frame is decoded; later frames have not been fully validated. SHA256 duplicates return the existing asset ID. Limits are server controlled.

Server media controls are configurable in YAML under `media`: `ffmpeg_binary`, `ffprobe_binary`, `probe_timeout_seconds`, `max_upload_bytes`, `max_image_pixels`, `max_video_duration_seconds`, and `max_audio_duration_seconds`. Corresponding `DF_...` environment variables override YAML; Pydantic rejects non-positive limits. HTTP error mapping: 413 FILE_TOO_LARGE, 415 UNSUPPORTED_MEDIA_TYPE, 422 INVALID_MEDIA/MEDIA_TYPE_MISMATCH/IMAGE_TOO_LARGE/VIDEO_TOO_LONG/AUDIO_TOO_LONG, 503 MEDIA_TOOL_UNAVAILABLE, 504 MEDIA_PROBE_TIMEOUT, 500 STORAGE_WRITE_FAILED, and 404 ASSET_NOT_FOUND.

## Storage capacity and cleanup

`GET /v1/storage/status` reports total, used, free bytes and percent for the filesystem containing the configured `storage.root`. Configure `storage.min_free_bytes` to reject new uploads with `STORAGE_CAPACITY_EXCEEDED` (HTTP 507) when free space falls below the threshold. This never deletes an existing asset; a filesystem `ENOSPC` during a write is still handled as a storage failure.

Cleanup is a separate offline maintenance command and defaults to a preview:

```bash
.venv/bin/python -m app.storage.cleanup --dry-run --json
.venv/bin/python -m app.storage.cleanup --apply --json
```

Before `--apply`, stop DramaForge-Server and any other process that accesses the same storage. Apply mode takes the storage lock and refuses to proceed when that lock is held. The lock is cooperative; tools that bypass it cannot be detected, so the operator must provide an exclusive maintenance window. The command only examines direct regular files in the service-owned `temp/` and `assets/` directories. It recognizes UUID `.upload`/`.derived` temporary names and UUID asset names, enforces the configured 24 hour default retention, and checks every asset database path before deletion. Any database/version check error aborts cleanup. Files referenced by any asset row, symlinks, unrecognized files, recent files, files outside the managed directories, and everything under `jobs/` are preserved. The report separates candidates (`reclaimable_bytes`) from actual deletion (`reclaimed_bytes`). No cleanup runs automatically at app startup or in the background.

## Range and derivations

Authenticated content downloads accept one `Range: bytes=start-end`, open-ended (`bytes=start-`) or suffix (`bytes=-count`) interval and return 206 with Content-Range. Invalid, unsatisfiable and multi-range requests return 416; multipart byte ranges are intentionally unsupported and full multipart byte-range protocol behavior is not implemented. Full downloads return 200. Range bodies use a bounded synchronous iterator which Starlette runs in its thread pool; the file handle closes when iteration ends or is cancelled. Derivation records are created by the internal AssetService and queried through `/v1/assets/{id}/derivations` and `/sources`; no client write endpoint or inference is exposed. Assets referenced by derivation rows or active jobs cannot be deleted. SHA256-identical output reuses the existing asset and a self-derivation is rejected.

## Internal derived output registration

An inference worker writes completed output under `settings.storage_root / "jobs" / <job-id>/`, then calls the service with that server-owned path:

```python
async with Session() as session:
    result = await AssetService(session).register_derived_asset(
        source_asset_id=source_id,
        output_path=work_dir / "face-repair.mp4",
        derivation_type="face_repair",
        job_id=job_id,
        parameters={"denoise": 0.65, "seed": 42},
    )
    if result.unchanged:
        return result.source  # identical bytes; no self-link
    return result.output
```

The service validates, hashes and publishes through the same `publish_file` routine used by upload, and commits asset and derivation together. Identical output reuses an existing asset; identical source output returns `unchanged`. SQLite write intent serializes graph checks with relation writes. A crash between file publication and DB commit can leave an orphan for the future cleanup phase. Range responses use a synchronous bounded-chunk iterator handled by Starlette's threadpool. Single ranges are supported; multipart ranges return 416.
