from __future__ import annotations

import asyncio
import math
import shutil
import subprocess
import tempfile
from contextlib import suppress
from dataclasses import dataclass, field
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import anyio
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.config.settings import FaceMaskSettings
from app.engines.base import (
    EngineExecutionError, EngineResult, ExecutionCancelled, ExecutionContext, OutputDerivation,
)
from app.gpu.resources import ResourceRequest
from app.media.video_output import VideoOutput

FACE_MASK_TASK = "face_mask_generation"
FACE_MASK_MODEL = "opencv-face-mask-v1"
MAX_MASK_FRAMES = 14_400

Box = tuple[float, float, float, float]


class FaceMaskParameters(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)
    video_asset_id: str
    width: int = Field(ge=2, le=3840)
    height: int = Field(ge=2, le=3840)
    fps: str
    frames: int | None = Field(default=None, ge=1, le=MAX_MASK_FRAMES)
    duration_seconds: float = Field(gt=0, le=120, allow_inf_nan=False)
    min_face_size: int = Field(default=32, ge=24, le=512)
    detection_interval: int = Field(default=1, ge=1, le=12)
    max_gap_frames: int = Field(default=8, ge=0, le=72)
    padding: float = Field(default=1.5, ge=1, le=3, allow_inf_nan=False)
    feather_px: int = Field(default=12, ge=0, le=128)
    max_faces: int = Field(default=16, ge=1, le=32)

    @model_validator(mode="after")
    def timeline(self) -> FaceMaskParameters:
        try:
            fps = Fraction(self.fps)
        except (ValueError, ZeroDivisionError) as exc:
            raise ValueError("A valid source frame rate is required") from exc
        if not 1 <= fps <= 60 or self.width % 2 or self.height % 2:
            raise ValueError("Face masks require even dimensions and a frame rate from 1 to 60")
        if self.max_gap_frames < self.detection_interval - 1:
            raise ValueError("max_gap_frames must cover the detection interval")
        if self.duration_seconds * float(fps) > MAX_MASK_FRAMES + 1:
            raise ValueError("Source exceeds the face mask frame limit")
        return self


def face_mask_config(settings: FaceMaskSettings) -> dict[str, Any]:
    return {
        "detector": "opencv-yunet" if settings.yunet_model else "opencv-haar", "version": 1,
        "model_path": str(settings.yunet_model) if settings.yunet_model else None,
        "score_threshold": settings.score_threshold,
    }


def _create_detector(model_path: str | None, threshold: float) -> Any:
    import cv2

    if model_path:
        if not Path(model_path).is_file():
            raise ValueError("YuNet model is unavailable")
        detector = cv2.FaceDetectorYN.create(model_path, "", (320, 320), threshold, 0.3, 5000)
        if detector is None:
            raise ValueError("YuNet model could not be loaded")
        return detector
    cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(str(cascade))
    if not cascade.is_file() or detector.empty():
        raise ValueError("Haar cascade is unavailable")
    return detector


@lru_cache(maxsize=8)
def detector_available(model_path: str | None, threshold: float) -> bool:
    try:
        import numpy  # noqa: F401
        _create_detector(model_path, threshold)
        return True
    except Exception:
        return False


def face_mask_available(ffmpeg: str, settings: FaceMaskSettings) -> bool:
    model = str(settings.yunet_model) if settings.yunet_model else None
    return detector_available(model, settings.score_threshold) and shutil.which(ffmpeg) is not None


def _blend(a: Box, b: Box, weight: float) -> Box:
    return tuple(x + (y - x) * weight for x, y in zip(a, b, strict=True))  # type: ignore[return-value]


def _clamp(box: Box, width: int, height: int) -> Box:
    x, y, w, h = box
    x, y = max(0.0, min(x, width - 1.0)), max(0.0, min(y, height - 1.0))
    return x, y, max(1.0, min(w, width - x)), max(1.0, min(h, height - y))


def _match_score(a: Box, b: Box) -> float | None:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    intersection = max(0.0, min(ax + aw, bx + bw) - max(ax, bx)) * max(
        0.0, min(ay + ah, by + bh) - max(ay, by)
    )
    iou = intersection / max(1.0, aw * ah + bw * bh - intersection)
    distance = math.hypot(ax + aw / 2 - bx - bw / 2, ay + ah / 2 - by - bh / 2)
    relative = distance / max(1.0, (aw + ah + bw + bh) / 4)
    if iou < 0.05 and relative > 0.75:
        return None
    return iou + 0.25 * max(0.0, 1 - relative)


@dataclass
class _Track:
    last_frame: int
    box: Box
    velocity: Box = (0.0, 0.0, 0.0, 0.0)
    boxes: dict[int, Box] = field(default_factory=dict)

    def predict(self, frame: int, width: int, height: int) -> Box:
        elapsed = frame - self.last_frame
        return _clamp(tuple(
            value + speed * elapsed for value, speed in zip(self.box, self.velocity, strict=True)
        ), width, height)  # type: ignore[arg-type]

    def observe(self, frame: int, detection: Box, width: int, height: int) -> None:
        elapsed = frame - self.last_frame
        predicted = self.predict(frame, width, height)
        updated = _blend(predicted, detection, 0.7 if elapsed == 1 else 0.85)
        for index in range(self.last_frame + 1, frame + 1):
            self.boxes[index] = _blend(self.box, updated, (index - self.last_frame) / elapsed)
        self.velocity = tuple(
            0.5 * speed + 0.5 * (new - old) / elapsed
            for speed, new, old in zip(self.velocity, updated, self.box, strict=True)
        )  # type: ignore[assignment]
        self.last_frame, self.box = frame, updated


def _scan_video(
    source: Path, params: FaceMaskParameters, settings: FaceMaskSettings, cancelled: Callable[[], bool],
    report: Callable[[float, str], None],
) -> tuple[list[list[Box]], int, int]:
    import cv2

    try:
        detector = _create_detector(str(settings.yunet_model) if settings.yunet_model else None,
                                    settings.score_threshold)
    except Exception as exc:
        raise EngineExecutionError("FACE_DETECTOR_UNAVAILABLE", "OpenCV face detector is unavailable") from exc
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        capture.release()
        raise EngineExecutionError("FACE_VIDEO_DECODE_FAILED", "Could not open the source video")

    tracks: list[_Track] = []
    active: list[_Track] = []
    previous = None
    frame_index = 0
    cuts = 0
    estimated_frames = params.frames or max(1, int(params.duration_seconds * float(Fraction(params.fps))))
    try:
        while True:
            if cancelled():
                raise ExecutionCancelled
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[1] != params.width or frame.shape[0] != params.height:
                raise EngineExecutionError("FACE_VIDEO_GEOMETRY_CHANGED", "Decoded video dimensions changed")
            if frame_index >= MAX_MASK_FRAMES:
                raise EngineExecutionError("FACE_VIDEO_TOO_LONG", "Source exceeds the face mask frame limit")
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            thumbnail = cv2.resize(gray, (32, 18), interpolation=cv2.INTER_AREA)
            cut = previous is not None and float(cv2.absdiff(thumbnail, previous).mean()) > 75
            previous = thumbnail
            if cut:
                active = []
                cuts += 1
            active = [track for track in active if frame_index - track.last_frame <= params.max_gap_frames + 1]
            detections: list[Box] = []
            if cut or frame_index % params.detection_interval == 0:
                scale = min(1.0, 1920 / max(params.width, params.height))
                if settings.yunet_model:
                    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
                    detector.setInputSize((small.shape[1], small.shape[0]))
                    _, found = detector.detect(small)
                    found = [] if found is None else (row[:4] for row in found)
                else:
                    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else gray
                    size = max(24, round(params.min_face_size * scale))
                    found = detector.detectMultiScale(small, scaleFactor=1.1, minNeighbors=5, minSize=(size, size))
                detections = sorted(
                    ((float(x / scale), float(y / scale), float(w / scale), float(h / scale))
                     for x, y, w, h in found if min(w, h) / scale >= params.min_face_size),
                    key=lambda box: box[2] * box[3], reverse=True,
                )[:params.max_faces]

            pairs: list[tuple[float, int, int]] = []
            for ti, track in enumerate(active):
                predicted = track.predict(frame_index, params.width, params.height)
                for di, detection in enumerate(detections):
                    score = _match_score(predicted, detection)
                    if score is not None:
                        pairs.append((score, ti, di))
            matched_tracks: set[int] = set()
            matched_detections: set[int] = set()
            for _, ti, di in sorted(pairs, reverse=True):
                if ti in matched_tracks or di in matched_detections:
                    continue
                active[ti].observe(frame_index, detections[di], params.width, params.height)
                matched_tracks.add(ti)
                matched_detections.add(di)
            for ti, track in enumerate(active):
                if ti not in matched_tracks and frame_index - track.last_frame <= params.max_gap_frames:
                    track.boxes[frame_index] = track.predict(frame_index, params.width, params.height)
            for di, detection in enumerate(detections):
                if di not in matched_detections:
                    track = _Track(frame_index, detection, boxes={frame_index: detection})
                    tracks.append(track)
                    active.append(track)
            frame_index += 1
            if frame_index % 100 == 0:
                report(min(0.65, 0.65 * frame_index / estimated_frames), "tracking_faces")
    finally:
        capture.release()

    if not frame_index or (params.frames is not None and frame_index != params.frames):
        raise EngineExecutionError("FACE_VIDEO_DECODE_FAILED", "Decoded frame count differs from the source")
    if not tracks:
        raise EngineExecutionError("NO_FACES_DETECTED", "No faces were detected in the source video")
    frames: list[list[Box]] = [[] for _ in range(frame_index)]
    for track in tracks:
        for index, box in track.boxes.items():
            frames[index].append(box)
    return frames, len(tracks), cuts


def _encode_masks(
    frames: list[list[Box]], params: FaceMaskParameters, output: Path, ffmpeg: str,
    cancelled: Callable[[], bool], report: Callable[[float, str], None],
) -> None:
    import cv2
    import numpy as np

    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray",
        "-s:v", f"{params.width}x{params.height}", "-r", params.fps, "-i", "pipe:0", "-an",
        "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output),
    ]
    with tempfile.TemporaryFile() as errors:
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=errors)
        except OSError as exc:
            raise EngineExecutionError("FACE_MASK_ENCODE_FAILED", "Could not start FFmpeg") from exc
        try:
            assert process.stdin is not None
            for index, boxes in enumerate(frames):
                if cancelled():
                    raise ExecutionCancelled
                mask = np.zeros((params.height, params.width), dtype=np.uint8)
                for x, y, w, h in boxes:
                    center = (round(x + w / 2), round(y + h / 2))
                    axes = (max(1, round(w * params.padding / 2)), max(1, round(h * params.padding / 2)))
                    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1, cv2.LINE_AA)
                if params.feather_px:
                    mask = cv2.GaussianBlur(mask, (0, 0), sigmaX=max(0.5, params.feather_px / 2))
                process.stdin.write(mask.tobytes())
                if index % 100 == 0:
                    report(0.65 + 0.3 * index / len(frames), "encoding_face_masks")
            process.stdin.close()
            while True:
                if cancelled():
                    raise ExecutionCancelled
                try:
                    exit_code = process.wait(timeout=1)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if exit_code != 0:
                raise EngineExecutionError("FACE_MASK_ENCODE_FAILED", "FFmpeg could not encode the mask video")
        except (BrokenPipeError, OSError) as exc:
            raise EngineExecutionError("FACE_MASK_ENCODE_FAILED", "FFmpeg could not encode the mask video") from exc
        finally:
            if process.stdin is not None and not process.stdin.closed:
                with suppress(OSError):
                    process.stdin.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


class FaceMaskEngine:
    name = "face-mask"
    supports_cancellation = True
    runner_timeout_seconds = 3600

    def __init__(self, ffmpeg: str, settings: FaceMaskSettings) -> None:
        self.ffmpeg = ffmpeg
        self.settings = settings

    def capabilities(self) -> dict[str, Any]:
        return {"requires_gpu": False, "supports_cancellation": True, "detector": face_mask_config(self.settings)["detector"]}

    def resource_request(self, model_config: dict[str, Any]) -> ResourceRequest:
        return ResourceRequest(requires_gpu=False, exclusive_gpu=False, resource_type="cpu")

    async def validate(self, task_type: str, parameters: dict[str, Any]) -> None:
        if task_type != FACE_MASK_TASK:
            raise EngineExecutionError("INVALID_TASK", "Unsupported face mask task")
        try:
            FaceMaskParameters.model_validate(parameters)
        except ValidationError as exc:
            raise EngineExecutionError("INVALID_PARAMETERS", "Invalid face mask parameters") from exc

    async def prepare(self, context: ExecutionContext) -> None:
        if (len(context.input_paths) != 1 or context.model_id != FACE_MASK_MODEL
                or context.model_config != face_mask_config(self.settings)):
            raise EngineExecutionError("INVALID_PARAMETERS", "Face mask generation requires one source video")
        if not await anyio.to_thread.run_sync(face_mask_available, self.ffmpeg, self.settings):
            raise EngineExecutionError("FACE_DETECTOR_UNAVAILABLE", "Check face dependencies, model and FFmpeg")
        (context.working_directory / "output").mkdir(exist_ok=True)

    async def execute(self, context: ExecutionContext) -> EngineResult:
        if context.verify_execution is not None:
            await context.verify_execution()
        params = FaceMaskParameters.model_validate(context.parameters)
        loop = asyncio.get_running_loop()

        def report(progress: float, stage: str) -> None:
            asyncio.run_coroutine_threadsafe(context.report_progress(progress, stage), loop).result(timeout=30)

        def process() -> tuple[Path, int, int, int, int]:
            frames, track_count, cuts = _scan_video(
                context.input_paths[0], params, self.settings, context.cancel_event.is_set, report,
            )
            output = context.working_directory / "output" / "face-mask.mp4"
            _encode_masks(frames, params, output, self.ffmpeg, context.cancel_event.is_set, report)
            return output, len(frames), track_count, cuts, sum(bool(boxes) for boxes in frames)

        worker = asyncio.create_task(asyncio.to_thread(process))
        try:
            output, frame_count, tracks, cuts, covered = await asyncio.shield(worker)
        except asyncio.CancelledError:
            context.cancel_event.set()
            # Keep the attempt directory alive until the worker and FFmpeg have stopped.
            with suppress(Exception):
                await asyncio.shield(worker)
            raise
        return EngineResult(
            [output], {"detector": face_mask_config(self.settings)["detector"], "track_count": tracks, "scene_cuts": cuts,
                       "frames_with_faces": covered, "frame_count": frame_count},
            derivations={output: OutputDerivation(params.video_asset_id, "face_mask_generation")},
            video_output=VideoOutput(params.width, params.height, frame_count, params.fps, "none",
                                     expected_audio_stream_count=0, expected_duration_seconds=params.duration_seconds),
        )

    async def cancel(self, context: ExecutionContext) -> None:
        context.cancel_event.set()

    async def release(self, context: ExecutionContext) -> None:
        return None
