import os
import re
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict


class GpuSettings(BaseModel):
    enabled: bool = True
    allowed_devices: list[str | int] = Field(default_factory=list)
    max_concurrent_jobs_per_device: int = Field(default=1, ge=1, le=1)
    exclusive_mode: bool = True
    min_free_vram_mb: int = Field(default=1024, ge=0)
    lease_heartbeat_seconds: float = Field(default=5, ge=0.01, le=300)
    lease_timeout_seconds: float = Field(default=30, ge=0.05, le=3600)
    acquisition_timeout_seconds: float = Field(default=300, ge=0.01, le=86400)
    monitor_interval_seconds: float = Field(default=2, ge=0.01, le=300)
    lock_directory: Path | None = None
    rental_hourly_rate: Decimal | None = Field(default=None, ge=0, max_digits=12, decimal_places=4)
    rental_currency: str = Field(default="USD", pattern=r"^[A-Z]{3}$")

    @field_validator("allowed_devices", mode="before")
    @classmethod
    def validate_devices(cls, value: Any) -> Any:
        if isinstance(value, list) and any(
            not (
                (type(item) is int and item >= 0)
                or (isinstance(item, str) and re.fullmatch(r"(?:[0-9]+|GPU-[A-Za-z0-9-]+)", item))
            )
            for item in value
        ):
            raise ValueError("allowed_devices must contain GPU UUIDs or non-negative indices")
        return value

    @model_validator(mode="after")
    def validate_policy(self) -> "GpuSettings":
        if not self.exclusive_mode:
            raise ValueError("Phase 1.6 requires exclusive GPU scheduling")
        if self.lease_timeout_seconds <= self.lease_heartbeat_seconds:
            raise ValueError("GPU lease timeout must exceed the heartbeat interval")
        return self


class TelaSettings(BaseModel):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)
    enabled: bool = False
    mode: Literal["cli"] = "cli"
    executable: str = "tela"
    working_directory: Path | None = None
    model_root: Path = Path(__file__).resolve().parents[2] / "model"
    model_allowed_roots: tuple[Path, ...] = ()
    models_file: Path | None = None
    execution_timeout_seconds: float = Field(default=1800, ge=0.05, le=86400)
    video_execution_timeout_seconds: float = Field(default=3600, ge=0.05, le=86400)
    termination_grace_seconds: float = Field(default=15, ge=0.05, le=120)
    capability_probe_timeout_seconds: float = Field(default=15, ge=0.05, le=60)
    log_buffer_bytes: int = Field(default=1048576, ge=1024, le=16777216)

    @field_validator("model_allowed_roots")
    @classmethod
    def absolute_model_roots(cls, roots: tuple[Path, ...]) -> tuple[Path, ...]:
        if any(not path.is_absolute() or path == Path("/") or ".." in path.parts for path in roots):
            raise ValueError("Use dedicated absolute directories for extra model roots")
        return roots

    @field_validator("executable")
    @classmethod
    def valid_executable(cls, value: str) -> str:
        if not value or len(value) > 4096 or any(ord(char) < 32 for char in value):
            raise ValueError("Tela executable must be an absolute path or a PATH command")
        if not Path(value).is_absolute() and not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", value):
            raise ValueError("Tela executable must be an absolute path or a PATH command")
        return value

    @field_validator("working_directory", "model_root")
    @classmethod
    def absolute_path(cls, value: Path | None) -> Path | None:
        if value is not None and (not value.is_absolute() or "\x00" in str(value)):
            raise ValueError("Tela directories must use absolute server paths")
        return value

    @field_validator("model_root", mode="before")
    @classmethod
    def project_relative_model_root(cls, value: Any) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path
        if not path.parts or ".." in path.parts or "\x00" in str(path):
            raise ValueError("Relative model_root must stay inside the project")
        project_root = Path(__file__).resolve().parents[2]
        return project_root / path


class FaceMaskSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    yunet_model: Path | None = None
    score_threshold: float = Field(default=0.85, gt=0, le=1, allow_inf_nan=False)

    @field_validator("yunet_model")
    @classmethod
    def absolute_model_path(cls, value: Path | None) -> Path | None:
        if value is not None and (not value.is_absolute() or ".." in value.parts or "\x00" in str(value)):
            raise ValueError("YuNet model must use an absolute local path")
        return value


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="DF_", env_file=".env", env_nested_delimiter="__", extra="ignore", hide_input_in_errors=True)
    host: str = "127.0.0.1"
    port: int = Field(default=8766, ge=1, le=65535)
    environment: Literal["development", "test", "production"] = "development"
    api_key: str = Field(default="dev-key-change-me", repr=False)
    log_level: Literal["critical", "error", "warning", "info", "debug"] = "info"
    storage_root: Path = Path("./data")
    database_url: str = Field(default="sqlite+aiosqlite:///./data/database/dramaforge.db", repr=False)
    max_upload_mb: int = 1024
    config_file: str | None = None
    tela_url: str = Field(default="", repr=False)  # Legacy configuration only, ignored at runtime.
    tela: TelaSettings = Field(default_factory=TelaSettings)
    face_masks: FaceMaskSettings = Field(default_factory=FaceMaskSettings)
    ffprobe_binary: str = "ffprobe"
    ffmpeg_binary: str = "ffmpeg"
    max_upload_bytes: int = Field(default=1_073_741_824, gt=0)
    max_image_pixels: int = Field(default=67_108_864, gt=0)
    max_video_duration_seconds: int = Field(default=600, gt=0)
    max_audio_duration_seconds: int = Field(default=1800, gt=0)
    probe_timeout_seconds: float = Field(default=30, gt=0)
    temporary_retention_seconds: int = Field(default=86400, gt=0)
    orphan_retention_seconds: int = Field(default=86400, gt=0)
    min_free_bytes: int = Field(default=0, ge=0)
    job_max_attempts: int = Field(default=3, gt=0)
    job_execution_timeout_seconds: float = Field(default=900, gt=0)
    scheduler_poll_interval_seconds: float = Field(default=0.1, gt=0)
    scheduler_shutdown_timeout_seconds: float = Field(default=10, gt=0)
    gpu: GpuSettings = Field(default_factory=GpuSettings)

    def validate_service_key(self) -> None:
        key = self.api_key.strip()
        placeholders = {"dev-key-change-me", "replace-with-local-secret", "change-me", "changeme"}
        if not key or key != self.api_key or any(not 33 <= ord(char) <= 126 for char in key):
            raise ValueError("DF_API_KEY must contain visible ASCII with no spaces")
        if self.environment == "production" and key.lower() in placeholders:
            raise ValueError("Production requires a non-placeholder DF_API_KEY")

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return env_settings, dotenv_settings, init_settings, file_secret_settings


def load_settings(*, yaml_path: Path | None = None, env_file: Path = Path(".env")) -> Settings:
    explicit = os.getenv("DF_CONFIG_FILE")
    path = yaml_path if yaml_path is not None else Path(explicit or "config.yaml")
    values: dict[str, Any] = {"_env_file": env_file}
    if not path.is_file():
        if yaml_path is not None or explicit is not None or path.exists():
            raise ValueError("Configured YAML file is unavailable")
        return Settings(**values)

    try:
        document = yaml.safe_load(path.read_text())
    except (UnicodeError, yaml.YAMLError) as exc:
        raise ValueError("Configuration must use valid YAML") from exc

    def mapping(value: Any, label: str) -> dict[str, Any]:
        if value is None:
            return {}
        if not isinstance(value, dict):
            raise TypeError(f"Configuration section {label} must be a mapping")
        return value

    root = mapping(document, "root")
    sections = {
        "server": {"host": "host", "port": "port", "environment": "environment", "log_level": "log_level"},
        "auth": {"api_key": "api_key"},
        "database": {"url": "database_url"},
        "storage": {"root": "storage_root", "max_upload_mb": "max_upload_mb", "min_free_bytes": "min_free_bytes"},
        "media": {key: key for key in (
            "ffmpeg_binary", "ffprobe_binary", "probe_timeout_seconds", "max_upload_bytes",
            "max_image_pixels", "max_video_duration_seconds", "max_audio_duration_seconds",
        )},
        "scheduler": {
            "max_attempts": "job_max_attempts", "execution_timeout_seconds": "job_execution_timeout_seconds",
            "poll_interval_seconds": "scheduler_poll_interval_seconds",
            "shutdown_timeout_seconds": "scheduler_shutdown_timeout_seconds",
        },
        "tela": {"url": "tela_url"},
    }
    for section, keys in sections.items():
        source = mapping(root.get(section), section)
        values.update({field: source[key] for key, field in keys.items() if key in source})
    cleanup = mapping(mapping(root.get("storage"), "storage").get("cleanup"), "storage.cleanup")
    for key in ("temporary_retention_seconds", "orphan_retention_seconds"):
        if key in cleanup:
            values[key] = cleanup[key]
    values["gpu"] = mapping(root.get("gpu"), "gpu")
    values["tela"] = {key: value for key, value in mapping(root.get("tela"), "tela").items() if key != "url"}
    values["face_masks"] = mapping(root.get("face_masks"), "face_masks")
    return Settings(**values)


settings = load_settings()
