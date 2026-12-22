from pathlib import Path

from app.config.settings import Settings, load_settings


def test_yaml_config_loads(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / 'settings.yaml'
    config.write_text('server:\n  host: 0.0.0.0\n  port: 9991\n  environment: test\nstorage:\n  root: /tmp/example\n  max_upload_mb: 7\n')
    monkeypatch.setenv('DF_CONFIG_FILE', str(config))
    settings = load_settings()
    assert settings.host == '0.0.0.0'
    assert settings.port == 9991
    assert settings.max_upload_mb == 7


def test_environment_overrides_default(monkeypatch) -> None:
    monkeypatch.setenv('DF_PORT', '9123')
    configured = Settings(_env_file=None)
    assert configured.port == 9123
