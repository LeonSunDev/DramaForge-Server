import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config.settings import TelaSettings, load_settings
from app.engines.tela.capabilities import probe_cli
from tests.test_job_scheduler import AUTH


@pytest.mark.asyncio
async def test_missing_cli_and_dummy_help_never_activate_operations(tmp_path: Path) -> None:
    absent = TelaSettings(enabled=True, executable=str(tmp_path / "none"))
    missing = await probe_cli(absent)
    assert missing["reason"] == "TELA_NOT_INSTALLED"
    assert not missing["available"] and not missing["probes"]

    program = tmp_path / "sample-cli"
    program.write_text(f"""#!{sys.executable}
import sys
argv = sys.argv[1:]
if argv == ['--help']:
    print('Commands:')
    print('  render   fixture command')
    print('  doctor   fixture command')
elif argv == ['--version']:
    print('tela 0.0.1')
elif argv in (['render', '--help'], ['doctor', '--help']):
    print('help for ' + argv[0])
    print('DF_API_KEY=fixture-credential')
else:
    raise ValueError('unexpected command')
""")
    program.chmod(0o700)
    result = await probe_cli(
        TelaSettings(enabled=True, executable=str(program), working_directory=tmp_path),
        secrets=("fixture-credential",),
    )
    assert result["version"] == "0.0.1"
    assert set(result["probes"]) == {"help", "version", "render_help", "doctor_help"}
    assert all(item["ok"] for item in result["probes"].values())
    assert "fixture-credential" not in str(result)
    assert not result["available"] and set(result["capabilities"].values()) == {"unverified"}


@pytest.mark.asyncio
async def test_render_help_is_probed_even_when_help_layout_is_unrecognized(tmp_path: Path) -> None:
    program = tmp_path / "sample-cli"
    program.write_text(f"""#!{sys.executable}
import sys
argv = sys.argv[1:]
if argv == ['--help']:
    print('Commands: render [OPTIONS], doctor [OPTIONS]')
elif argv == ['--version']:
    print('tela v0.5.24')
elif argv == ['render', '--help']:
    print('render flags: --prompt --output')
else:
    raise ValueError('unexpected command')
""")
    program.chmod(0o700)

    result = await probe_cli(
        TelaSettings(enabled=True, executable=str(program), working_directory=tmp_path),
    )

    assert result["probes"]["help"]["ok"]
    assert result["probes"]["render_help"]["ok"]
    assert result["probes"]["doctor_help"]["status"] == "command_not_advertised"


def test_cli_config_yaml_and_env_override_without_http_fallback(tmp_path: Path, monkeypatch) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("tela:\n  enabled: true\n  executable: tela\n  termination_grace_seconds: 8\n  url: http://legacy.invalid\n")
    monkeypatch.setenv("DF_CONFIG_FILE", str(config))
    monkeypatch.setenv("DF_TELA__TERMINATION_GRACE_SECONDS", "1")
    settings = load_settings()
    assert settings.tela.enabled and settings.tela.mode == "cli"
    assert settings.tela.termination_grace_seconds == 1
    assert settings.tela_url == "http://legacy.invalid"


def test_tela_status_is_authenticated_and_foundation_does_not_claim_gpu_inference(
    client: TestClient, monkeypatch, tmp_path: Path
) -> None:
    from app.config.settings import settings

    monkeypatch.setattr(settings, "tela", TelaSettings(executable=str(tmp_path / "missing")))
    assert client.get("/v1/engines/tela/status").status_code == 401
    response = client.get("/v1/engines/tela/status", headers=AUTH).json()
    assert response["reason"] == "TELA_NOT_INSTALLED" and not response["available"]
    caps = client.get("/v1/capabilities", headers=AUTH).json()
    assert caps["engines"] == ["mock"] and caps["execution"]["mock"] == "available"
    assert not caps["gpu"]["inference_available"]
