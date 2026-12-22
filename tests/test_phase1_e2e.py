import hashlib
import io
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app import main
from app.config.settings import settings
from app.database import ModelRecord, configure_sqlite_engine
from app.database.revisions import expected_heads
from tests.conftest import NoGpuMonitor
from tests.test_job_scheduler import AUTH, wait_job
from tests.test_migrations import alembic


def configure_app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, environment="development") -> None:
    engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'migration-test.sqlite3'}")
    configure_sqlite_engine(engine)
    monkeypatch.setattr(main, "engine", engine)
    monkeypatch.setattr(main, "Session", async_sessionmaker(engine, expire_on_commit=False))
    monkeypatch.setattr(settings, "storage_root", tmp_path / "storage")
    monkeypatch.setattr(settings, "environment", environment)
    monkeypatch.setattr(settings, "api_key", "test-secret")
    monkeypatch.setattr(settings, "scheduler_poll_interval_seconds", 0.02)

    async def reject_create_all() -> None:
        pytest.fail("E2E must start on a real Alembic database")

    monkeypatch.setattr(main, "init_db", reject_create_all)


def test_phase1_asset_job_cancel_retry_download_and_restart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configure_app(tmp_path, monkeypatch)
    assert not (tmp_path / "migration-test.sqlite3").exists()
    alembic(tmp_path, "upgrade", "head")
    assert all(head in alembic(tmp_path, "current").stdout for head in expected_heads())
    source = io.BytesIO()
    Image.new("RGB", (12, 9), "#ec461d").save(source, format="PNG")
    source_bytes = source.getvalue()
    app = main.create_app()
    app.state.gpu_monitor = NoGpuMonitor()

    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/ready").json() == {"status": "ready"}
        assert client.get("/v1/system/info").status_code == 401
        assert client.get("/v1/system/info", headers=AUTH).status_code == 200
        assert client.get("/v1/capabilities", headers=AUTH).json()["execution"]["mock"] == "available"
        assert client.get("/v1/storage/status", headers=AUTH).json()["total_bytes"] > 0
        assert client.get("/v1/gpu/leases", headers=AUTH).json() == {"data": []}
        spec = client.get("/openapi.json").json()
        assert spec["components"]["securitySchemes"]["HTTPBearer"]["scheme"] == "bearer"
        assert spec["paths"]["/v1/jobs"]["get"]["security"] == [{"HTTPBearer": []}]

        uploaded = client.post(
            "/v1/assets", headers=AUTH, files={"file": ("source.png", source_bytes, "image/png")}
        )
        assert uploaded.status_code == 200, uploaded.text
        source_id = uploaded.json()["id"]
        parameters = {"mock_steps": 12, "mock_delay_seconds": 0.07, "mock_color": "#1634a1"}
        body = {"input_asset_ids": [source_id], "parameters": parameters}
        submit_headers = {**AUTH, "Idempotency-Key": "phase1-e2e"}
        submitted = client.post("/v1/dev/mock-jobs", headers=submit_headers, json=body)
        assert submitted.status_code == 200, submitted.text
        job_id = submitted.json()["id"]
        assert client.post("/v1/dev/mock-jobs", headers=submit_headers, json=body).json()["id"] == job_id
        assert wait_job(client, job_id, {"running"})["status"] == "running"
        assert client.post(f"/v1/jobs/{job_id}/cancel", headers=AUTH).json()["status"] == "canceling"
        assert wait_job(client, job_id, {"canceled"})["output_asset_ids"] == []
        assert client.post(f"/v1/jobs/{job_id}/retry", headers=AUTH).json()["status"] == "queued"
        completed = wait_job(client, job_id, {"completed"})
        assert completed["parameters"] == parameters and completed["input_asset_ids"] == [source_id]
        output_id = completed["output_asset_id"]
        attempts = client.get(f"/v1/jobs/{job_id}/attempts", headers=AUTH).json()["data"]
        assert [row["status"] for row in attempts] == ["canceled", "completed"]
        assert len({row["attempt_id"] for row in attempts}) == 2
        assert attempts[1]["output_asset_ids"] == [output_id]
        events = client.get(f"/v1/jobs/{job_id}/logs", headers=AUTH).json()["data"]
        assert events[0]["status"] == "queued" and events[-1]["status"] == "completed"
        assert {event["status"] for event in events} >= {"running", "canceling", "canceled", "postprocessing"}
        jobs = client.get("/v1/jobs?status=completed", headers=AUTH).json()["data"]
        assert [job["id"] for job in jobs] == [job_id]

        metadata = client.get(f"/v1/assets/{output_id}", headers=AUTH).json()
        assert metadata["media_type"] == "image/png" and metadata["metadata"]["width"] == 64
        download = client.get(f"/v1/jobs/{job_id}/content", headers=AUTH)
        assert download.status_code == 200
        assert hashlib.sha256(download.content).hexdigest() == metadata["sha256"]
        with Image.open(io.BytesIO(download.content)) as output:
            assert output.getpixel((0, 0)) == (22, 52, 161)
        partial = client.get(f"/v1/assets/{output_id}/content", headers={**AUTH, "Range": "bytes=0-7"})
        assert (partial.status_code, partial.content) == (206, download.content[:8])
        assert partial.headers["content-range"] == f"bytes 0-7/{len(download.content)}"
        assert client.get(f"/v1/assets/{source_id}/content", headers=AUTH).content == source_bytes
        assert client.get(f"/v1/assets/{source_id}/content", headers={"Authorization": "Bearer invalid"}).status_code == 401
        assert client.get(f"/v1/assets/{source_id}/derivations", headers=AUTH).status_code == 200
        assert client.get(f"/v1/assets/{output_id}/sources", headers=AUTH).status_code == 200
        scheduler = app.state.scheduler.task

    assert scheduler is not None and scheduler.done()
    restarted_app = main.create_app()
    with TestClient(restarted_app) as restarted:
        assert restarted.get("/ready").status_code == 200
        job = restarted.get(f"/v1/jobs/{job_id}", headers=AUTH).json()
        assert job["status"] == "completed" and job["attempts"] == 2
        assert restarted.get(f"/v1/jobs/{job_id}/content", headers=AUTH).content == download.content
        assert restarted.get(f"/v1/assets/{source_id}/content", headers=AUTH).content == source_bytes


def test_production_authenticated_api_filters_unregistered_models(tmp_path, monkeypatch) -> None:
    import asyncio

    configure_app(tmp_path, monkeypatch, environment="production")
    alembic(tmp_path, "upgrade", "head")

    async def seed() -> None:
        async with main.Session.begin() as session:
            session.add(ModelRecord(id="reserved", name="Reserved", engine="tela",
                                    availability="available", tasks=["video_generation"]))

    asyncio.run(seed())
    with TestClient(main.create_app()) as client:
        assert client.get("/v1/models", headers={"Authorization": "Bearer incorrect"}).status_code == 401
        assert client.post("/v1/dev/mock-jobs", headers=AUTH, json={}).status_code == 404
        caps = client.get("/v1/capabilities", headers=AUTH).json()
        assert caps["engines"] == [] and caps["execution"]["mock"] == "disabled"
        assert all(caps["execution"][key] == "not_implemented" for key in (
            "tela", "h3_image", "h3_video", "h3_face_fix", "seedvr2"
        ))
        rows = client.get("/v1/models", headers=AUTH).json()["data"]
        assert rows[0]["availability"] == "unavailable" and "weights_path" not in rows[0]
        assert client.get("/v1/models/reserved", headers=AUTH).json()["availability"] == "unavailable"


def test_production_start_requires_alembic_head(tmp_path, monkeypatch) -> None:
    configure_app(tmp_path, monkeypatch, environment="production")
    alembic(tmp_path, "upgrade", "bac813fb4e12")
    with pytest.raises(RuntimeError, match="Database revision mismatch"), TestClient(main.create_app()):
        pytest.fail("Production started on an outdated schema")


@pytest.mark.parametrize("key", ["", "dev-key-change-me", "replace-with-local-secret"])
def test_production_start_rejects_default_or_empty_key(tmp_path, monkeypatch, key) -> None:
    configure_app(tmp_path, monkeypatch, environment="production")
    monkeypatch.setattr(settings, "api_key", key)
    with pytest.raises(ValueError, match="DF_API_KEY"), TestClient(main.create_app()):
        pytest.fail("Production accepted an insecure key")
    assert not (tmp_path / "migration-test.sqlite3").exists()
