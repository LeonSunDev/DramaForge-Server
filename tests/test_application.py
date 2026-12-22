import pytest
from fastapi.testclient import TestClient


def test_app_lifecycle_and_no_gpu(client: TestClient) -> None:
    assert client.get('/health').status_code == 200
    response = client.get('/v1/gpu/status', headers={'Authorization': 'Bearer test-secret'})
    assert response.status_code == 200
    payload = response.json()
    assert payload['status'] == 'unavailable' and payload['devices'] == []
    assert payload['nvml_available'] is False and payload['reason'] == 'NVML_UNAVAILABLE'


def test_mock_engine_is_not_enabled_in_production(client: TestClient, monkeypatch, tmp_path) -> None:
    from app import main
    from app.config.settings import settings
    monkeypatch.setattr(settings, 'environment', 'production')
    monkeypatch.setattr(settings, 'storage_root', tmp_path / 'production-storage')
    with TestClient(main.create_app()) as production_client:
        response = production_client.post('/v1/dev/mock-jobs', headers={'Authorization': 'Bearer test-secret'}, json={'parameters': {}})
        assert response.status_code == 404


def test_failed_production_revision_check_releases_storage_lock(client: TestClient, monkeypatch, tmp_path) -> None:
    from app import main
    from app.config.settings import settings
    from app.storage.maintenance import StorageLock

    root = tmp_path / 'revision-failure-storage'
    monkeypatch.setattr(settings, 'environment', 'production')
    monkeypatch.setattr(settings, 'storage_root', root)

    async def reject_revision(_engine) -> None:
        raise RuntimeError('test revision mismatch')

    monkeypatch.setattr(main, 'assert_database_current', reject_revision)
    with pytest.raises(RuntimeError, match='revision mismatch'), TestClient(main.create_app()):
        pytest.fail('production app should reject an incompatible schema')

    lock = StorageLock(root)
    assert lock.acquire()
    lock.release()
