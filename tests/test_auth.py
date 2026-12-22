from fastapi.testclient import TestClient


def test_missing_key_rejected(client: TestClient) -> None:
    assert client.get('/v1/system/info').status_code == 401


def test_wrong_key_rejected(client: TestClient) -> None:
    response = client.get('/v1/system/info', headers={'Authorization': 'Bearer wrong'})
    assert response.status_code == 401


def test_correct_key_accepted(client: TestClient) -> None:
    response = client.get('/v1/system/info', headers={'Authorization': 'Bearer test-secret'})
    assert response.status_code == 200
    assert response.json()['name'] == 'DramaForge-Server'
