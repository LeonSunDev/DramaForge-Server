from fastapi.testclient import TestClient


def test_health_and_request_id(client: TestClient) -> None:
    response = client.get('/health', headers={'X-Request-ID': 'request-test-1'})
    assert response.status_code == 200
    assert response.json() == {'status': 'ok'}
    assert response.headers['X-Request-ID'] == 'request-test-1'


def test_ready(client: TestClient) -> None:
    response = client.get('/ready')
    assert response.status_code == 200
    assert response.json() == {'status': 'ready'}
