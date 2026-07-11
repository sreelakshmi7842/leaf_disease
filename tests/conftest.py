import os
import pytest
from fastapi.testclient import TestClient
from app.main import app
import requests

class TestClientWrapper:
    """
    Wrapper around TestClient (for local execution) and requests (for live container testing).
    Conforms to the same basic get() and post() interface.
    """
    def __init__(self, base_url=None, client=None):
        self.base_url = base_url
        self._client = client

    def get(self, url, *args, **kwargs):
        if self._client:
            return self._client.get(url, *args, **kwargs)
        return requests.get(f"{self.base_url}{url}", *args, **kwargs)

    def post(self, url, *args, **kwargs):
        if self._client:
            return self._client.post(url, *args, **kwargs)
        return requests.post(f"{self.base_url}{url}", *args, **kwargs)

@pytest.fixture(scope="session")
def api_client():
    target = os.getenv("TEST_TARGET")
    if target:
        yield TestClientWrapper(base_url=target.rstrip("/"))
    else:
        # Run with TestClient as context manager to execute startup lifespan
        with TestClient(app) as client:
            yield TestClientWrapper(client=client)

@pytest.fixture
def apple_healthy_path():
    return os.path.join("tests", "fixtures", "apple_healthy.jpg")

@pytest.fixture
def tomato_early_blight_path():
    return os.path.join("tests", "fixtures", "tomato_early_blight.jpg")
