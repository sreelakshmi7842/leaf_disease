import os
import pytest
from app.main import app

def test_health(api_client):
    """
    Checks that the GET /health endpoint returns 200 OK and conforms to HealthResponse schema.
    """
    response = api_client.get("/health")
    assert response.status_code == 200
    
    data = response.json()
    assert data["status"] == "ok"
    assert "model_loaded" in data
    assert isinstance(data["model_loaded"], bool)

def test_predict_healthy_apple(api_client, apple_healthy_path):
    """
    Checks that sending a healthy apple leaf returns 200 OK and a valid prediction schema.
    """
    assert os.path.exists(apple_healthy_path)
    with open(apple_healthy_path, "rb") as f:
        files = {"file": ("apple_healthy.jpg", f, "image/jpeg")}
        response = api_client.post("/predict", files=files)
        
    assert response.status_code == 200
    data = response.json()
    
    # Assert JSON keys explicitly to prevent schema drift
    assert "predicted_class" in data
    assert "confidence" in data
    assert "is_diseased" in data
    assert "probabilities" in data
    
    assert isinstance(data["predicted_class"], str)
    assert isinstance(data["confidence"], float)
    assert isinstance(data["is_diseased"], bool)
    assert isinstance(data["probabilities"], dict)
    
    # Probability confidence boundaries
    assert 0.0 <= data["confidence"] <= 1.0

def test_predict_diseased_tomato(api_client, tomato_early_blight_path):
    """
    Checks that sending a diseased tomato leaf returns 200 OK and a valid prediction schema.
    """
    assert os.path.exists(tomato_early_blight_path)
    with open(tomato_early_blight_path, "rb") as f:
        files = {"file": ("tomato_early_blight.jpg", f, "image/jpeg")}
        response = api_client.post("/predict", files=files)
        
    assert response.status_code == 200
    data = response.json()
    
    # Assert JSON keys explicitly
    assert "predicted_class" in data
    assert "confidence" in data
    assert "is_diseased" in data
    assert "probabilities" in data
    
    assert 0.0 <= data["confidence"] <= 1.0

def test_predict_rejects_unsupported_mime(api_client):
    """
    Checks that uploading a file with an unsupported MIME type (like application/pdf) returns 415.
    """
    files = {"file": ("document.pdf", b"%PDF-1.4 ...", "application/pdf")}
    response = api_client.post("/predict", files=files)
    
    assert response.status_code == 415
    data = response.json()
    assert "detail" in data
    assert data["error_code"] == "UNSUPPORTED_MEDIA_TYPE"

def test_predict_rejects_oversized_payload(api_client):
    """
    Checks that uploading a file exceeding 5MB returns 413 Payload Too Large.
    """
    # 5MB + 1 byte
    large_payload = b"0" * (5 * 1024 * 1024 + 1)
    files = {"file": ("large_image.jpg", large_payload, "image/jpeg")}
    response = api_client.post("/predict", files=files)
    
    assert response.status_code == 413
    data = response.json()
    assert "detail" in data
    assert data["error_code"] == "PAYLOAD_TOO_LARGE"

def test_predict_rejects_corrupted_image(api_client):
    """
    Checks that uploading invalid image bytes with a valid MIME type returns 400 Bad Request.
    """
    corrupt_payload = b"Corrupted JPEG contents that PIL cannot decode"
    files = {"file": ("corrupt.jpg", corrupt_payload, "image/jpeg")}
    response = api_client.post("/predict", files=files)
    
    assert response.status_code == 400
    data = response.json()
    assert "detail" in data
    assert data["error_code"] == "INVALID_IMAGE_FILE"

def test_predict_model_not_loaded_503(api_client, apple_healthy_path):
    """
    Checks that accessing the predict endpoint when model_loaded is False returns 503 Service Unavailable.
    Runs locally only (skipped dynamically when testing real Docker targets).
    """
    # Skip if hitting live remote backend since we cannot modify its internal runtime state
    if api_client.base_url is not None:
        pytest.skip("Skipping 503 state override test against live external target.")

    original_state = getattr(app.state, "model_loaded", False)
    app.state.model_loaded = False
    
    try:
        with open(apple_healthy_path, "rb") as f:
            files = {"file": ("apple_healthy.jpg", f, "image/jpeg")}
            response = api_client.post("/predict", files=files)
            
        assert response.status_code == 503
        data = response.json()
        assert "detail" in data
        assert data["error_code"] == "MODEL_OFFLINE"
    finally:
        app.state.model_loaded = original_state

@pytest.mark.integration
def test_docker_integration_ping(api_client):
    """
    Explicit integration test that checks if we are targetting a live container.
    """
    if api_client.base_url is None:
        pytest.skip("Skipping Docker integration test; run with TEST_TARGET=http://localhost:8000 to execute.")
        
    response = api_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True

def test_root_serve_ui(api_client):
    """
    Checks that the root endpoint serves our interactive HTML web UI correctly.
    """
    response = api_client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers.get("content-type", "")
    assert "Zelbytes Leaf Health Analytics" in response.text

