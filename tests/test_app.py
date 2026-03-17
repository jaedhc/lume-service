import pytest
from app import app, limiter
import json

@pytest.fixture
def client():
    app.config['TESTING'] = True
    # Disable rate limiting for most tests to avoid 429 during testing
    limiter.enabled = False
    with app.test_client() as client:
        yield client

def test_health_endpoint(client):
    """Test the health check endpoint returns 200 OK."""
    response = client.get('/api/health')
    assert response.status_code == 200
    assert response.json == {"status": "ok"}

def test_classify_missing_data(client):
    """Test /api/classify returns 400 when no data is provided."""
    response = client.post('/api/classify', json={})
    assert response.status_code == 400
    assert "No data provided" in response.json["message"]

def test_classify_missing_fields(client):
    """Test /api/classify returns 400 when required fields are missing."""
    payload = {"text_lines": ["test"]}
    response = client.post('/api/classify', json=payload)
    assert response.status_code == 400
    assert "Missing required fields" in response.json["message"]

def test_llm_response_cleaning(client, mocker):
    """Test the cleaning logic for LLM responses (markdown blocks)."""
    # Mock the call_llm function instead of the Groq client for simplicity
    mock_response = '```json\n{"merchant": "Test Store", "amount": 50.0}\n```'
    mocker.patch('app.call_llm', return_value=mock_response)
    
    payload = {
        "text_lines": ["Test Store 50.0"],
        "amount_candidates": [50.0],
        "date_candidates": ["2024-03-10"]
    }
    
    response = client.post('/api/classify', json=payload)
    assert response.status_code == 200
    assert response.json["merchant"] == "Test Store"
    assert response.json["amount"] == 50.0

def test_rate_limiting_enforced(client):
    """Test that rate limiting is enforced when enabled."""
    limiter.enabled = True
    # The limit is 5 per minute for /classify
    payload = {
        "text_lines": ["test"],
        "amount_candidates": [0],
        "date_candidates": ["2024-01-01"]
    }
    
    # We need to bypass the actual LLM call to not wait or fail
    with pytest.MonkeyPatch().context() as mp:
        mp.setattr('app.call_llm', lambda x: '{"status": "ok"}')
        
        # Send 5 requests (all should pass)
        for _ in range(5):
            response = client.post('/api/classify', json=payload)
            assert response.status_code == 200
            
        # 6th request should be rate limited
        response = client.post('/api/classify', json=payload)
        assert response.status_code == 429
        assert "Rate limit exceeded" in response.json["message"]
    
    limiter.enabled = False # Reset for other tests
