import pytest
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import numpy as np

# ============================================================================
# Mock class untuk setiap pohon (tree) dalam RandomForest
# ============================================================================
class MockTree:
    def __init__(self, return_value=0.1):
        self.return_value = return_value
    def predict(self, x):
        return np.array([self.return_value])

# ============================================================================
# Buat mock objects sebelum import app
# ============================================================================
mock_model = MagicMock()
mock_trees = [MockTree(0.1) for _ in range(100)]
mock_model.estimators_ = mock_trees

mock_le_gender = MagicMock()
mock_le_gender.classes_ = np.array(['male', 'female'])
mock_le_gender.transform.return_value = np.array([0])

mock_le_pen = MagicMock()
mock_le_pen.classes_ = np.array(['Fattening', 'Kawin', 'Melahirkan'])
mock_le_pen.transform.return_value = np.array([0])

def mock_joblib_load(path):
    path_str = str(path)
    if 'model.pkl' in path_str:
        return mock_model
    elif 'le_gender.pkl' in path_str:
        return mock_le_gender
    elif 'le_pen.pkl' in path_str:
        return mock_le_pen
    raise FileNotFoundError(f"Mock file not found: {path_str}")

# Patch joblib.load sebelum import app
with patch('joblib.load', side_effect=mock_joblib_load):
    from app import app

client = TestClient(app)

# ============================================================================
# Fixture untuk reset semua mock sebelum setiap test
# ============================================================================
@pytest.fixture(autouse=True)
def reset_mocks():
    for tree in mock_trees:
        tree.return_value = 0.1
    mock_le_gender.transform.return_value = np.array([0])
    mock_le_pen.transform.return_value = np.array([0])
    yield

# ============================================================================
# Test Cases
# ============================================================================

def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

def test_predict_success():
    for tree in mock_trees:
        tree.return_value = 0.12
    payload = {
        "initial_weight": 30.0,
        "age_days": 150,
        "feed_silase": 90.0,
        "feed_concentrate": 50.0,
        "gender": "male",
        "pen_category": "Fattening"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["gain"] == 0.12
    assert data["confidence"] == 0.95

def test_predict_confidence_calculation():
    for i, tree in enumerate(mock_trees):
        tree.return_value = 0.1 + (i % 5) * 0.02
    payload = {
        "initial_weight": 30.0,
        "age_days": 150,
        "feed_silase": 90.0,
        "feed_concentrate": 50.0,
        "gender": "male",
        "pen_category": "Fattening"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert 0.5 <= data["confidence"] < 0.95
    assert "gain" in data

def test_predict_confidence_low_variance():
    for tree in mock_trees:
        tree.return_value = 0.15
    payload = {
        "initial_weight": 30.0,
        "age_days": 150,
        "feed_silase": 90.0,
        "feed_concentrate": 50.0,
        "gender": "male",
        "pen_category": "Fattening"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["confidence"] == 0.95
    assert data["gain"] == 0.15

def test_predict_gender_fallback():
    def gender_transform_side_effect(x):
        if x[0] == 'male':
            return np.array([0])
        raise ValueError
    mock_le_gender.transform = MagicMock(side_effect=gender_transform_side_effect)
    payload = {
        "initial_weight": 30.0,
        "age_days": 150,
        "feed_silase": 90.0,
        "feed_concentrate": 50.0,
        "gender": "unknown_gender",
        "pen_category": "Fattening"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    mock_le_gender.transform.assert_any_call(['male'])
    assert response.json()["gain"] == 0.1

def test_predict_pen_category_fallback():
    def pen_transform_side_effect(x):
        if x[0] == 'Fattening':
            return np.array([0])
        raise ValueError
    mock_le_pen.transform = MagicMock(side_effect=pen_transform_side_effect)
    payload = {
        "initial_weight": 30.0,
        "age_days": 150,
        "feed_silase": 90.0,
        "feed_concentrate": 50.0,
        "gender": "male",
        "pen_category": "UnknownPen"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    mock_le_pen.transform.assert_any_call(['Fattening'])
    assert response.json()["gain"] == 0.1

def test_predict_missing_field():
    payload = {
        "initial_weight": 30.0,
        "age_days": 150,
        "feed_concentrate": 50.0,
        "gender": "male",
        "pen_category": "Fattening"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_predict_invalid_data_type():
    payload = {
        "initial_weight": "bukan angka",
        "age_days": 150,
        "feed_silase": 90.0,
        "feed_concentrate": 50.0,
        "gender": "male",
        "pen_category": "Fattening"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_predict_model_exception():
    def bad_predict(x):
        raise Exception("Model prediction error")
    mock_trees[0].predict = MagicMock(side_effect=bad_predict)
    payload = {
        "initial_weight": 30.0,
        "age_days": 150,
        "feed_silase": 90.0,
        "feed_concentrate": 50.0,
        "gender": "male",
        "pen_category": "Fattening"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 400
    assert "Model prediction error" in response.json()["detail"]

def test_predict_negative_values():
    for tree in mock_trees:
        tree.return_value = 0.05
    payload = {
        "initial_weight": -10.0,
        "age_days": -5,
        "feed_silase": -20,
        "feed_concentrate": -30,
        "gender": "male",
        "pen_category": "Fattening"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 400

def test_predict_large_numbers():
    for tree in mock_trees:
        tree.return_value = 2.5
    payload = {
        "initial_weight": 120.0,
        "age_days": 1000,
        "feed_silase": 5000,
        "feed_concentrate": 2000,
        "gender": "male",
        "pen_category": "Fattening"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 400

def test_encoding_fallback_logic():
    """Test bahwa backend menolak kategori asing (status 400)."""
    payload = {
        "initial_weight": 30,
        "age_days": 150,
        "feed_silase": 90,
        "feed_concentrate": 50,
        "gender": "alien",
        "pen_category": "alien"
    }
    response = client.post("/predict", json=payload)
    assert response.status_code == 400