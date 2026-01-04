"""
Test script for Medical Anomaly Detector API
"""

import requests
import json

BASE_URL = "http://localhost:8000"

def test_health():
    """Test health endpoint"""
    print("\n=== Testing Health Endpoint ===")
    response = requests.get(f"{BASE_URL}/health")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200

def test_prediction():
    """Test single prediction endpoint"""
    print("\n=== Testing Single Prediction ===")
    
    # Sample medical data (normal case)
    test_data = {
        "patient_id": "TEST001",
        "age": 45,
        "gender": "Male",
        "hemoglobin": 14.5,
        "glucose": 95.0,
        "cholesterol": 180.0,
        "systolic_bp": 120,
        "diastolic_bp": 80,
        "heart_rate": 75,
        "bmi": 24.5,
        "creatinine": 1.0,
        "alt": 25.0,
        "ast": 28.0,
        "albumin": 4.2,
        "wbc_count": 7000.0,
        "platelet_count": 250000.0,
        "triglycerides": 120.0,
        "hdl_cholesterol": 55.0,
        "report_type": "Routine"
    }
    
    response = requests.post(f"{BASE_URL}/predict", json=test_data)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200

def test_batch_prediction():
    """Test batch prediction endpoint"""
    print("\n=== Testing Batch Prediction ===")
    
    # Two sample records
    test_data = {
        "records": [
            {
                "patient_id": "TEST001",
                "age": 45,
                "gender": "Male",
                "hemoglobin": 14.5,
                "glucose": 95.0,
                "cholesterol": 180.0,
                "systolic_bp": 120,
                "diastolic_bp": 80,
                "heart_rate": 75,
                "bmi": 24.5,
                "creatinine": 1.0,
                "alt": 25.0,
                "ast": 28.0,
                "albumin": 4.2,
                "wbc_count": 7000.0,
                "platelet_count": 250000.0,
                "triglycerides": 120.0,
                "hdl_cholesterol": 55.0,
                "report_type": "Routine"
            },
            {
                "patient_id": "TEST002",
                "age": 65,
                "gender": "Female",
                "hemoglobin": 9.5,  # Low (anemia)
                "glucose": 180.0,   # High (diabetes)
                "cholesterol": 280.0,  # High
                "systolic_bp": 160,  # High
                "diastolic_bp": 95,  # High
                "heart_rate": 95,
                "bmi": 32.5,
                "creatinine": 2.5,  # High (kidney issues)
                "alt": 85.0,  # High (liver issues)
                "ast": 95.0,  # High
                "albumin": 3.0,
                "wbc_count": 12000.0,
                "platelet_count": 150000.0,
                "triglycerides": 220.0,
                "hdl_cholesterol": 35.0,
                "report_type": "Emergency"
            }
        ]
    }
    
    response = requests.post(f"{BASE_URL}/predict/batch", json=test_data)
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200

def test_model_info():
    """Test model info endpoint"""
    print("\n=== Testing Model Info ===")
    response = requests.get(f"{BASE_URL}/model/info")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200

def test_monitoring_status():
    """Test monitoring status endpoint"""
    print("\n=== Testing Monitoring Status ===")
    response = requests.get(f"{BASE_URL}/monitoring/status?hours=24")
    print(f"Status Code: {response.status_code}")
    print(f"Response: {json.dumps(response.json(), indent=2)}")
    return response.status_code == 200

def main():
    """Run all tests"""
    print("=" * 80)
    print("Medical Anomaly Detector API Test Suite")
    print("=" * 80)
    
    results = {}
    
    try:
        results['health'] = test_health()
    except Exception as e:
        print(f"Health test failed: {e}")
        results['health'] = False
    
    try:
        results['prediction'] = test_prediction()
    except Exception as e:
        print(f"Prediction test failed: {e}")
        results['prediction'] = False
    
    try:
        results['batch_prediction'] = test_batch_prediction()
    except Exception as e:
        print(f"Batch prediction test failed: {e}")
        results['batch_prediction'] = False
    
    try:
        results['model_info'] = test_model_info()
    except Exception as e:
        print(f"Model info test failed: {e}")
        results['model_info'] = False
    
    try:
        results['monitoring'] = test_monitoring_status()
    except Exception as e:
        print(f"Monitoring test failed: {e}")
        results['monitoring'] = False
    
    # Summary
    print("\n" + "=" * 80)
    print("TEST SUMMARY")
    print("=" * 80)
    for test_name, passed in results.items():
        status = "PASSED" if passed else "FAILED"
        symbol = "✓" if passed else "✗"
        print(f"{symbol} {test_name:20s}: {status}")
    
    total = len(results)
    passed = sum(results.values())
    print(f"\nTotal: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed successfully!")
        return 0
    else:
        print(f"\n⚠️  {total - passed} test(s) failed")
        return 1

if __name__ == "__main__":
    exit(main())
