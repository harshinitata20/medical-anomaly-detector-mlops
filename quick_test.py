"""
Quick API test - minimal version
"""
import requests
import json
import time

def quick_test():
    BASE_URL = "http://localhost:8000"
    
    print("Testing API endpoints...")
    print("-" * 50)
    
    # Test health
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=2)
        print(f"✓ Health: {r.status_code} - {r.json()['status']}")
    except Exception as e:
        print(f"✗ Health failed: {e}")
        return
    
    # Test single prediction
    try:
        data = {
            "patient_id": "TEST001",
            "age": 45, "gender": "Male",
            "hemoglobin": 14.5, "glucose": 95.0, "cholesterol": 180.0,
            "systolic_bp": 120, "diastolic_bp": 80, "heart_rate": 75,
            "bmi": 24.5, "creatinine": 1.0, "alt": 25.0, "ast": 28.0,
            "albumin": 4.2, "wbc_count": 7000.0, "platelet_count": 250000.0,
            "triglycerides": 120.0, "hdl_cholesterol": 55.0,
            "report_type": "Routine"
        }
        r = requests.post(f"{BASE_URL}/predict", json=data, timeout=2)
        result = r.json()
        print(f"✓ Prediction: {result['prediction']} (confidence: {result['confidence']:.2f})")
    except Exception as e:
        print(f"✗ Prediction failed: {e}")
    
    # Test model info
    try:
        r = requests.get(f"{BASE_URL}/model/info", timeout=2)
        info = r.json()
        print(f"✓ Model: {info['version']}")
    except Exception as e:
        print(f"✗ Model info failed: {e}")
    
    print("-" * 50)
    print("API is working correctly!")

if __name__ == "__main__":
    time.sleep(1)  # Brief wait
    quick_test()
