#!/usr/bin/env python
"""
Acceptance test for Phase 4 API.
Tests the running API server with comprehensive checks including explainability.
"""
import sys
import json
import time
import requests
from typing import Dict, Any, List


def wait_for_server(url: str, timeout: int = 30, interval: float = 1.0) -> bool:
    """
    Wait for server to become available.
    
    Args:
        url: Server URL to check
        timeout: Maximum time to wait in seconds
        interval: Time between checks in seconds
        
    Returns:
        True if server becomes available, False otherwise
    """
    print(f"Waiting for server at {url} (timeout: {timeout}s)...")
    start_time = time.time()
    
    while time.time() - start_time < timeout:
        try:
            response = requests.get(f"{url}/health", timeout=2)
            if response.status_code == 200:
                print(f"Server is up! Response time: {time.time() - start_time:.1f}s")
                return True
        except requests.exceptions.RequestException:
            pass
        
        time.sleep(interval)
        print(".", end="", flush=True)
    
    print(f"\nTimeout: Server not available after {timeout} seconds")
    return False


def test_health_endpoint(base_url: str) -> bool:
    """Test /health endpoint."""
    print("\n1. Testing /health endpoint...")
    try:
        response = requests.get(f"{base_url}/health", timeout=5)
        print(f"   Status: {response.status_code}")
        
        if response.status_code != 200:
            print(f"   Error: Expected 200, got {response.status_code}")
            return False
        
        data = response.json()
        print(f"   Status: {data.get('status')}")
        print(f"   Model loaded: {data.get('model_loaded')}")
        print(f"   Timestamp: {data.get('timestamp')}")
        
        if data.get("status") != "healthy":
            print("   Warning: Status is not 'healthy'")
        
        return True
        
    except Exception as e:
        print(f"   Error: {e}")
        return False


def test_model_info_endpoint(base_url: str) -> bool:
    """Test /model_info endpoint."""
    print("\n2. Testing /model_info endpoint...")
    try:
        response = requests.get(f"{base_url}/model_info", timeout=5)
        print(f"   Status: {response.status_code}")
        
        if response.status_code != 200:
            print(f"   Error: Expected 200, got {response.status_code}")
            return False
        
        data = response.json()
        print(f"   Run ID: {data.get('run_id')}")
        print(f"   Model: {data.get('model_name')}")
        print(f"   Threshold: {data.get('threshold')}")
        
        # Validate required fields
        required_fields = ["run_id", "model_name", "threshold", "config", "metrics_summary"]
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            print(f"   Error: Missing fields: {missing_fields}")
            return False
        
        print(f"   Config keys: {list(data['config'].keys())}")
        print(f"   Metrics summary: {list(data['metrics_summary'].keys())}")
        
        return True
        
    except Exception as e:
        print(f"   Error: {e}")
        return False


def test_predict_endpoint(base_url: str) -> bool:
    """Test /predict endpoint."""
    print("\n3. Testing /predict endpoint...")
    
    # Sample data for prediction
    # Note: Hour is calculated from Time: Hour = (Time % (24 * 3600)) / 3600
    sample_rows = [
        {
            "Time": 0.0,
            "V1": -1.359807,
            "V2": -0.072781,
            "V3": 2.536347,
            "V4": 1.378155,
            "V5": -0.338321,
            "V6": 0.462388,
            "V7": 0.239599,
            "V8": 0.098698,
            "V9": 0.363787,
            "V10": 0.090794,
            "V11": -0.551600,
            "V12": -0.617801,
            "V13": -0.991390,
            "V14": -0.311169,
            "V15": 1.468177,
            "V16": -0.470401,
            "V17": 0.207971,
            "V18": 0.025791,
            "V19": 0.403993,
            "V20": 0.251412,
            "V21": -0.018307,
            "V22": 0.277838,
            "V23": -0.110474,
            "V24": 0.066928,
            "V25": 0.128539,
            "V26": -0.189115,
            "V27": 0.133558,
            "V28": -0.021053,
            "Amount": 149.62,
            "Hour": 0.0  # Time=0 -> Hour=0
        },
        {
            "Time": 3600.0,  # 1 hour in seconds
            "V1": 1.191857,
            "V2": 0.266151,
            "V3": 0.166480,
            "V4": 0.448154,
            "V5": 0.060018,
            "V6": -0.082361,
            "V7": -0.078803,
            "V8": 0.085102,
            "V9": -0.255425,
            "V10": -0.166974,
            "V11": 1.612727,
            "V12": 1.065235,
            "V13": 0.489095,
            "V14": -0.143772,
            "V15": 0.635558,
            "V16": 0.463917,
            "V17": -0.114805,
            "V18": -0.183361,
            "V19": -0.145783,
            "V20": -0.069083,
            "V21": -0.225775,
            "V22": -0.638672,
            "V23": 0.101288,
            "V24": -0.339846,
            "V25": 0.167170,
            "V26": 0.125895,
            "V27": -0.008983,
            "V28": 0.014724,
            "Amount": 2.69,
            "Hour": 1.0  # Time=3600 -> Hour=1
        }
    ]
    
    try:
        response = requests.post(
            f"{base_url}/predict",
            json={"rows": sample_rows},
            timeout=10
        )
        print(f"   Status: {response.status_code}")
        
        if response.status_code != 200:
            print(f"   Error: Expected 200, got {response.status_code}")
            print(f"   Response: {response.text[:200]}")
            return False
        
        data = response.json()
        
        # Validate response structure
        required_fields = ["predictions", "model_info", "threshold"]
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            print(f"   Error: Missing fields: {missing_fields}")
            return False
        
        predictions = data["predictions"]
        print(f"   Predictions returned: {len(predictions)}")
        
        # Validate each prediction
        for i, pred in enumerate(predictions):
            if "probability" not in pred or "label" not in pred:
                print(f"   Error: Prediction {i} missing required fields")
                return False
            
            prob = pred["probability"]
            label = pred["label"]
            
            if not (0.0 <= prob <= 1.0):
                print(f"   Error: Prediction {i} has invalid probability: {prob}")
                return False
            
            if label not in [0, 1]:
                print(f"   Error: Prediction {i} has invalid label: {label}")
                return False
            
            # Check if label matches threshold
            threshold = data["threshold"]
            expected_label = 1 if prob >= threshold else 0
            if label != expected_label:
                print(f"   Warning: Prediction {i} label doesn't match threshold logic")
                print(f"            prob={prob}, threshold={threshold}, label={label}, expected={expected_label}")
        
        print(f"   Threshold: {data['threshold']}")
        print(f"   Model info: {data['model_info']}")
        
        # Test with empty rows (should fail)
        print("\n4. Testing error handling (empty request)...")
        response = requests.post(
            f"{base_url}/predict",
            json={"rows": []},
            timeout=5
        )
        print(f"   Status: {response.status_code} (expected: 400)")
        if response.status_code != 400:
            print(f"   Warning: Expected 400 for empty request, got {response.status_code}")
        
        return True
        
    except Exception as e:
        print(f"   Error: {e}")
        return False


def test_explainability_endpoints(base_url: str) -> bool:
    """Test explainability endpoints."""
    print("\n5. Testing explainability endpoints...")
    
    # Test feature importance endpoint
    print("   Testing /explain/feature_importance...")
    try:
        response = requests.get(f"{base_url}/explain/feature_importance", timeout=5)
        print(f"     Status: {response.status_code}")
        
        if response.status_code != 200:
            print(f"     Error: Expected 200, got {response.status_code}")
            return False
        
        data = response.json()
        
        # Check if feature importance is available
        available = data.get("available", False)
        print(f"     Available: {available}")
        
        if available:
            # Validate structure when available
            required_fields = ["importance_type", "total_features", "top_features", "cumulative_importance"]
            missing_fields = [field for field in required_fields if field not in data]
            if missing_fields:
                print(f"     Error: Missing fields when available: {missing_fields}")
                return False
            
            top_features = data.get("top_features", [])
            print(f"     Top features returned: {len(top_features)}")
            print(f"     Importance type: {data.get('importance_type')}")
            print(f"     Total features: {data.get('total_features')}")
            print(f"     Cumulative importance: {data.get('cumulative_importance'):.4f}")
            
            # Validate top features structure
            for i, item in enumerate(top_features[:3]):  # Check first 3
                if "feature" not in item or "importance" not in item:
                    print(f"     Error: Top feature {i} missing required fields")
                    return False
        else:
            # When not available, should have a message
            if "message" not in data:
                print(f"     Warning: Feature importance not available but no message provided")
        
        # Test with custom top_n parameter
        print("   Testing /explain/feature_importance?top_n=5...")
        response = requests.get(f"{base_url}/explain/feature_importance?top_n=5", timeout=5)
        if response.status_code == 200:
            data = response.json()
            if data.get("available", False):
                top_features = data.get("top_features", [])
                print(f"     Top features with top_n=5: {len(top_features)}")
        
        # Test explainability artifact endpoint
        print("   Testing /explain/artifact...")
        response = requests.get(f"{base_url}/explain/artifact", timeout=5)
        print(f"     Status: {response.status_code}")
        
        if response.status_code != 200:
            print(f"     Error: Expected 200, got {response.status_code}")
            return False
        
        data = response.json()
        
        # Validate artifact response structure
        required_fields = ["generated_at", "run_id", "model_name", "model_type", "available"]
        missing_fields = [field for field in required_fields if field not in data]
        if missing_fields:
            print(f"     Error: Missing fields in artifact response: {missing_fields}")
            return False
        
        available = data.get("available", False)
        print(f"     Artifact available: {available}")
        
        if available:
            artifact_path = data.get("artifact_path")
            if artifact_path:
                print(f"     Artifact path: {artifact_path}")
        
        return True
        
    except Exception as e:
        print(f"     Error: {e}")
        return False


def test_documentation_endpoints(base_url: str) -> bool:
    """Test documentation endpoints."""
    print("\n6. Testing documentation endpoints...")
    
    endpoints = [
        ("/docs", "API documentation"),
        ("/redoc", "Alternative documentation"),
        ("/", "Root endpoint"),
    ]
    
    all_ok = True
    for endpoint, description in endpoints:
        try:
            response = requests.get(f"{base_url}{endpoint}", timeout=5)
            print(f"   {endpoint}: {response.status_code} ({description})")
            if response.status_code != 200:
                print(f"   Warning: {endpoint} returned {response.status_code}")
                all_ok = False
        except Exception as e:
            print(f"   Error accessing {endpoint}: {e}")
            all_ok = False
    
    return all_ok


def main():
    """Main entry point."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Acceptance test for Phase 4 API",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Test default local server
  python check_phase4_api.py
  
  # Test specific server
  python check_phase4_api.py --url http://localhost:8000
  
  # Test with custom timeout
  python check_phase4_api.py --timeout 60
        """
    )
    
    parser.add_argument(
        "--url",
        default="http://localhost:8000",
        help="Base URL of the API server (default: http://localhost:8000)"
    )
    
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Timeout for server startup in seconds (default: 30)"
    )
    
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help="Don't wait for server, assume it's already running"
    )
    
    args = parser.parse_args()
    
    base_url = args.url.rstrip("/")
    
    print("=== Phase 4 API Acceptance Test ===")
    print(f"Testing API at: {base_url}")
    
    # Wait for server if needed
    if not args.no_wait:
        if not wait_for_server(base_url, timeout=args.timeout):
            print("Server not available. Make sure the API is running:")
            print("  python run_phase4.py")
            return 1
    
    # Run tests
    tests = [
        ("Health endpoint", lambda: test_health_endpoint(base_url)),
        ("Model info endpoint", lambda: test_model_info_endpoint(base_url)),
        ("Predict endpoint", lambda: test_predict_endpoint(base_url)),
        ("Explainability endpoints", lambda: test_explainability_endpoints(base_url)),
        ("Documentation endpoints", lambda: test_documentation_endpoints(base_url)),
    ]
    
    passed = 0
    total = len(tests)
    
    for test_name, test_func in tests:
        try:
            if test_func():
                print(f"✓ {test_name}: PASSED")
                passed += 1
            else:
                print(f"✗ {test_name}: FAILED")
        except Exception as e:
            print(f"✗ {test_name}: ERROR - {e}")
    
    print(f"\n=== Test Summary ===")
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print("✓ All tests PASSED!")
        print("\nAPI is ready for use.")
        print(f"Visit {base_url}/docs for interactive API documentation.")
        return 0
    else:
        print("✗ Some tests FAILED")
        print("\nTroubleshooting tips:")
        print("1. Make sure the API server is running: python run_phase4.py")
        print("2. Check if the model artifacts exist in artifacts/phase3/")
        print("3. Verify dependencies are installed: pip install -r requirements-phase4.txt")
        print("4. Check server logs for errors")
        return 1


if __name__ == "__main__":
    sys.exit(main())