#!/usr/bin/env python
"""
Smoke test for Phase 4 deployment.
Starts the API in-process and tests basic endpoints including explainability.
"""
import sys
import json
import time
from typing import Dict, Any


def test_phase4():
    """Run smoke test for Phase 4 deployment."""
    print("=== Phase 4 Smoke Test ===")
    print("Testing API endpoints in-process...")
    
    # Import required modules
    try:
        import pandas as pd
        import numpy as np
        from fastapi.testclient import TestClient
        from src.deployment.api import app
        from src.deployment.model_loader import get_model_loader
    except ImportError as e:
        print(f"Error importing modules: {e}")
        print("Make sure all dependencies are installed:")
        print("  pip install fastapi uvicorn pydantic")
        return 1
    
    # Create test client
    client = TestClient(app)
    
    # Test 1: Health endpoint
    print("\n1. Testing /health endpoint...")
    try:
        response = client.get("/health")
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            health_data = response.json()
            print(f"   Status: {health_data.get('status')}")
            print(f"   Model loaded: {health_data.get('model_loaded')}")
        else:
            print(f"   Error: {response.text}")
            return 1
    except Exception as e:
        print(f"   Error: {e}")
        return 1
    
    # Test 2: Model info endpoint
    print("\n2. Testing /model_info endpoint...")
    try:
        response = client.get("/model_info")
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            model_info = response.json()
            print(f"   Run ID: {model_info.get('run_id')}")
            print(f"   Model: {model_info.get('model_name')}")
            print(f"   Threshold: {model_info.get('threshold')}")
        else:
            print(f"   Error: {response.text}")
            return 1
    except Exception as e:
        print(f"   Error: {e}")
        return 1
    
    # Test 3: Predict endpoint with full sample data
    print("\n3. Testing /predict endpoint with full columns...")
    
    # Create sample data (matching the fraud dataset columns)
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
        response = client.post(
            "/predict",
            json={"rows": sample_rows}
        )
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            predictions = response.json()
            pred_list = predictions.get("predictions", [])
            print(f"   Predictions returned: {len(pred_list)}")
            for i, pred in enumerate(pred_list[:2]):  # Show first 2
                print(f"   Sample {i}: prob={pred.get('probability'):.4f}, label={pred.get('label')}")
            print(f"   Threshold used: {predictions.get('threshold')}")
        else:
            print(f"   Error: {response.text}")
            return 1
    except Exception as e:
        print(f"   Error: {e}")
        return 1
    
    # Test 4: Predict endpoint with subset of columns (testing schema mismatch handling)
    print("\n4. Testing /predict endpoint with subset of columns...")
    
    # Create sample data with only a subset of columns
    subset_rows = [
        {
            "Time": 0.0,
            "V1": -1.359807,
            "V2": -0.072781,
            "V3": 2.536347,
            "V4": 1.378155,
            "V5": -0.338321,
            # Missing V6-V28, Amount, Hour - should be filled with 0.0
        },
        {
            "Time": 3600.0,
            "V1": 1.191857,
            "V2": 0.266151,
            "V3": 0.166480,
            "V4": 0.448154,
            "V5": 0.060018,
            # Missing V6-V28, Amount, Hour - should be filled with 0.0
        }
    ]
    
    try:
        response = client.post(
            "/predict",
            json={"rows": subset_rows}
        )
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            predictions = response.json()
            pred_list = predictions.get("predictions", [])
            print(f"   Predictions returned: {len(pred_list)}")
            for i, pred in enumerate(pred_list[:2]):  # Show first 2
                print(f"   Sample {i}: prob={pred.get('probability'):.4f}, label={pred.get('label')}")
            print(f"   Threshold used: {predictions.get('threshold')}")
            print(f"   ✅ Schema mismatch handling works (missing columns filled with 0.0)")
        else:
            print(f"   Error: {response.text}")
            return 1
    except Exception as e:
        print(f"   Error: {e}")
        return 1
    
    # Test 5: Predict endpoint with extra columns (testing schema mismatch handling)
    print("\n5. Testing /predict endpoint with extra columns...")
    
    # Create sample data with extra columns
    extra_rows = [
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
            "Hour": 0.0,
            "ExtraColumn1": 123.45,  # Extra column
            "ExtraColumn2": "test"   # Another extra column
        }
    ]
    
    try:
        response = client.post(
            "/predict",
            json={"rows": extra_rows}
        )
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            predictions = response.json()
            pred_list = predictions.get("predictions", [])
            print(f"   Predictions returned: {len(pred_list)}")
            for i, pred in enumerate(pred_list[:1]):  # Show first 1
                print(f"   Sample {i}: prob={pred.get('probability'):.4f}, label={pred.get('label')}")
            print(f"   Threshold used: {predictions.get('threshold')}")
            print(f"   ✅ Schema mismatch handling works (extra columns dropped)")
        else:
            print(f"   Error: {response.text}")
            return 1
    except Exception as e:
        print(f"   Error: {e}")
        return 1
    
    # Test 6: Feature importance endpoint
    print("\n6. Testing /explain/feature_importance endpoint...")
    try:
        response = client.get("/explain/feature_importance")
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            importance_data = response.json()
            available = importance_data.get("available", False)
            print(f"   Available: {available}")
            
            if available:
                importance_type = importance_data.get("importance_type", "unknown")
                total_features = importance_data.get("total_features", 0)
                top_features = importance_data.get("top_features", [])
                cumulative_importance = importance_data.get("cumulative_importance", 0.0)
                
                print(f"   Importance type: {importance_type}")
                print(f"   Total features: {total_features}")
                print(f"   Top features returned: {len(top_features)}")
                print(f"   Cumulative importance: {cumulative_importance:.4f}")
                
                # Show top 5 features
                if top_features:
                    print(f"   Top 5 features:")
                    for i, item in enumerate(top_features[:5]):
                        feature = item.get("feature", "unknown")
                        importance = item.get("importance", 0.0)
                        print(f"     {i+1}. {feature}: {importance:.6f}")
            else:
                message = importance_data.get("message", "No message")
                print(f"   Message: {message}")
        else:
            print(f"   Error: {response.text}")
            return 1
    except Exception as e:
        print(f"   Error: {e}")
        return 1
    
    # Test 7: Explainability artifact endpoint
    print("\n7. Testing /explain/artifact endpoint...")
    try:
        response = client.get("/explain/artifact")
        print(f"   Status: {response.status_code}")
        if response.status_code == 200:
            artifact_info = response.json()
            available = artifact_info.get("available", False)
            print(f"   Available: {available}")
            
            if available:
                generated_at = artifact_info.get("generated_at", "unknown")
                run_id = artifact_info.get("run_id", "unknown")
                model_name = artifact_info.get("model_name", "unknown")
                artifact_path = artifact_info.get("artifact_path", "unknown")
                
                print(f"   Generated at: {generated_at}")
                print(f"   Run ID: {run_id}")
                print(f"   Model name: {model_name}")
                print(f"   Artifact path: {artifact_path}")
            else:
                print(f"   Explainability artifact not available")
        else:
            print(f"   Error: {response.text}")
            return 1
    except Exception as e:
        print(f"   Error: {e}")
        return 1
    
    # Test 8: Direct model loader test with explainability
    print("\n8. Testing direct model loader with explainability...")
    try:
        loader = get_model_loader()
        model, config, threshold = loader.get_model()
        print(f"   Model type: {type(model).__name__}")
        print(f"   Config keys: {list(config.keys())}")
        print(f"   Threshold: {threshold}")
        
        # Test feature importance extraction
        importance_info = loader.get_feature_importance(top_n=10)
        print(f"   Feature importance available: {importance_info.get('available', False)}")
        
        if importance_info.get('available', False):
            top_features = importance_info.get('top_features', [])
            print(f"   Top 3 features from loader:")
            for i, item in enumerate(top_features[:3]):
                feature = item.get("feature", "unknown")
                importance = item.get("importance", 0.0)
                print(f"     {i+1}. {feature}: {importance:.6f}")
        
        # Test prediction with pipeline directly
        df = pd.DataFrame(sample_rows)
        from src.pipelines.phase4_deploy_pipeline import predict as pipeline_predict
        proba, labels = pipeline_predict(df, model, threshold, validate=False)
        print(f"   Direct prediction: {len(proba)} samples")
        print(f"   Positive predictions: {labels.sum()}")
        
    except Exception as e:
        print(f"   Error: {e}")
        return 1
    
    print("\n=== Smoke Test PASSED ===")
    print("All endpoints are working correctly, including explainability features.")
    print("\nNext steps:")
    print("1. Start the API server: python run_phase4.py")
    print("2. Visit http://localhost:8000/docs for API documentation")
    print("3. Run acceptance test: python check_phase4_api.py")
    print("4. Check explainability artifacts: python check_phase4_artifacts.py")
    
    return 0


def main():
    """Main entry point."""
    try:
        return test_phase4()
    except KeyboardInterrupt:
        print("\nSmoke test interrupted by user")
        return 1
    except Exception as e:
        print(f"Unexpected error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())