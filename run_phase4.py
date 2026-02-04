#!/usr/bin/env python
"""
Thin wrapper to start the FastAPI server for Phase 4 deployment.
"""
import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Start Phase 4 Fraud Detection API server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Start server with default settings
  python run_phase4.py
  
  # Start on specific host and port
  python run_phase4.py --host 127.0.0.1 --port 8080
  
  # Use specific model run directory
  python run_phase4.py --run-dir artifacts/phase3/run_20260203_195510
  
  # Set via environment variable
  set MODEL_RUN_DIR=artifacts/phase3/run_20260203_195510
  python run_phase4.py
        """
    )
    
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Host to bind the server to (default: 0.0.0.0)"
    )
    
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to bind the server to (default: 8000)"
    )
    
    parser.add_argument(
        "--run-dir",
        help="Explicit run directory to load model from. "
             "Overrides MODEL_RUN_DIR environment variable."
    )
    
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development (not recommended for production)"
    )
    
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes (default: 1)"
    )
    
    args = parser.parse_args()
    
    # Set environment variable if run_dir provided
    if args.run_dir:
        os.environ["MODEL_RUN_DIR"] = args.run_dir
        print(f"Using explicit run directory: {args.run_dir}")
    
    # Import uvicorn here to avoid unnecessary dependency if just parsing args
    try:
        import uvicorn
    except ImportError:
        print("Error: uvicorn not installed. Install with: pip install uvicorn")
        print("Or install all Phase 4 dependencies: pip install -r requirements-phase4.txt")
        return 1
    
    # Import the app
    try:
        from src.deployment.api import app
    except ImportError as e:
        print(f"Error importing app: {e}")
        print("Make sure you're in the project root directory")
        return 1
    
    print(f"Starting Fraud Detection API server on {args.host}:{args.port}")
    print(f"Workers: {args.workers}, Reload: {args.reload}")
    print("Press Ctrl+C to stop")
    print()
    
    try:
        uvicorn.run(
            "src.deployment.api:app",
            host=args.host,
            port=args.port,
            reload=args.reload,
            workers=args.workers,
            log_level="info",
        )
    except KeyboardInterrupt:
        print("\nServer stopped by user")
        return 0
    except Exception as e:
        print(f"Error starting server: {e}")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())