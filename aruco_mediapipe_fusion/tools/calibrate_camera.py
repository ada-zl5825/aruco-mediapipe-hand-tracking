#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Camera Calibration Tool
Standalone tool for camera calibration using a chessboard pattern
"""

import os
import sys
import argparse

# Add parent directory to path to allow imports
parent_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(parent_dir)

from aruco_mediapipe_fusion.utils.camera_calibration import CameraCalibrator

def main():
    """Main entry point for camera calibration tool"""
    parser = argparse.ArgumentParser(description="Camera Calibration Tool")
    parser.add_argument("--camera", type=int, default=0, help="Camera ID (default: 0)")
    parser.add_argument("--chessboard-width", type=int, default=9, help="Number of internal corners width (default: 9)")
    parser.add_argument("--chessboard-height", type=int, default=6, help="Number of internal corners height (default: 6)")
    parser.add_argument("--square-size", type=float, default=0.01693, help="Physical size of chessboard squares in meters (default: 0.025)")
    parser.add_argument("--min-samples", type=int, default=15, help="Minimum number of samples needed (default: 15)")
    parser.add_argument("--output-dir", type=str, default="calibration", help="Output directory (default: 'calibration')")
    parser.add_argument("--output-file", type=str, default=None, help="Output calibration file (default: 'calibration/camera_params.yml')")
    parser.add_argument("--no-test", action="store_true", help="Skip calibration test")
    
    args = parser.parse_args()
    
    print("\n=== Camera Calibration Tool ===")
    print("This tool will guide you through the camera calibration process.\n")
    print("Instructions:")
    print("1. Print a chessboard pattern and attach it to a rigid, flat surface")
    print("2. Make sure the chessboard is well lit and visible to the camera")
    print("3. Hold the chessboard at different angles and distances from the camera")
    print("4. Press SPACE to capture samples when the chessboard is detected (green outline)")
    print("5. Collect at least 15 samples from different angles")
    print("6. Press ESC to complete calibration once enough samples are collected\n")
    
    print(f"Using chessboard with {args.chessboard_width}x{args.chessboard_height} internal corners")
    print(f"Square size: {args.square_size} meters")
    print(f"Output directory: {args.output_dir}")
    print(f"Minimum samples required: {args.min_samples}")
    
    calibrator = CameraCalibrator(
        chessboard_size=(args.chessboard_width, args.chessboard_height),
        square_size=args.square_size,
        output_dir=args.output_dir,
        min_samples=args.min_samples,
        camera_id=args.camera
    )
    
    if calibrator.run_calibration():
        calibrator.save_calibration(args.output_file)
        
        if not args.no_test:
            print("\nTesting calibration results...")
            print("You should see a side-by-side comparison of original and undistorted video.")
            print("Press any key to exit the test.")
            calibrator.test_calibration()
    
    print("\nCalibration process completed.")

if __name__ == "__main__":
    main() 