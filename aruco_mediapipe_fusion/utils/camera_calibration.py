#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Camera Calibration Module
Provides functionality to calibrate camera using a chessboard pattern
"""

import cv2
import numpy as np
import os
import time
from pathlib import Path

class CameraCalibrator:
    """
    Camera Calibrator Class
    Used to calibrate the camera and generate calibration parameters
    """
    def __init__(self, chessboard_size=(9, 6), square_size=0.025, output_dir='calibration',
                 min_samples=15, camera_id=0):
        """
        Initialize camera calibrator
        
        Parameters:
            chessboard_size: Size of the chessboard pattern (width, height in internal corners)
            square_size: Physical size of the squares in meters
            output_dir: Directory where calibration images and parameters will be saved
            min_samples: Minimum number of good samples required for calibration
            camera_id: Camera ID or index to use
        """
        self.chessboard_size = chessboard_size
        self.square_size = square_size
        self.output_dir = output_dir
        self.min_samples = min_samples
        self.camera_id = camera_id
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Prepare object points (3D points in real world space)
        self.objp = np.zeros((chessboard_size[0] * chessboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size  # Scale to actual size
        
        # Arrays to store object points and image points
        self.objpoints = []  # 3D points in real world space
        self.imgpoints = []  # 2D points in image plane
        
        # Calibration results
        self.camera_matrix = None
        self.dist_coeffs = None
        self.rvecs = None
        self.tvecs = None
        self.calibration_error = None
        
        # Capture setup
        self.cap = None
        self.frame_size = None
    
    def start_camera(self):
        """
        Start the camera for calibration
        
        Returns:
            True if camera started successfully, False otherwise
        """
        try:
            self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW)
            if not self.cap.isOpened():
                print(f"Failed to open camera {self.camera_id}")
                return False
            
            # Get frame size
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to capture frame")
                return False
            
            self.frame_size = (frame.shape[1], frame.shape[0])
            print(f"Camera started with resolution: {self.frame_size[0]}x{self.frame_size[1]}")
            return True
        except Exception as e:
            print(f"Error starting camera: {e}")
            return False
    
    def stop_camera(self):
        """
        Stop the camera
        """
        if self.cap is not None:
            self.cap.release()
            self.cap = None
    
    def find_chessboard(self, frame):
        """
        Find chessboard corners in the frame
        
        Parameters:
            frame: Input image frame
        
        Returns:
            (ret, corners) where ret is True if corners were found
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        ret, corners = cv2.findChessboardCorners(
            gray, self.chessboard_size, 
            flags=cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE
        )
        
        if ret:
            # Refine corner positions
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
            corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
        
        return ret, corners
    
    def draw_chessboard(self, frame, corners):
        """
        Draw detected chessboard corners on the frame
        
        Parameters:
            frame: Input image frame
            corners: Detected chessboard corners
        
        Returns:
            Frame with drawn corners
        """
        return cv2.drawChessboardCorners(frame.copy(), self.chessboard_size, corners, True)
    
    def run_calibration(self):
        """
        Run interactive camera calibration process
        
        Returns:
            True if calibration was successful, False otherwise
        """
        if not self.start_camera():
            return False
        
        print("Starting camera calibration...")
        print(f"Using chessboard with {self.chessboard_size[0]}x{self.chessboard_size[1]} corners")
        print(f"Minimum samples required: {self.min_samples}")
        print("Instructions:")
        print("  - Hold chessboard in front of camera at different angles")
        print("  - Press SPACE to capture a sample when the chessboard is detected (green)")
        print("  - Press ESC to complete calibration")
        print("  - Press Q to quit without calibrating")
        
        try:
            sample_count = 0
            delay_counter = 0
            last_sample_time = 0
            min_sample_interval = 1.0  # Minimum time between samples in seconds
            
            while True:
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to capture frame")
                    break
                
                display_frame = frame.copy()
                
                # Draw sample count
                cv2.putText(display_frame, f"Samples: {sample_count}/{self.min_samples}", (10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                # Try to find chessboard
                found, corners = self.find_chessboard(frame)
                
                # If chessboard found, draw it
                if found:
                    display_frame = self.draw_chessboard(display_frame, corners)
                    cv2.putText(display_frame, "CHESSBOARD DETECTED - Press SPACE to capture", 
                              (10, display_frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(display_frame, "NO CHESSBOARD DETECTED", 
                              (10, display_frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 
                              0.7, (0, 0, 255), 2)
                
                cv2.imshow("Camera Calibration", display_frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                # ESC key to complete calibration
                if key == 27:
                    if sample_count >= self.min_samples:
                        print(f"\nCompleted with {sample_count} samples.")
                        break
                    else:
                        print(f"\nNeed at least {self.min_samples} samples. Current: {sample_count}")
                
                # Q key to quit without calibrating
                elif key == ord('q'):
                    print("\nCalibration canceled.")
                    self.stop_camera()
                    cv2.destroyAllWindows()
                    return False
                
                # SPACE key to capture sample
                elif key == 32 and found and (time.time() - last_sample_time > min_sample_interval):
                    self.objpoints.append(self.objp)
                    self.imgpoints.append(corners)
                    
                    # Save calibration image
                    img_file = os.path.join(self.output_dir, f"calib_{sample_count:02d}.jpg")
                    cv2.imwrite(img_file, frame)
                    
                    sample_count += 1
                    last_sample_time = time.time()
                    print(f"Sample {sample_count} captured")
                    
                    if sample_count >= self.min_samples:
                        cv2.putText(display_frame, "Minimum samples reached - Press ESC to calibrate", 
                                  (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        cv2.imshow("Camera Calibration", display_frame)
                        cv2.waitKey(1)
            
            # Perform calibration
            if sample_count >= self.min_samples:
                print("\nPerforming calibration calculations...")
                ret, self.camera_matrix, self.dist_coeffs, self.rvecs, self.tvecs = cv2.calibrateCamera(
                    self.objpoints, self.imgpoints, self.frame_size, None, None
                )
                
                if ret:
                    # Calculate reprojection error
                    total_error = 0
                    for i in range(len(self.objpoints)):
                        imgpoints2, _ = cv2.projectPoints(self.objpoints[i], self.rvecs[i], self.tvecs[i], 
                                                      self.camera_matrix, self.dist_coeffs)
                        error = cv2.norm(self.imgpoints[i], imgpoints2, cv2.NORM_L2) / len(imgpoints2)
                        total_error += error
                    
                    self.calibration_error = total_error / len(self.objpoints)
                    print(f"Calibration complete! Reprojection error: {self.calibration_error}")
                    return True
                else:
                    print("Calibration failed!")
                    return False
            else:
                print("Not enough samples collected.")
                return False
        
        except Exception as e:
            print(f"Error during calibration: {e}")
            return False
        
        finally:
            self.stop_camera()
            cv2.destroyAllWindows()
    
    def save_calibration(self, output_file=None):
        """
        Save calibration parameters to file
        
        Parameters:
            output_file: Path to save calibration parameters, if None use default path
        
        Returns:
            True if saved successfully, False otherwise
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            print("No calibration data to save.")
            return False
        
        if output_file is None:
            output_file = os.path.join(self.output_dir, "camera_params.yml")
        
        try:
            fs = cv2.FileStorage(output_file, cv2.FILE_STORAGE_WRITE)
            fs.write("camera_matrix", self.camera_matrix)
            fs.write("distortion_coefficients", self.dist_coeffs)
            fs.write("frame_width", self.frame_size[0])
            fs.write("frame_height", self.frame_size[1])
            fs.write("calibration_error", self.calibration_error)
            fs.release()
            
            print(f"Calibration parameters saved to {output_file}")
            return True
        except Exception as e:
            print(f"Failed to save calibration parameters: {e}")
            return False
    
    def test_calibration(self, duration=10):
        """
        Test calibration results by showing undistorted camera feed
        
        Parameters:
            duration: Duration of the test in seconds
        
        Returns:
            True if test ran successfully, False otherwise
        """
        if self.camera_matrix is None or self.dist_coeffs is None:
            print("No calibration data to test.")
            return False
        
        if not self.start_camera():
            return False
        
        print("Testing camera calibration...")
        print("Press any key to exit")
        
        try:
            start_time = time.time()
            
            while (time.time() - start_time < duration):
                ret, frame = self.cap.read()
                if not ret:
                    print("Failed to capture frame")
                    break
                
                # Undistort frame
                undistorted = cv2.undistort(frame, self.camera_matrix, self.dist_coeffs)
                
                # Create a side-by-side comparison
                h, w = frame.shape[:2]
                combined = np.zeros((h, w*2, 3), dtype=np.uint8)
                combined[:, :w] = frame
                combined[:, w:] = undistorted
                
                # Add labels
                cv2.putText(combined, "Original", (10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(combined, "Undistorted", (w + 10, 30),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                
                cv2.imshow("Calibration Test", combined)
                if cv2.waitKey(1) & 0xFF != 255:
                    break
            
            return True
        
        except Exception as e:
            print(f"Error during calibration test: {e}")
            return False
        
        finally:
            self.stop_camera()
            cv2.destroyAllWindows()


def main():
    """
    Main function for camera calibration
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="Camera Calibration Tool")
    parser.add_argument("--camera", type=int, default=0, help="Camera ID (default: 0)")
    parser.add_argument("--chessboard-width", type=int, default=9, help="Number of internal corners width (default: 9)")
    parser.add_argument("--chessboard-height", type=int, default=6, help="Number of internal corners height (default: 6)")
    parser.add_argument("--square-size", type=float, default=0.025, help="Physical size of chessboard squares in meters (default: 0.025)")
    parser.add_argument("--min-samples", type=int, default=15, help="Minimum number of samples needed (default: 15)")
    parser.add_argument("--output-dir", type=str, default="calibration", help="Output directory (default: 'calibration')")
    parser.add_argument("--output-file", type=str, default=None, help="Output calibration file (default: 'calibration/camera_params.yml')")
    parser.add_argument("--no-test", action="store_true", help="Skip calibration test")
    
    args = parser.parse_args()
    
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
            calibrator.test_calibration()
    
    print("Calibration process completed.")

if __name__ == "__main__":
    main() 