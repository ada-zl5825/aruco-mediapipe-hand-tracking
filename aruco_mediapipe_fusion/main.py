#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ArUco and MediaPipe Fusion Main Application
Combining ArUco marker detection with MediaPipe skeleton detection
"""

import cv2
import argparse
import numpy as np
import time
import os
import sys
import csv
import pandas as pd

# Import custom modules
from .utils.logger import PerformanceLogger
from .utils.camera_params import CameraParams
from .acquisition.image_acquisition import ImageAcquisition
from .detection.aruco_detector import ArucoDetector
from .detection.skeletal_detector import HandDetector
from .fusion.data_fusion import DataFusion
from .utils.camera_calibration import CameraCalibrator

# Define required CSV header
CSV_HEADER = [
    'frame_num', 'timestamp',
    'mode', 'target_hand_id',
    'aruco_detected', 'aruco_tvec_x', 'aruco_tvec_y', 'aruco_tvec_z',
    'mediapipe_detected', 'mediapipe_wrist_2d_x', 'mediapipe_wrist_2d_y',
    'fused_pos_x', 'fused_pos_y', 'fused_pos_z',
    'gt_pos_x', 'gt_pos_y', 'gt_pos_z'
]

# Function to safely get array element or return NaN
def safe_get(arr, index, default=np.nan):
    try:
        val = arr[index]
        return float(val) if val is not None else default
    except (IndexError, TypeError):
        return default

class ArucoMediapipeApp:
    """
    ArUco and MediaPipe Fusion Main Application Class
    """
    def __init__(self, 
                 source=0,
                 camera_params_file="calibration/camera_params.yml", 
                 marker_length=0.05,
                 aruco_dict_type=cv2.aruco.DICT_5X5_50, 
                 output_dir='output',
                 mode='fusion',
                 output_csv=None,
                 show_display=True,
                 loop_video=False,
                 target_marker_ids=None,
                 ground_truth_file=None):
        """
        Initialize the application
        
        Parameters:
            source: Camera ID (int) or video file path (str)
            camera_params_file: Camera parameter file path
            marker_length: Physical size of ArUco marker (meters)
            aruco_dict_type: ArUco dictionary type
            output_dir: Output directory for logs/recordings
            mode: Processing mode ('aruco', 'mediapipe', 'fusion')
            output_csv: Path to save detailed frame data
            show_display: Whether to show the OpenCV display window
            loop_video: Whether to loop input video file
            target_marker_ids: Dictionary mapping 'left' and 'right' to lists of marker IDs.
            ground_truth_file: Path to CSV file containing ground truth data.
        """
        self.mode = mode
        self.output_csv = output_csv
        self.show_display = show_display
        self.target_marker_ids = target_marker_ids if target_marker_ids else {'left': [0,1,2], 'right': [3,4,5]}
        self.ground_truth_data = None
        self.csv_writer = None
        self.csv_file_handle = None
        self.current_frame_num = 0

        # Load ground truth if provided
        if ground_truth_file and os.path.exists(ground_truth_file):
            try:
                self.ground_truth_data = pd.read_csv(ground_truth_file)
                # Assuming columns 'frame_num', 'gt_pos_x', 'gt_pos_y', 'gt_pos_z' exist
                print(f"Loaded ground truth data from {ground_truth_file}")
            except Exception as e:
                print(f"Warning: Could not load ground truth file {ground_truth_file}: {e}")
                self.ground_truth_data = None

        # Setup CSV logging if path provided
        if self.output_csv:
            try:
                # Ensure output directory exists
                csv_dir = os.path.dirname(self.output_csv)
                if csv_dir:
                    os.makedirs(csv_dir, exist_ok=True)
                self.csv_file_handle = open(self.output_csv, 'w', newline='')
                self.csv_writer = csv.DictWriter(self.csv_file_handle, fieldnames=CSV_HEADER)
                self.csv_writer.writeheader()
                print(f"Logging detailed data to {self.output_csv}")
            except Exception as e:
                print(f"Warning: Could not open CSV file {self.output_csv} for writing: {e}")
                self.csv_writer = None
                if self.csv_file_handle: self.csv_file_handle.close()

        # Performance logger
        self.logger = PerformanceLogger()
        
        # Camera parameters
        self.camera_params = CameraParams(camera_params_file)
        if not self.camera_params.camera_matrix is not None:
             print("ERROR: Camera parameters could not be loaded. Exiting.")
             sys.exit(1)
        
        # Image acquisition - Pass source and loop_video
        self.image_acquisition = ImageAcquisition(source=source, 
                                                  camera_file=camera_params_file,
                                                  loop_video=loop_video)
        self.is_video_file = self.image_acquisition.is_video_file
        
        # Feature enable flags based on mode
        self.enable_aruco = mode in ['aruco', 'fusion']
        self.enable_skeleton = mode in ['mediapipe', 'fusion']
        self.enable_fusion = mode == 'fusion'
        
        # Initialize detectors
        self.aruco_detector = None
        if self.enable_aruco:
            self.aruco_detector = ArucoDetector(
                camera_params=self.camera_params,
                marker_length=marker_length,
                aruco_dict_type=aruco_dict_type
            )
        
        self.skeleton_detector = None
        if self.enable_skeleton:
            # Assuming HandDetector is the correct class name
            self.skeleton_detector = HandDetector() 
        
        # Data fusion
        self.data_fusion = None
        if self.enable_fusion:
            self.data_fusion = DataFusion(
                camera_matrix=self.camera_params.camera_matrix
            )
            
        # Output directory
        self.output_dir = output_dir
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
       # Application state
        self.is_running = False
        self.show_fps = True
        self.enable_recording = False
        self.record_raw = False
        self.record_processed = True
        
        # Real-time display options (used only if self.show_display is True)
        self.display_aruco = self.enable_aruco
        self.display_skeleton = self.enable_skeleton
        self.display_fusion = self.enable_fusion
        
        # Video writers
        self.raw_video_writer = None
        self.processed_video_writer = None
        
        # Frame count and FPS calculation
        self.frame_count = 0
        self.fps = 0
        self.fps_timer = time.time()
    
    def setup_video_writers(self, frame_size, fps=30):
        """
        Set up video writers
        
        Parameters:
            frame_size: Frame dimensions (width, height)
            fps: Frame rate, default is 30
        """
        if self.enable_recording:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            
            if self.record_raw:
                raw_filename = os.path.join(self.output_dir, f"raw_{timestamp}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                self.raw_video_writer = cv2.VideoWriter(raw_filename, fourcc, fps, frame_size)
            
            if self.record_processed:
                processed_filename = os.path.join(self.output_dir, f"processed_{timestamp}.mp4")
                fourcc = cv2.VideoWriter_fourcc(*'mp4v')
                self.processed_video_writer = cv2.VideoWriter(processed_filename, fourcc, fps, frame_size)
    
    def release_video_writers(self):
        """Release video writers"""
        if self.raw_video_writer is not None:
            self.raw_video_writer.release()
            self.raw_video_writer = None
            
        if self.processed_video_writer is not None:
            self.processed_video_writer.release()
            self.processed_video_writer = None
    
    def update_fps(self):
        """Update FPS calculation"""
        self.frame_count += 1
        current_time = time.time()
        elapsed = current_time - self.fps_timer
        
        # Update FPS once per second
        if elapsed >= 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.fps_timer = current_time
    
    def process_frame(self, frame, frame_num, timestamp):
        """
        Process a single frame and log data
        
        Parameters:
            frame: Input image frame
            frame_num: Current frame number
            timestamp: Timestamp of the frame
        
        Returns:
            Processed frame (if display enabled), else None
            Log data dictionary
        """
        if frame is None:
            return None, None
        
        self.current_frame_num = frame_num

        # --- Data Initialization for Logging ---
        log_data = {h: np.nan for h in CSV_HEADER}
        log_data['frame_num'] = frame_num
        log_data['timestamp'] = timestamp
        log_data['mode'] = self.mode
        log_data['target_hand_id'] = 'unknown' 

        original_frame = frame.copy()
        processed_frame = frame.copy() if self.show_display else None

        aruco_result = None
        skeleton_result = None
        left_aruco_tvec = None
        right_aruco_tvec = None
        left_mp_wrist_2d = None
        right_mp_wrist_2d = None
        left_fused_pos = None
        right_fused_pos = None

        # --- ArUco Detection ---
        if self.enable_aruco and self.aruco_detector:
            self.logger.start_timer("aruco_full")
            aruco_result = self.aruco_detector.detect(frame)
            aruco_time = self.logger.end_timer("aruco_full")

            log_data['aruco_detected'] = False # Reset detection flag for this frame
            left_aruco_tvec = None # Ensure reset for each frame
            right_aruco_tvec = None # Ensure reset for each frame

            if aruco_result is not None and aruco_result.get('ids') is not None:
                # Find the first detected marker for left and right hands
                for i, marker_id_array in enumerate(aruco_result['ids']):
                    marker_id = marker_id_array[0]
                    tvec = aruco_result['poses'][i]['tvec']
                    
                    # Check for left hand marker if not already found
                    if left_aruco_tvec is None and marker_id in self.target_marker_ids.get('left', []):
                        left_aruco_tvec = tvec
                    
                    # Check for right hand marker if not already found
                    elif right_aruco_tvec is None and marker_id in self.target_marker_ids.get('right', []):
                        right_aruco_tvec = tvec

                    # Optimization: if both found, stop searching
                    if left_aruco_tvec is not None and right_aruco_tvec is not None:
                        break 

                # Update log data based on findings (prioritize left)
                if left_aruco_tvec is not None:
                    log_data['aruco_detected'] = True
                    log_data['target_hand_id'] = 'left'
                    log_data['aruco_tvec_x'] = safe_get(left_aruco_tvec, 0)
                    log_data['aruco_tvec_y'] = safe_get(left_aruco_tvec, 1)
                    log_data['aruco_tvec_z'] = safe_get(left_aruco_tvec, 2)
                elif right_aruco_tvec is not None:
                    log_data['aruco_detected'] = True
                    log_data['target_hand_id'] = 'right'
                    log_data['aruco_tvec_x'] = safe_get(right_aruco_tvec, 0)
                    log_data['aruco_tvec_y'] = safe_get(right_aruco_tvec, 1)
                    log_data['aruco_tvec_z'] = safe_get(right_aruco_tvec, 2)
                # else: aruco_detected remains False, target_hand_id remains unknown, tvecs remain NaN

            if self.show_display and self.display_aruco and aruco_result is not None:
                # Draw all detected markers, not just the first ones found for hands
                processed_frame = self.aruco_detector.draw_markers(processed_frame, aruco_result)
        
        # --- Skeleton Detection ---
        if self.enable_skeleton and self.skeleton_detector:
            self.logger.start_timer("skeleton_full")
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame_rgb.flags.writeable = False 
            skeleton_result = self.skeleton_detector.detect(frame_rgb)
            frame_rgb.flags.writeable = True
            skeleton_time = self.logger.end_timer("skeleton_full")

            log_data['mediapipe_detected'] = False
            if skeleton_result is not None and skeleton_result.get('multi_hand_landmarks'):
                hands_data = self.skeleton_detector.get_hand_keypoints(skeleton_result)
                frame_height, frame_width = frame.shape[:2]
                
                for hand_data in hands_data:
                    label = hand_data['label']
                    landmarks = hand_data['landmarks']
                    corrected_label = "right" if label.lower() == "left" else "left"

                    if landmarks and len(landmarks) > 0:
                        wrist = landmarks[0]
                        wrist_pos_2d = np.array([wrist['x'] * frame_width, wrist['y'] * frame_height])
                        
                        if corrected_label == 'left':
                            left_mp_wrist_2d = wrist_pos_2d
                            log_data['mediapipe_detected'] = True
                            if log_data['target_hand_id'] == 'unknown' or self.mode == 'mediapipe': 
                                log_data['target_hand_id'] = 'left'
                                log_data['mediapipe_wrist_2d_x'] = safe_get(wrist_pos_2d, 0)
                                log_data['mediapipe_wrist_2d_y'] = safe_get(wrist_pos_2d, 1)

                        elif corrected_label == 'right':
                            right_mp_wrist_2d = wrist_pos_2d
                            log_data['mediapipe_detected'] = True
                            if log_data['target_hand_id'] == 'unknown' or self.mode == 'mediapipe':
                                log_data['target_hand_id'] = 'right'
                                if np.isnan(log_data['mediapipe_wrist_2d_x']):
                                    log_data['mediapipe_wrist_2d_x'] = safe_get(wrist_pos_2d, 0)
                                    log_data['mediapipe_wrist_2d_y'] = safe_get(wrist_pos_2d, 1)
            
            if self.show_display and self.display_skeleton and skeleton_result is not None:
                 processed_frame = self.skeleton_detector.draw_landmarks(processed_frame, skeleton_result)
        
        # --- Data Fusion ---
        if self.enable_fusion and self.data_fusion:
            self.logger.start_timer("fusion_full")
            
            _, _ = self.data_fusion.fuse_data('left', left_aruco_tvec, left_mp_wrist_2d, timestamp)
            left_fused_pos = self.data_fusion.get_fused_position('left') 

            _, _ = self.data_fusion.fuse_data('right', right_aruco_tvec, right_mp_wrist_2d, timestamp)
            right_fused_pos = self.data_fusion.get_fused_position('right')
            
            fusion_time = self.logger.end_timer("fusion_full")

            if log_data['target_hand_id'] == 'left' and left_fused_pos is not None:
                log_data['fused_pos_x'] = safe_get(left_fused_pos, 0)
                log_data['fused_pos_y'] = safe_get(left_fused_pos, 1)
                log_data['fused_pos_z'] = safe_get(left_fused_pos, 2)
            elif log_data['target_hand_id'] == 'right' and right_fused_pos is not None:
                 log_data['fused_pos_x'] = safe_get(right_fused_pos, 0)
                 log_data['fused_pos_y'] = safe_get(right_fused_pos, 1)
                 log_data['fused_pos_z'] = safe_get(right_fused_pos, 2)
            
            if self.show_display and self.display_fusion:
                fusion_visualization = self.data_fusion.visualize_fusion(processed_frame)
                if fusion_visualization is not None:
                    processed_frame = fusion_visualization
            
            if self.show_display:
                stats = self.data_fusion.get_fusion_stats()
                if stats:
                    left_status = "Tracked" if stats['left_hand']['tracked'] else "Not tracked"
                    right_status = "Tracked" if stats['right_hand']['tracked'] else "Not tracked"
                    left_conf = stats['left_hand']['confidence']
                    right_conf = stats['right_hand']['confidence']
                    status_text = f"L:{left_status}({left_conf:.1f}) R:{right_status}({right_conf:.1f})"
                    cv2.putText(processed_frame, status_text, (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        # --- Final Logging Steps --- 
        gt_x, gt_y, gt_z = np.nan, np.nan, np.nan
        if self.ground_truth_data is not None:
            gt_row = self.ground_truth_data[self.ground_truth_data['frame_num'] == frame_num]
            if not gt_row.empty:
                gt_x = gt_row['gt_pos_x'].iloc[0]
                gt_y = gt_row['gt_pos_y'].iloc[0]
                gt_z = gt_row['gt_pos_z'].iloc[0]
        log_data['gt_pos_x'] = gt_x
        log_data['gt_pos_y'] = gt_y
        log_data['gt_pos_z'] = gt_z

        if self.csv_writer:
            try:
                cleaned_log_data = {k: (v if isinstance(v, (str, bool, int)) or np.isnan(v) else float(v)) 
                                    for k, v in log_data.items()}                    
                self.csv_writer.writerow(cleaned_log_data)
            except Exception as e:
                print(f"Error writing row {frame_num} to CSV: {e} Data: {log_data}")

        if self.show_display:
            if self.show_fps:
                cv2.putText(processed_frame, f"FPS: {self.fps:.1f} Frame: {frame_num}", (10, 70),
                          cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            if self.enable_recording:
                if self.record_raw and self.raw_video_writer is not None:
                    self.raw_video_writer.write(original_frame)
                if self.record_processed and self.processed_video_writer is not None:
                    self.processed_video_writer.write(processed_frame)
            
            return processed_frame, log_data
        else:
            if self.enable_recording and self.record_raw and self.raw_video_writer is not None:
                 self.raw_video_writer.write(original_frame)
            return None, log_data
    
    def run(self):
        """Run the main application loop or video processing"""
        print(f"Starting application in {self.mode} mode...")
        if self.is_video_file: print(f"Processing input file: {self.image_acquisition.source}")
        else: print(f"Using camera source: {self.image_acquisition.source}")

        start_success = self.image_acquisition.start()
        if not start_success:
            print("Failed to start image acquisition.")
            self.stop()
            return

        frame, timestamp = self.image_acquisition.get_frame(timeout=5.0) 
        if frame is None:
            print("Could not get initial frame from source.")
            self.stop()
            return
        frame_size = (frame.shape[1], frame.shape[0])
        if self.enable_recording:
             record_fps = self.image_acquisition.video_fps if self.is_video_file and self.image_acquisition.video_fps > 0 else 30
             self.setup_video_writers(frame_size, fps=record_fps)

        self.is_running = True
        frame_num = 0
        start_time = time.time()

        try:
            while self.is_running:
                if frame_num > 0:
                    if self.is_video_file:
                        frame, timestamp = self.image_acquisition.get_frame()
                    else:
                        frame, timestamp = self.image_acquisition.get_frame(timeout=1.0)
                
                if frame is None:
                    if self.is_video_file:
                        print("Finished processing video file.")
                    else:
                        print("Camera feed stopped or timed out.")
                    self.is_running = False
                    break 

                self.logger.start_timer("frame_processing")
                frame_num += 1
                
                processed_frame, log_data = self.process_frame(frame, frame_num, timestamp)
                
                self.logger.end_timer("frame_processing")

                # Update FPS calculation
                self.update_fps()

                # Display (if enabled)
                if self.show_display and processed_frame is not None:
                    cv2.imshow("ArUco MediaPipe Fusion", processed_frame)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == 27:
                        self.is_running = False
                        print("ESC pressed, exiting...")
                        break
                    elif key == 32:
                        if not self.is_video_file: 
                            print("Paused - press space to continue")
                            while True:
                                pause_key = cv2.waitKey(0) & 0xFF
                                if pause_key == 32: print("Resuming..."); break
                                if pause_key == 27: self.is_running = False; print("Exiting..."); break
                            if not self.is_running: break 

                if self.is_video_file and frame_num % 100 == 0:
                    total_frames = self.image_acquisition.video_frame_count
                    elapsed_time = time.time() - start_time
                    est_fps = frame_num / elapsed_time if elapsed_time > 0 else 0
                    if total_frames > 0:
                        progress = (frame_num / total_frames) * 100
                        print(f"Processed frame {frame_num}/{total_frames} ({progress:.1f}%) - {est_fps:.1f} FPS")
                    else:
                        print(f"Processed frame {frame_num} - {est_fps:.1f} FPS")
        
        except KeyboardInterrupt:
            print("Keyboard interrupt detected, stopping...")
            self.is_running = False
        except Exception as e:
            print(f"Error in main loop: {e}")
            import traceback
            traceback.print_exc()
            self.is_running = False
        
        finally:
            self.stop()
    
    def stop(self):
        """Stop the application and clean up resources"""
        if not self.is_running and self.csv_file_handle is None:
             return
        
        print("Stopping application...")
        self.is_running = False
        
        if hasattr(self, 'image_acquisition'):
            self.image_acquisition.stop()
        
        self.release_video_writers()
        
        if self.show_display:
            cv2.destroyAllWindows()

        if self.csv_file_handle:
            try:
                self.csv_file_handle.close()
                print(f"Closed CSV file: {self.output_csv}")
                self.csv_file_handle = None
                self.csv_writer = None
            except Exception as e:
                print(f"Error closing CSV file: {e}")

        if hasattr(self, 'logger'):
            self.logger.log_metrics()
        
        print("Application stopped")

def parse_marker_ids(id_string):
    """Parses comma-separated marker IDs into a list of ints."""
    if not id_string: return []
    try:
        return [int(x.strip()) for x in id_string.split(',')]
    except ValueError:
        print(f"Warning: Invalid marker ID format: '{id_string}'. Using default.")
        return []

def main():
    """Main entry point with enhanced argument parsing"""
    parser = argparse.ArgumentParser(description="ArUco and MediaPipe Fusion Application - Offline/Live Processing")
    
    # --- Input/Output Arguments ---
    parser.add_argument("--input", type=str, default="0", 
                        help="Input source: Camera ID (e.g., 0) or path to video file (e.g., input.mp4)")
    parser.add_argument("--output-dir", type=str, default="output", 
                        help="Directory for general outputs (logs, recorded videos)")
    parser.add_argument("--output-csv", type=str, default=None, 
                        help="Path to save detailed frame-by-frame data CSV file (e.g., results/run1.csv)")
    parser.add_argument("--ground-truth", type=str, default=None,
                        help="Path to ground truth CSV file (requires columns 'frame_num', 'gt_pos_x', 'gt_pos_y', 'gt_pos_z')")

    # --- Configuration Arguments ---
    parser.add_argument("--mode", type=str, default="fusion", choices=['aruco', 'mediapipe', 'fusion'],
                        help="Processing mode: 'aruco' only, 'mediapipe' only, or 'fusion' (default: fusion)")
    parser.add_argument("--camera-params", type=str, default="calibration/camera_params.yml", 
                        help="Path to camera calibration YAML file (required)")
    parser.add_argument("--marker-length", type=float, default=0.05, 
                        help="Physical size of ArUco marker in meters (default: 0.05)")
    parser.add_argument("--aruco-dict", type=str, default="DICT_5X5_50", 
                        help="ArUco dictionary name (e.g., DICT_5X5_50, DICT_4X4_100) (default: DICT_5X5_50)")
    parser.add_argument("--left-marker-ids", type=str, default="0,1,2", 
                        help="Comma-separated ArUco marker IDs for the left hand (e.g., '0,1,2')")
    parser.add_argument("--right-marker-ids", type=str, default="3,4,5", 
                        help="Comma-separated ArUco marker IDs for the right hand (e.g., '3,4,5')")

    # --- Processing/Display Arguments ---
    parser.add_argument("--no-display", action="store_true", 
                        help="Disable the OpenCV display window (runs faster for batch processing)")
    parser.add_argument("--loop", action="store_true", 
                        help="Loop the input video file when it ends")
    parser.add_argument("--record-processed", action="store_true", 
                        help="Record the processed output video (display window content)")
    parser.add_argument("--record-raw", action="store_true", 
                        help="Record the raw input video")

    # --- Calibration Arguments (Run separately) ---
    parser.add_argument("--calibrate", action="store_true", 
                        help="Run camera calibration process instead of main application")
    parser.add_argument("--calibration-dir", type=str, default="calibration", help="Calibration output directory (default: 'calibration')")
    parser.add_argument("--chessboard-width", type=int, default=9, help="Chessboard width for calibration (default: 9)")
    parser.add_argument("--chessboard-height", type=int, default=6, help="Chessboard height for calibration (default: 6)")
    parser.add_argument("--square-size", type=float, default=0.01693, help="Physical size of chessboard squares in meters (default: 0.025)")

    args = parser.parse_args()

    if args.calibrate:
        try:
            camera_id_calib = int(args.input)
        except ValueError:
            print("Error: Calibration requires a camera ID as input (e.g., --input 0)")
            return

        print("Starting camera calibration process...")
        calibrator = CameraCalibrator(
            chessboard_size=(args.chessboard_width, args.chessboard_height),
            square_size=args.square_size,
            output_dir=args.calibration_dir,
            camera_id=camera_id_calib
        )
        
        if calibrator.run_calibration():
            calibration_file = os.path.join(args.calibration_dir, "camera_params.yml")
            calibrator.save_calibration(calibration_file)
            print(f"Calibration saved to {calibration_file}")
            
            args.camera_params = calibration_file
            
            calibrator.test_calibration(duration=5)
            print("Calibration completed.")
        else:
            print("Calibration failed or was canceled.")
        return

    input_source = args.input
    try:
        input_source = int(args.input)
    except ValueError:
        if not os.path.exists(args.input):
            print(f"Error: Input video file not found: {args.input}")
            return
        print(f"Using video file input: {args.input}")

    try:
        aruco_dict_type = getattr(cv2.aruco, args.aruco_dict)
    except AttributeError:
        print(f"Error: Invalid ArUco dictionary name: {args.aruco_dict}. Using DICT_5X5_50.")
        aruco_dict_type = cv2.aruco.DICT_5X5_50

    target_marker_ids = {
        'left': parse_marker_ids(args.left_marker_ids),
        'right': parse_marker_ids(args.right_marker_ids)
    }
    if not target_marker_ids['left'] and not target_marker_ids['right']:
        print("Warning: No valid target marker IDs specified for left or right hand. ArUco detection might not yield results.")

    if not args.camera_params or not os.path.exists(args.camera_params):
        print(f"Error: Camera parameters file not found or not specified: {args.camera_params}")
        print("Please run calibration first using --calibrate or provide a valid --camera-params file.")
        return

    app = ArucoMediapipeApp(
        source=input_source,
        camera_params_file=args.camera_params,
        marker_length=args.marker_length,
        aruco_dict_type=aruco_dict_type,
        output_dir=args.output_dir,
        mode=args.mode,
        output_csv=args.output_csv,
        show_display=not args.no_display,
        loop_video=args.loop,
        target_marker_ids=target_marker_ids,
        ground_truth_file=args.ground_truth
    )
    
    app.enable_recording = args.record_processed or args.record_raw
    app.record_processed = args.record_processed
    app.record_raw = args.record_raw
    
    app.run()

if __name__ == "__main__":
    main() 