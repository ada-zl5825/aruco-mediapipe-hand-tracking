#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
data_fusion.py
Final improved version: 
Fuses ArUco (3D) + MediaPipe Pose/Hands (2D) to get continuous 3D wrist tracking.
"""

import cv2
import numpy as np
import time

# Import custom modules
from ..utils.logger import PerformanceLogger
from ..utils.kalman_filter_3d import KalmanFilter3D

class DataFusion:
    """
    DataFusion:
    - Maintains a 3D Kalman Filter for wrist tracking [x, y, z, vx, vy, vz]
    - ArUco: direct 3D measurement update
    - MediaPipe: 2D measurement update (via projection residual)
    - Output: stable 3D wrist position in camera coords
    """
    def __init__(self, 
                 dt=0.033,
                 process_noise=1e-2,
                 measurement_noise_3d=1e-1,
                 measurement_noise_2d=1e-1,
                 camera_matrix=None):
        """
        Initialize the data fusion module
        
        Parameters:
            dt: time step for Kalman filter
            process_noise: Q scale
            measurement_noise_3d: R_3d scale for 3D measurements
            measurement_noise_2d: R_2d scale for 2D measurements
            camera_matrix: 3x3 camera intrinsics for 2D projection, e.g. from calibration
        """
        # create two independent Kalman filters, one for left hand, one for right hand
        self.kf_left = KalmanFilter3D(
            dt=dt,
            process_noise=process_noise,
            measurement_noise_3d=measurement_noise_3d,
            measurement_noise_2d=measurement_noise_2d,
        )
        
        self.kf_right = KalmanFilter3D(
            dt=dt,
            process_noise=process_noise,
            measurement_noise_3d=measurement_noise_3d,
            measurement_noise_2d=measurement_noise_2d,
        )
        
        self.camera_matrix = camera_matrix
        self.last_result = None
        
        self.last_aruco_time = 0
        self.last_mediapipe_time = 0
        self.last_wrist_position = None
        self.last_wrist_velocity = None
        
        # Track both left and right hands
        self.left_hand_state = {
            'position': None,
            'velocity': None,
            'last_aruco_update': 0,
            'last_mediapipe_update': 0
        }
        
        self.right_hand_state = {
            'position': None,
            'velocity': None,
            'last_aruco_update': 0,
            'last_mediapipe_update': 0
        }
        
        # Performance logging
        self.logger = PerformanceLogger()
        
    def project_3d_to_2d(self, points_3d):
        """
        Project 3D points to 2D image coordinates using camera matrix
        
        Parameters:
            points_3d: Nx3 array of 3D points
            
        Returns:
            points_2d: Nx2 array of 2D points
        """
        if self.camera_matrix is None:
            raise ValueError("Camera matrix not provided")
            
        # Ensure points are in the right shape
        points_3d = np.array(points_3d).reshape(-1, 3)
        
        # Project 3D -> 2D using camera intrinsics
        points_2d = []
        for point in points_3d:
            # Apply projection: [u, v, 1]^T = K * [X, Y, Z]^T
            p = np.dot(self.camera_matrix, point)
            # Normalize by Z coordinate
            p = p / p[2]
            points_2d.append(p[:2])
            
        return np.array(points_2d)
        
    def update_with_aruco(self, hand_id, position_3d, timestamp=None):
        """
        Update the Kalman filter with ArUco 3D measurements
        
        Parameters:
            hand_id: 'left' or 'right' to identify which hand
            position_3d: 3D position [x,y,z] from ArUco marker
            timestamp: time of measurement (default: current time)
        """
        if timestamp is None:
            timestamp = time.time()
            
        hand_state = self.left_hand_state if hand_id == 'left' else self.right_hand_state
        kf = self.kf_left if hand_id == 'left' else self.kf_right
        
        # Initialize Kalman filter state if this is the first measurement
        if hand_state['position'] is None:
            kf.set_state(position_3d)
            hand_state['position'] = position_3d
            hand_state['velocity'] = np.zeros(3)
        else:
            # Direct 3D measurement update
            kf.update_3d(position_3d)
            
            # Get the updated state
            state = kf.get_state()
            hand_state['position'] = state[:3]
            hand_state['velocity'] = state[3:6]
        
        # Update timing information
        hand_state['last_aruco_update'] = timestamp
        self.logger.log_event(f"aruco_update_{hand_id}")
        
        return hand_state['position'], hand_state['velocity']
    
    def update_with_mediapipe(self, hand_id, position_2d, timestamp=None):
        """
        Update the Kalman filter with MediaPipe 2D measurements
        
        Parameters:
            hand_id: 'left' or 'right' to identify which hand
            position_2d: 2D position [x,y] in image coordinates from MediaPipe
            timestamp: time of measurement (default: current time)
        """
        if timestamp is None:
            timestamp = time.time()
            
        hand_state = self.left_hand_state if hand_id == 'left' else self.right_hand_state
        kf = self.kf_left if hand_id == 'left' else self.kf_right
        
        # We need a prior state estimate for 2D updates
        if hand_state['position'] is None:
            # Cannot use 2D measurements alone to initialize
            return None, None
        
        # Update with 2D measurement using projection
        if self.camera_matrix is not None:
            kf.update_2d_with_projection(position_2d, self.camera_matrix)
        else:
            print("Warning: Cannot update with 2D measurements without camera matrix")
            return hand_state['position'], hand_state['velocity']
        
        # Get the updated state
        state = kf.get_state()
        hand_state['position'] = state[:3]
        hand_state['velocity'] = state[3:6]
        
        # Update timing information
        hand_state['last_mediapipe_update'] = timestamp
        self.logger.log_event(f"mediapipe_update_{hand_id}")
        
        return hand_state['position'], hand_state['velocity']
    
    def predict(self, hand_id, timestamp=None):
        """
        Run the Kalman filter prediction step
        
        Parameters:
            hand_id: 'left' or 'right' to identify which hand
            timestamp: current time (default: current time)
            
        Returns:
            predicted_position: 3D predicted position
        """
        if timestamp is None:
            timestamp = time.time()
            
        hand_state = self.left_hand_state if hand_id == 'left' else self.right_hand_state
        kf = self.kf_left if hand_id == 'left' else self.kf_right
        
        # Can't predict without initialization
        if hand_state['position'] is None:
            return None, None
        
        # Run prediction step
        kf.predict()
        
        # Get the predicted state
        state = kf.get_state()
        hand_state['position'] = state[:3]
        hand_state['velocity'] = state[3:6]
        
        self.logger.log_event(f"predict_{hand_id}")
        
        return hand_state['position'], hand_state['velocity']
    
    def fuse_data(self, hand_id, aruco_position=None, mediapipe_position=None, timestamp=None):
        """
        Fuse ArUco and MediaPipe data for robust hand tracking
        
        Parameters:
            hand_id: 'left' or 'right' to identify which hand
            aruco_position: 3D position from ArUco (or None if not available)
            mediapipe_position: 2D position from MediaPipe (or None if not available)
            timestamp: current time (default: current time)
            
        Returns:
            fused_position: 3D position after fusion
        """
        if timestamp is None:
            timestamp = time.time()
            
        hand_state = self.left_hand_state if hand_id == 'left' else self.right_hand_state
        
        # Run prediction step first
        self.predict(hand_id, timestamp)
        
        # If we have ArUco data, use it as direct 3D measurement
        if aruco_position is not None:
            position, velocity = self.update_with_aruco(hand_id, aruco_position, timestamp)
        
        # If we have MediaPipe data, use it as 2D measurement
        elif mediapipe_position is not None and hand_state['position'] is not None:
            # We need an existing state to be able to use 2D measurements
            position, velocity = self.update_with_mediapipe(hand_id, mediapipe_position, timestamp)
        
        # If no measurements are available, just return the prediction
        else:
            position, velocity = hand_state['position'], hand_state['velocity']
            
        return position, velocity
    
    def get_fused_position(self, hand_id):
        """
        Get the current fused 3D position estimate for a hand.

        Parameters:
            hand_id: 'left' or 'right'.

        Returns:
            np.array: 3D position [x, y, z] or None if not tracked.
        """
        hand_state = self.left_hand_state if hand_id == 'left' else self.right_hand_state
        # Return a copy to prevent external modification
        return np.copy(hand_state['position']) if hand_state['position'] is not None else None

    def get_hand_position(self, hand_id):
        """
        Get the current position estimate for a specific hand
        
        Parameters:
            hand_id: 'left' or 'right' to identify which hand
            
        Returns:
            position: 3D position estimate
        """
        hand_state = self.left_hand_state if hand_id == 'left' else self.right_hand_state
        return hand_state['position'], hand_state['velocity']
        
    def get_confidence(self, hand_id):
        """
        Get a confidence value for the current tracking state
        
        Parameters:
            hand_id: 'left' or 'right' to identify which hand
            
        Returns:
            confidence: value between 0-1
        """
        hand_state = self.left_hand_state if hand_id == 'left' else self.right_hand_state
        
        # No tracking at all
        if hand_state['position'] is None:
            return 0.0
            
        current_time = time.time()
        
        # Calculate time since last updates
        time_since_aruco = current_time - hand_state['last_aruco_update']
        time_since_mediapipe = current_time - hand_state['last_mediapipe_update']
        
        # If we have recent ArUco data, confidence is high
        if time_since_aruco < 0.5:
            return 1.0
        # If we have recent MediaPipe data but no ArUco, medium confidence
        elif time_since_mediapipe < 0.5:
            return 0.7
        # If both are stale but we have some tracking, low confidence
        else:
            confidence = max(0.0, 1.0 - (min(time_since_aruco, time_since_mediapipe) / 2.0))
            return confidence
            
    def visualize_fusion(self, frame, camera_matrix=None):
        """
        Visualize the fusion results on the frame
        
        Parameters:
            frame: Original image frame
            camera_matrix: Camera intrinsic matrix (if different from self.camera_matrix)
            
        Returns:
            visualization_frame: Frame with visualization
        """
        if frame is None:
            return None
            
        # Use provided camera matrix or default
        cam_matrix = camera_matrix if camera_matrix is not None else self.camera_matrix
        
        visualization_frame = frame.copy()
        
        # Draw left and right hand positions
        for hand_id in ['left', 'right']:
            position, velocity = self.get_hand_position(hand_id)
            confidence = self.get_confidence(hand_id)
            
            if position is not None:
                # Project 3D point to 2D for visualization
                if cam_matrix is not None:
                    points_2d = self.project_3d_to_2d(position.reshape(1, 3))
                    if len(points_2d) > 0:
                        x, y = int(points_2d[0][0]), int(points_2d[0][1])
                        
                        # Draw circle based on confidence
                        color = (0, 255, 0) if hand_id == 'left' else (0, 0, 255)
                        radius = int(10 * confidence) + 5  # Size based on confidence
                        thickness = 2
                        cv2.circle(visualization_frame, (x, y), radius, color, thickness)
                        
                        # Draw label
                        text = f"{hand_id}: {confidence:.2f}"
                        cv2.putText(visualization_frame, text, (x, y-10), 
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                        
                        # Draw velocity vector if significant
                        if velocity is not None and np.linalg.norm(velocity) > 0.001:
                            # Scale velocity for visualization
                            vel_scale = 50
                            end_x = int(x + velocity[0] * vel_scale)
                            end_y = int(y + velocity[1] * vel_scale)
                            cv2.arrowedLine(visualization_frame, (x, y), (end_x, end_y), 
                                           color, 2, tipLength=0.3)
        
        return visualization_frame
        
    def get_fusion_stats(self):
        """
        Calculate statistics about the fusion performance
        
        Returns:
            stats: Dictionary with statistics
        """
        stats = {
            'left_hand': {
                'tracked': self.left_hand_state['position'] is not None,
                'confidence': self.get_confidence('left'),
                'aruco_time_since': time.time() - self.left_hand_state['last_aruco_update'] if self.left_hand_state['last_aruco_update'] > 0 else float('inf'),
                'mediapipe_time_since': time.time() - self.left_hand_state['last_mediapipe_update'] if self.left_hand_state['last_mediapipe_update'] > 0 else float('inf')
            },
            'right_hand': {
                'tracked': self.right_hand_state['position'] is not None,
                'confidence': self.get_confidence('right'),
                'aruco_time_since': time.time() - self.right_hand_state['last_aruco_update'] if self.right_hand_state['last_aruco_update'] > 0 else float('inf'),
                'mediapipe_time_since': time.time() - self.right_hand_state['last_mediapipe_update'] if self.right_hand_state['last_mediapipe_update'] > 0 else float('inf')
            }
        }
        
        return stats
        