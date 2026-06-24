#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
ArUco Detector Module
Provides ArUco marker detection and pose estimation functionality
"""

import cv2
import numpy as np

# Import custom modules
from ..utils.camera_params import CameraParams
from ..utils.logger import PerformanceLogger

class ArucoDetector:
    """
    ArUco Marker Detector Class
    Used to detect ArUco markers in images and estimate their 3D pose
    """
    def __init__(self, camera_params=None, aruco_dict_type=cv2.aruco.DICT_5X5_50, marker_length=0.015):
        """
        Initialize ArUco detector
        
        Parameters:
            camera_params: CameraParams object, if None, default camera parameters will be created
            aruco_dict_type: ArUco dictionary type
            marker_length: Marker physical size (meters)
        """
        # Initialize Aruco dictionary and detector parameters
        self.aruco_dict = cv2.aruco.getPredefinedDictionary(aruco_dict_type)
        self.aruco_params = cv2.aruco.DetectorParameters()
        
        # Set more parameters to improve detection stability (optional)
        self.aruco_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        
        # Marker physical size (meters)
        self.marker_length = marker_length
        
        # Camera parameters
        if camera_params:
            self.camera_params = camera_params
        else:
            self.camera_params = CameraParams()
        
        # Performance logging
        self.logger = PerformanceLogger()
        
        # Last detection result cache
        self.last_detection = None
    
    def detect(self, frame):
        """
        Detect ArUco markers and estimate their pose
        
        Parameters:
            frame: Input image frame
        
        Returns:
            Dictionary containing detection results {
                'frame': Original frame,
                'corners': Detected marker corners,
                'ids': Detected marker IDs,
                'poses': List of marker poses
            }
        """
        self.logger.start_timer("aruco_detection")
        
        # Convert to grayscale to speed up detection
        if len(frame.shape) == 3:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        else:
            gray = frame
        
        # Detect ArUco markers
        corners, ids, rejected = cv2.aruco.detectMarkers(
            gray, self.aruco_dict, parameters=self.aruco_params)
        
        detection_time = self.logger.end_timer("aruco_detection")
        print(f"ArUco detection time: {detection_time:.3f}s")
        
        # If markers are detected, estimate pose
        poses = []
        if ids is not None:
            self.logger.start_timer("pose_estimation")
            
            # Estimate pose for each marker
            rvecs, tvecs, _ = cv2.aruco.estimatePoseSingleMarkers(
                corners, self.marker_length, 
                self.camera_params.camera_matrix, 
                self.camera_params.dist_coeffs)
            
            pose_time = self.logger.end_timer("pose_estimation")
            print(f"Pose estimation time: {pose_time:.3f}s")
            
            # Save pose information
            for i in range(len(ids)):
                marker_id = ids[i][0]
                rvec = rvecs[i][0]
                tvec = tvecs[i][0]
                
                # Convert rotation vector to rotation matrix
                rot_mat = np.zeros((4, 4))
                rot_mat[:3, :3], _ = cv2.Rodrigues(rvec)
                rot_mat[3, 3] = 1
                
                poses.append({
                    'id': marker_id,
                    'rvec': rvec,
                    'tvec': tvec,
                    'rot_mat': rot_mat
                })
        
        # Save detection results
        self.last_detection = {
            'frame': frame,
            'corners': corners,
            'ids': ids,
            'poses': poses
        }
        
        return self.last_detection
    
    def draw_markers(self, frame=None, aruco_results=None):
        """
        Draw detected markers and poses on the image
        
        Parameters:
            frame: Input image frame, if None use the frame from detection results
            aruco_results: Detection results, if None use the last detection results
        
        Returns:
            Image with marker and pose visualization
        """
        # Use provided results or last detection results
        if aruco_results is None:
            aruco_results = self.last_detection
        
        if aruco_results is None:
            return frame  # No detection results, return original frame
        
        # Use provided frame or frame from results
        if frame is None:
            frame = aruco_results['frame']
        
        output_frame = frame.copy()
        
        # Draw detected markers
        if aruco_results['ids'] is not None:
            cv2.aruco.drawDetectedMarkers(output_frame, aruco_results['corners'], aruco_results['ids'])
            
            # Draw coordinate axes and information for each marker
            for i, pose in enumerate(aruco_results['poses']):
                # Draw coordinate axes
                cv2.drawFrameAxes(
                    output_frame, 
                    self.camera_params.camera_matrix, 
                    self.camera_params.dist_coeffs, 
                    pose['rvec'], pose['tvec'], 
                    self.marker_length * 0.75
                )
                
                # Draw ID and position information
                marker_id = aruco_results['ids'][i][0]
                tvec = pose['tvec']
                position_text = f"ID: {marker_id}, Pos: ({tvec[0]:.2f}, {tvec[1]:.2f}, {tvec[2]:.2f})"
                
                # Get image coordinates of marker center
                corners = aruco_results['corners'][i][0]
                center_x = int(np.mean([c[0] for c in corners]))
                center_y = int(np.mean([c[1] for c in corners])) - 10
                
                cv2.putText(output_frame, position_text, (center_x, center_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return output_frame 