#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Camera Parameters Module
Provides tools for loading and managing camera parameters
"""

import cv2
import numpy as np
import yaml

class CameraParams:
    """
    Camera Parameters Class
    Used to store and manage camera intrinsics and distortion coefficients
    """
    def __init__(self, camera_file=None):
        """
        Initialize camera parameters
        
        Parameters:
            camera_file: Camera parameter file path, can be YAML or OpenCV XML/YML format
        """
        # Default camera matrix (640x480 resolution)
        self.camera_matrix = np.array([
            [640.0, 0.0, 320.0],
            [0.0, 640.0, 240.0],
            [0.0, 0.0, 1.0]
        ])
        
        # Default no distortion coefficients
        self.dist_coeffs = np.zeros((5, 1), dtype=np.float32)
        
        # If camera file is provided, load parameters from file
        if camera_file:
            self.load_from_file(camera_file)
    
    def load_from_file(self, camera_file):
        """
        Load camera parameters from file
        
        Parameters:
            camera_file: Camera parameter file path
        """
        try:
            # Try loading using OpenCV
            if camera_file.endswith('.xml') or camera_file.endswith('.yml'):
                fs = cv2.FileStorage(camera_file, cv2.FILE_STORAGE_READ)
                self.camera_matrix = fs.getNode("camera_matrix").mat()
                self.dist_coeffs = fs.getNode("distortion_coefficients").mat()
                fs.release()
            else:
                # If it's a YAML file, use PyYAML to load
                with open(camera_file, 'r') as f:
                    data = yaml.safe_load(f)
                    self.camera_matrix = np.array(data.get('camera_matrix'))
                    self.dist_coeffs = np.array(data.get('distortion_coefficients'))
            print(f"Camera parameters loaded from {camera_file}")
        except Exception as e:
            print(f"Failed to load camera parameters: {e}")
            print("Using default camera parameters")
    
    def save_to_file(self, output_file):
        """
        Save camera parameters to file
        
        Parameters:
            output_file: Output file path
        """
        try:
            data = {
                'camera_matrix': self.camera_matrix.tolist(),
                'distortion_coefficients': self.dist_coeffs.tolist()
            }
            
            if output_file.endswith('.xml') or output_file.endswith('.yml'):
                # Use OpenCV to save
                fs = cv2.FileStorage(output_file, cv2.FILE_STORAGE_WRITE)
                fs.write("camera_matrix", self.camera_matrix)
                fs.write("distortion_coefficients", self.dist_coeffs)
                fs.release()
            else:
                # Use PyYAML to save
                with open(output_file, 'w') as f:
                    yaml.dump(data, f)
            
            print(f"Camera parameters saved to {output_file}")
            return True
        except Exception as e:
            print(f"Failed to save camera parameters: {e}")
            return False 