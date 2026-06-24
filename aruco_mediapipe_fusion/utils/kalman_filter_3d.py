#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
kalman_filter_3d.py
Provides a reusable 3D Kalman Filter for tracking [x, y, z, vx, vy, vz].
"""

import numpy as np

class KalmanFilter3D:
    """
    A simple 3D Kalman Filter tracking state [x, y, z, vx, vy, vz].
    """

    def __init__(self,
                 dt=0.033,
                 process_noise=1e-2,
                 measurement_noise_3d=1e-1,
                 measurement_noise_2d=1e-1):
        """
        Initialize a 3D Kalman Filter.

        State vector: [x, y, z, vx, vy, vz]^T
        F = 6x6, H_3d = 3x6, H_2d = 2x6
        Q, R_3d, R_2d, P as covariance matrices.
        """
        self.dt = dt
        
        # State transition matrix F
        self.F = np.eye(6, dtype=np.float32)
        for i in range(3):
            self.F[i, i+3] = dt
        
        # Measurement matrices
        # 3D measurement [x, y, z]
        self.H_3d = np.array([
            [1, 0, 0, 0, 0, 0],  # X
            [0, 1, 0, 0, 0, 0],  # Y
            [0, 0, 1, 0, 0, 0],  # Z
        ], dtype=np.float32)

        # 2D measurement [u, v] only update X, Y, Z by projection
        # We won't directly use H_2d for linear update, but calculate it manually in update_2d_with_projection
        
        # Covariances
        self.Q = process_noise * np.eye(6, dtype=np.float32)
        self.R_3d = measurement_noise_3d * np.eye(3, dtype=np.float32)
        self.R_2d = measurement_noise_2d * np.eye(2, dtype=np.float32)
        self.P = np.eye(6, dtype=np.float32)
        
        # State vector
        self.x = np.zeros((6, 1), dtype=np.float32)
        self.initialized = False
    
    def predict(self):
        """Predict step"""
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
    
    def update_3d(self, measurement):
        """
        3D measurement update [X, Y, Z].
        """
        z = measurement.reshape(3, 1).astype(np.float32)
        S = self.H_3d @ self.P @ self.H_3d.T + self.R_3d
        K = self.P @ self.H_3d.T @ np.linalg.inv(S)
        y = z - (self.H_3d @ self.x)
        self.x = self.x + K @ y
        I = np.eye(6, dtype=np.float32)
        self.P = (I - K @ self.H_3d) @ self.P
    
    def update_2d_with_projection(self, uv_measure, camera_matrix):
        """
        2D measurement update [u, v], by projecting the predicted 3D (X, Y, Z) -> (u_pred, v_pred),
        then forming a residual in 2D. (Nonlinear -> approximate linearization or direct solution)

        uv_measure: [u, v] (pixels)
        camera_matrix: 3x3, e.g. [[fx, 0, cx],[0, fy, cy],[0,0,1]]
        """
        # get current predicted 3D point
        Xc, Yc, Zc, vx, vy, vz = self.x.flatten()
        if Zc < 1e-6:  # avoid Z=0 projection unavailable
            return  # if Z is too small or negative, it might be an invalid prediction
        
        fx = camera_matrix[0, 0]
        fy = camera_matrix[1, 1]
        cx = camera_matrix[0, 2]
        cy = camera_matrix[1, 2]
        
        # calculate projection (u_pred, v_pred)
        u_pred = fx * Xc / Zc + cx
        v_pred = fy * Yc / Zc + cy
        
        # calculate residual
        u_obs, v_obs = uv_measure
        du = u_obs - u_pred
        dv = v_obs - v_pred
        
        # calculate Jacobian matrix H_2d (2x6)
        #   u = fx*(X/Z)+cx => 偏导:
        #       du/dX = fx/Z, du/dZ = -fx*X/(Z^2)
        #   v = fy*(Y/Z)+cy => 偏导:
        #       dv/dY = fy/Z, dv/dZ = -fy*Y/(Z^2)
        #   (ignore the partial derivatives of vx, vy, vz => 0), only update position
        H = np.zeros((2, 6), dtype=np.float32)
        H[0, 0] = fx / Zc          # d(u)/dX
        H[0, 2] = -fx * Xc / (Zc**2)  # d(u)/dZ
        H[1, 1] = fy / Zc          # d(v)/dY
        H[1, 2] = -fy * Yc / (Zc**2)  # d(v)/dZ
        
        # calculate Kalman gain
        S = H @ self.P @ H.T + self.R_2d
        K = self.P @ H.T @ np.linalg.inv(S)
        
        # update state
        residual = np.array([[du], [dv]], dtype=np.float32)
        self.x = self.x + K @ residual
        
        # update P
        I = np.eye(6, dtype=np.float32)
        self.P = (I - K @ H) @ self.P

    def set_state(self, xyz, vxyz=None):
        """
        Set initial state [x,y,z,vx,vy,vz].
        """
        if vxyz is None:
            vxyz = [0,0,0]
        self.x[0,0] = xyz[0]
        self.x[1,0] = xyz[1]
        self.x[2,0] = xyz[2]
        self.x[3,0] = vxyz[0]
        self.x[4,0] = vxyz[1]
        self.x[5,0] = vxyz[2]
        self.P = np.eye(6, dtype=np.float32)
        self.initialized = True
    
    def get_state(self):
        """Return current [x, y, z, vx, vy, vz]."""
        return self.x.flatten()
