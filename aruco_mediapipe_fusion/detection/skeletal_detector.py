#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Hand Detector Module
Provides hand keypoints detection functionality based on MediaPipe Hands
"""

import cv2
import mediapipe as mp

# Import custom modules
from ..utils.logger import PerformanceLogger

class HandDetector:
    """
    Hand Detector Class
    Uses MediaPipe for hand keypoints detection
    """
    def __init__(self,static_image_mode=False, max_num_hands=2, min_detection_confidence=0.5, min_tracking_confidence=0.5, model_complexity=1):
        """
        Initialize the hand detector
        
        Parameters:
            static_image_mode: Whether to process the image in static mode
            max_num_hands: Maximum number of hands to detect
            min_detection_confidence: Minimum detection confidence
            min_tracking_confidence: Minimum tracking confidence
            model_complexity: Model complexity (0-2), higher values provide better accuracy but slower speed
        """
        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=static_image_mode,
            max_num_hands=max_num_hands,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            model_complexity=model_complexity
        )
        
        # Drawing utilities
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        # Performance logging
        self.logger = PerformanceLogger()
        
        # Last detection result cache
        self.last_detection = None
    
    def detect(self, frame):
        """
        Detect hands in the image frame using MediaPipe Hands
        
        Parameters:
            frame: Input image frame
        
        Returns:
            Dictionary containing detection results {
                'multi_hand_landmarks': [hand_landmarks1, hand_landmarks2, ...]
                'multi_hand_world_landmarks': [world_landmarks1, world_landmarks2, ...]
                'multi_handedness': [handedness_info1, handedness_info2, ...]
            }
        """
        self.logger.start_timer("skeleton_detection")
        
        # MediaPipe requires RGB format image
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # Process frame and get keypoints
        results = self.hands.process(frame_rgb)
        
        detection_time = self.logger.end_timer("skeleton_detection")
        print(f"Skeleton detection time: {detection_time:.3f}s")
        
        # Save detection results
        self.last_detection = {
            'frame': frame,
            'multi_hand_landmarks': results.multi_hand_landmarks,
            'multi_hand_world_landmarks': results.multi_hand_world_landmarks,
            'multi_handedness': results.multi_handedness
        }
        
        return self.last_detection
    
    def draw_landmarks(self, frame=None, hand_results=None):
        """
        Draw detected hand landmarks on the image
        
        Parameters:
            frame: Input image frame, if None use the frame from detection results
            hand_results: Detection results, if None use the last detection results
        
        Returns:
            Image with hand landmarks visualization
        """
        # Use provided results or last detection results
        if hand_results is None:
            hand_results = self.last_detection
        
        if hand_results is None:
            return frame  # No detection results, return original frame
        
        # Use provided frame or frame from results
        if frame is None:
            frame = hand_results['frame']
        
        output_frame = frame.copy()
        
        multi_hand_landmarks = hand_results.get('multi_hand_landmarks', None)
        
        # Draw hand landmarks
        if multi_hand_landmarks:
            for hand_landmarks in multi_hand_landmarks:
                self.mp_drawing.draw_landmarks(
                    output_frame,
                    hand_landmarks,
                    self.mp_hands.HAND_CONNECTIONS,
                    landmark_drawing_spec=self.mp_drawing_styles.get_default_hand_landmarks_style(),
                    connection_drawing_spec=self.mp_drawing_styles.get_default_hand_connections_style()
                )
        
        return output_frame
    
    def get_hand_keypoints(self, hand_results=None):
        """
        Get detected hand keypoint data
        
        Parameters:
            hand_results: Detection results, if None use the last detection results
        
        Returns:
            hands_data: list, each element corresponds to a hand dictionary, containing:
                {
                    'label': 'Left' or 'Right',
                    'score': classification confidence,
                    'landmarks': [{'x':..., 'y':..., 'z':...}, ... 21 keypoints],
                }
        """
        # Use provided results or last detection results
        if hand_results is None:
            hand_results = self.last_detection
        
        if hand_results is None or not hand_results['multi_hand_landmarks']:
            return {}  # No detection results, return empty dictionary
        
        multi_hand_landmarks = hand_results.get('multi_hand_landmarks', None)
        multi_handedness = hand_results.get('multi_handedness', None)

        if not multi_hand_landmarks or not multi_handedness:
            return []
        
        hands_data = []
        
        # Map keypoints to dictionary
        for i, hand_landmarks in enumerate(multi_hand_landmarks):

            handedness_info = multi_handedness[i].classification[0]
            label = handedness_info.label  # "Left" or "Right"
            score = handedness_info.score

            # Get keypoint name
            landmark_list = []
            for lm in hand_landmarks.landmark:
                landmark_list.append({
                    'x': lm.x,
                    'y': lm.y,
                    'z': lm.z,
                    'visibility': lm.visibility
                })
            
            hands_data.append({
                'label': label,
                'score': score,
                'landmarks': landmark_list
            })
            
        
        return hands_data
    
    def get_3d_keypoints(self, hand_results=None):
        """
        Get detected 3D keypoint data
        
        Parameters:
            hand_results: Detection results, if None use the last detection results
        
        Returns:
            3D keypoint data dictionary, keys are keypoint names, values are coordinates
        """
        # Use provided results or last detection results
        if hand_results is None:
            hand_results = self.last_detection
        
        if hand_results is None or not hand_results['multi_hand_world_landmarks']:
            return {}  # No detection results, return empty dictionary
        
        multi_hand_world_landmarks = hand_results.get('multi_hand_world_landmarks', None)
        multi_handedness = hand_results.get('multi_handedness', None)

        if not multi_hand_world_landmarks or not multi_handedness:
            return []
        
        hands_3d = []
        
        # Map keypoints to dictionary
        for i, hand_world_landmarks in enumerate(multi_hand_world_landmarks):

            handedness_info = multi_handedness[i].classification[0] 
            label = handedness_info.label  # "Left" or "Right"
            score = handedness_info.score

            # 21 个 3D 世界坐标关键点
            landmark_list = []
            for lm in hand_world_landmarks.landmark:
                landmark_list.append({
                    'x': lm.x,
                    'y': lm.y,
                    'z': lm.z,
                    'visibility': lm.visibility
                })
            
            hands_3d.append({
                'label': label,
                'score': score,
                'worldlandmarks': landmark_list
            })
        
        
        return hands_3d 