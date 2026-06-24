#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Image Acquisition Module
Provides functionality to obtain images from a camera or a video file
"""

import cv2
import time
from queue import Queue
from threading import Thread
import os # Add os import

# Import custom modules
from ..utils.camera_params import CameraParams
from ..utils.logger import PerformanceLogger

class ImageAcquisition:
    """
    Image Acquisition Class
    Responsible for obtaining images from the camera or a video file and providing an image queue
    """
    def __init__(self, source, camera_file=None, resolution=(640, 480), fps=30, loop_video=False):
        """
        Initialize image acquisition
        
        Parameters:
            source: Camera ID (int) or video file path (str)
            camera_file: Camera parameter file path
            resolution: Target resolution (width, height) for camera only
            fps: Target frame rate for camera only
            loop_video: Whether to loop the video file when it ends
        """
        self.source = source
        self.resolution = resolution
        self.fps = fps
        self.cap = None
        self.is_running = False
        self.is_video_file = isinstance(source, str) and os.path.exists(source)
        self.loop_video = loop_video
        self.video_fps = 0
        self.video_frame_count = 0
        
        # Load camera parameters
        self.camera_params = CameraParams(camera_file)
        
        # Image queue
        self.image_queue = Queue(maxsize=30)
        self.logger = PerformanceLogger()
        
        # Capture thread
        self.capture_thread = None
    
    def open_source(self):
        """
        Open camera device or video file
        
        Returns:
            True if successful, False if failed
        """
        try:
            if self.is_video_file:
                self.cap = cv2.VideoCapture(self.source)
                if not self.cap.isOpened():
                    print(f"Error opening video file: {self.source}")
                    return False
                self.video_fps = self.cap.get(cv2.CAP_PROP_FPS)
                self.video_frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
                actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"Opened video file: {self.source} ({actual_width}x{actual_height} @ {self.video_fps:.2f} FPS, {self.video_frame_count} frames)")
                return True
            else: # It's a camera ID
                camera_id = self.source
                # First try opening camera without specifying backend
                self.cap = cv2.VideoCapture(camera_id)
                
                # If failed, try using DirectShow backend
                if not self.cap.isOpened():
                    print(f"Failed to open camera with default backend, trying DirectShow...")
                    self.cap = cv2.VideoCapture(camera_id, cv2.CAP_DSHOW)
                
                # If still failed, try other common backends
                if not self.cap.isOpened():
                    print(f"Failed with DirectShow, trying other backends...")
                    # Try different camera indices
                    for i in range(3):  # Try camera indices 0, 1, 2
                        if i != camera_id:
                            print(f"Trying camera index {i}...")
                            self.cap = cv2.VideoCapture(i)
                            if self.cap.isOpened():
                                self.source = i # Update source if successful
                                break
                
                if not self.cap.isOpened():
                    print(f"Failed to open camera {camera_id} with any method")
                    return False
                
                # Set resolution and frame rate for camera
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.resolution[0])
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.resolution[1])
                self.cap.set(cv2.CAP_PROP_FPS, self.fps)
                
                # Get actual resolution
                actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                print(f"Camera {self.source} opened with resolution: {actual_width}x{actual_height}")
                
                return True
        except Exception as e:
            print(f"Error opening capture source: {e}")
            return False
    
    def capture_loop(self):
        """
        Camera or video capture loop
        Continuously captures frames and adds them to the queue
        """
        frame_counter = 0
        while self.is_running:
            self.logger.start_timer("frame_capture")
            ret, frame = self.cap.read()
            capture_time = self.logger.end_timer("frame_capture")
            
            if not ret:
                if self.is_video_file:
                    if self.loop_video:
                        print("Video ended, looping...")
                        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0) # Reset to beginning
                        frame_counter = 0
                        continue
                    else:
                        print("Video file ended.")
                        self.is_running = False # Stop if video ends and not looping
                        break 
                else: # Camera failure
                    print("Failed to capture frame from camera")
                    time.sleep(0.01)  # Brief pause to prevent high CPU usage
                    continue
            
            frame_counter += 1
            # Use actual video timestamp if available, otherwise use system time
            if self.is_video_file:
                timestamp = frame_counter / self.video_fps if self.video_fps > 0 else time.time()
            else:
                timestamp = time.time()

            # Add to queue, discard oldest frame if queue is full
            if self.image_queue.full():
                try:
                    self.image_queue.get_nowait()
                except:
                    pass
            
            self.image_queue.put((frame, timestamp))

    
    def start(self):
        """
        Start image acquisition
        
        Returns:
            True if successful, False if failed
        """
        if self.is_running:
            return True  # Already running
        
        if not self.open_source(): # Use the new unified open method
            print("Could not start image acquisition")
            return False
        
        self.is_running = True
        # Only run in a thread for live camera feed
        if not self.is_video_file:
            self.capture_thread = Thread(target=self.capture_loop)
            self.capture_thread.daemon = True
            self.capture_thread.start()
            print("Live camera acquisition started in background thread.")
        else:
            print("Processing video file sequentially.")
            # For video files, we might process sequentially in the main thread later
            # Or run capture_loop directly if we want a queue, but let's keep it simple for now
            pass 

        return True
    
    def stop(self):
        """
        Stop image acquisition
        """
        self.is_running = False
        if self.capture_thread:
            self.capture_thread.join(timeout=1.0)
        
        if self.cap:
            self.cap.release()
            self.cap = None
        
        print("Image acquisition stopped")
    
    def get_frame(self, timeout=1.0):
        """
        Get a frame from the image queue (primarily for threaded camera)
        
        Parameters:
            timeout: Wait timeout in seconds
        
        Returns:
            (frame, timestamp) tuple, or (None, None) if timeout/empty
        """
        # If processing video file non-threaded, read directly
        if self.is_video_file and not self.capture_thread:
             if not self.is_running:
                 return None, None # Stopped or finished
             self.logger.start_timer("frame_capture_direct")
             ret, frame = self.cap.read()
             capture_time = self.logger.end_timer("frame_capture_direct")
             if not ret:
                 if self.loop_video:
                     print("Video ended, looping...")
                     self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                     ret, frame = self.cap.read()
                     if not ret:
                         self.is_running = False
                         return None, None
                 else:
                     print("Video file ended.")
                     self.is_running = False
                     return None, None
             # Estimate timestamp
             frame_pos = self.cap.get(cv2.CAP_PROP_POS_FRAMES)
             timestamp = frame_pos / self.video_fps if self.video_fps > 0 else time.time()
             return frame, timestamp
        else: # Use queue for threaded camera
            try:
                return self.image_queue.get(timeout=timeout)
            except:
                return None, None
    
    def get_latest_frame(self):
        """
        Get the latest frame (primarily for threaded camera, less relevant for sequential video)
        
        Returns:
            Latest frame, or None if no frames available
        """
        # If processing video file sequentially, just use get_frame
        if self.is_video_file and not self.capture_thread:
            frame, _ = self.get_frame() 
            return frame

        # Original logic for threaded camera
        frame = None
        timestamp = None
        while not self.image_queue.empty():
            try:
                frame, timestamp = self.image_queue.get_nowait()
            except:
                break
        
        
        return frame 