#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Performance Logging Module
Provides tools for performance measurement and logging
"""

import time
import os

class PerformanceLogger:
    """
    Performance Logger Class
    Used to measure and record execution time of various operations
    """
    def __init__(self, log_dir="logs"):
        """
        Initialize performance logger
        
        Parameters:
            log_dir: Log file directory
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.start_times = {}
        self.metrics = {}

    def start_timer(self, name):
        """
        Start timing an operation
        
        Parameters:
            name: Operation name
        """
        self.start_times[name] = time.time()

    def end_timer(self, name):
        """
        End timing an operation and return elapsed time
        
        Parameters:
            name: Operation name
        
        Returns:
            Operation time (seconds), returns None if operation was not started
        """
        if name in self.start_times:
            elapsed = time.time() - self.start_times[name]
            if name not in self.metrics:
                self.metrics[name] = []
            self.metrics[name].append(elapsed)
            return elapsed
        return None

    def get_average(self, name):
        """
        Get average time for an operation
        
        Parameters:
            name: Operation name
        
        Returns:
            Average time (seconds), returns None if no records exist
        """
        if name in self.metrics and self.metrics[name]:
            return sum(self.metrics[name]) / len(self.metrics[name])
        return None

    def log_metrics(self):
        """
        Write all performance metrics to log file
        """
        log_file = os.path.join(self.log_dir, f"perf_{time.strftime('%Y%m%d_%H%M%S')}.txt")
        with open(log_file, 'w') as f:
            for name, times in self.metrics.items():
                avg = sum(times) / len(times) if times else 0
                f.write(f"{name}: average={avg:.6f}s over {len(times)} samples\n")
        print(f"Metrics logged to {log_file}")
        
    def log_event(self, event_name):
        """
        Log a named event without timing
        
        Parameters:
            event_name: Name of the event to log
        """
        # Simply record that the event occurred
        if 'events' not in self.metrics:
            self.metrics['events'] = []
        
        # Store event with timestamp
        self.metrics['events'].append({
            'name': event_name,
            'time': time.time()
        }) 