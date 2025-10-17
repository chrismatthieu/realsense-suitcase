#!/usr/bin/env python3
"""
Suitcase Detection and Measurement System
Uses Intel RealSense depth camera and YOLO for 3D object detection and measurement
"""

import pyrealsense2 as rs
import numpy as np
import cv2
from ultralytics import YOLO
import argparse
import sys
import time
from typing import Tuple, List, Optional, Dict
import math


class SuitcaseDetector:
    def __init__(self, model_path: str = "yolov8n.pt", confidence_threshold: float = 0.5):
        """
        Initialize the suitcase detector with RealSense camera and YOLO model
        
        Args:
            model_path: Path to YOLO model file
            confidence_threshold: Minimum confidence for detections
        """
        self.confidence_threshold = confidence_threshold
        self.pipeline = None
        self.config = None
        self.model = None
        self.camera_intrinsics = None
        
        # Initialize YOLO model
        try:
            self.model = YOLO(model_path)
            print(f"YOLO model loaded: {model_path}")
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            sys.exit(1)
        
        # Initialize RealSense camera
        self._initialize_camera()
    
    def _initialize_camera(self):
        """Initialize RealSense camera pipeline"""
        try:
            # Create pipeline
            self.pipeline = rs.pipeline()
            self.config = rs.config()
            
            # Configure streams
            self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            
            # Start streaming
            profile = self.pipeline.start(self.config)
            
            # Get camera intrinsics
            depth_profile = rs.video_stream_profile(profile.get_stream(rs.stream.depth))
            self.camera_intrinsics = depth_profile.get_intrinsics()
            
            print("RealSense camera initialized successfully")
            print(f"Camera intrinsics: fx={self.camera_intrinsics.fx:.2f}, fy={self.camera_intrinsics.fy:.2f}")
            
        except Exception as e:
            print(f"Error initializing RealSense camera: {e}")
            sys.exit(1)
    
    def get_frames(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get color and depth frames from RealSense camera
        
        Returns:
            Tuple of (color_frame, depth_frame) as numpy arrays
        """
        try:
            frames = self.pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                return None, None
            
            # Convert to numpy arrays
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            return color_image, depth_image
            
        except Exception as e:
            print(f"Error getting frames: {e}")
            return None, None
    
    def detect_suitcase(self, image: np.ndarray) -> List[Dict]:
        """
        Detect suitcases in the image using YOLO
        
        Args:
            image: Input color image
            
        Returns:
            List of detection dictionaries with bounding boxes and confidence
        """
        try:
            # Run YOLO inference
            results = self.model(image, conf=self.confidence_threshold)
            
            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is not None:
                    for box in boxes:
                        # Get class name and confidence
                        class_id = int(box.cls[0])
                        class_name = self.model.names[class_id]
                        confidence = float(box.conf[0])
                        
                        # Filter for suitcase-related objects
                        if 'suitcase' in class_name.lower() or 'luggage' in class_name.lower() or class_name.lower() == 'backpack':
                            # Get bounding box coordinates
                            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                            
                            detections.append({
                                'class_name': class_name,
                                'confidence': confidence,
                                'bbox': [int(x1), int(y1), int(x2), int(y2)],
                                'center': [int((x1 + x2) / 2), int((y1 + y2) / 2)]
                            })
            
            return detections
            
        except Exception as e:
            print(f"Error in suitcase detection: {e}")
            return []
    
    def get_3d_point(self, x: int, y: int, depth_image: np.ndarray) -> Optional[np.ndarray]:
        """
        Convert 2D pixel coordinates to 3D world coordinates
        
        Args:
            x, y: Pixel coordinates
            depth_image: Depth frame
            
        Returns:
            3D point as numpy array [x, y, z] or None if invalid
        """
        try:
            if (0 <= x < depth_image.shape[1] and 0 <= y < depth_image.shape[0]):
                depth = depth_image[y, x]
                if depth > 0:
                    # Convert to 3D coordinates using camera intrinsics
                    # depth is in millimeters, rs2_deproject_pixel_to_point expects millimeters
                    point = rs.rs2_deproject_pixel_to_point(
                        self.camera_intrinsics, [x, y], depth
                    )
                    # Convert from millimeters to meters
                    point_meters = [p / 1000.0 for p in point]
                    return np.array(point_meters)
            return None
            
        except Exception as e:
            print(f"Error getting 3D point: {e}")
            return None
    
    def calculate_suitcase_dimensions(self, bbox: List[int], depth_image: np.ndarray) -> Dict[str, float]:
        """
        Calculate suitcase dimensions using depth data
        
        Args:
            bbox: Bounding box [x1, y1, x2, y2]
            depth_image: Depth frame
            
        Returns:
            Dictionary with calculated dimensions
        """
        x1, y1, x2, y2 = bbox
        
        # Ensure bounding box is within image bounds
        x1 = max(0, min(x1, depth_image.shape[1] - 1))
        y1 = max(0, min(y1, depth_image.shape[0] - 1))
        x2 = max(0, min(x2, depth_image.shape[1] - 1))
        y2 = max(0, min(y2, depth_image.shape[0] - 1))
        
        # Get center points for more accurate measurement
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        # Sample points along the edges with better depth validation
        left_center = self.get_3d_point(x1, center_y, depth_image)
        right_center = self.get_3d_point(x2, center_y, depth_image)
        top_center = self.get_3d_point(center_x, y1, depth_image)
        bottom_center = self.get_3d_point(center_x, y2, depth_image)
        
        dimensions = {'length': 0, 'width': 0, 'height': 0, 'volume': 0}
        
        # Calculate length (horizontal dimension in image plane)
        if left_center is not None and right_center is not None:
            # Use 2D distance in image plane, then scale by depth
            pixel_distance = abs(x2 - x1)
            # Get average depth for scaling
            avg_depth = (left_center[2] + right_center[2]) / 2
            if avg_depth > 0:
                # Convert pixel distance to real-world distance
                # Using camera intrinsics: real_distance = pixel_distance * depth / focal_length
                length_meters = (pixel_distance * avg_depth) / self.camera_intrinsics.fx
                dimensions['length'] = length_meters * 100  # Convert to cm
        
        # Calculate width (vertical dimension in image plane) - this is actually height
        if top_center is not None and bottom_center is not None:
            pixel_distance = abs(y2 - y1)
            avg_depth = (top_center[2] + bottom_center[2]) / 2
            if avg_depth > 0:
                width_meters = (pixel_distance * avg_depth) / self.camera_intrinsics.fy
                dimensions['width'] = width_meters * 100  # Convert to cm
        
        # Calculate height (depth dimension) by sampling points within the bounding box
        depth_samples = []
        step_x = max(1, (x2 - x1) // 5)  # Sample fewer points for better performance
        step_y = max(1, (y2 - y1) // 5)
        
        for x in range(x1, x2, step_x):
            for y in range(y1, y2, step_y):
                point_3d = self.get_3d_point(x, y, depth_image)
                if point_3d is not None and point_3d[2] > 0:  # Valid depth
                    depth_samples.append(point_3d[2])  # Z coordinate in meters
        
        if depth_samples:
            # Height is the thickness of the object (depth variation)
            # Use a more conservative approach for suitcase depth
            depth_std = np.std(depth_samples)
            depth_range = np.percentile(depth_samples, 90) - np.percentile(depth_samples, 10)
            
            # For suitcases, typical depth is 15-30cm, so cap the measurement
            estimated_depth = min(depth_std * 3, depth_range, 0.3)  # Cap at 30cm
            dimensions['height'] = estimated_depth * 100  # Convert to cm
            
            # Calculate volume (approximate)
            if dimensions['length'] > 0 and dimensions['width'] > 0 and dimensions['height'] > 0:
                dimensions['volume'] = (dimensions['length'] * dimensions['width'] * dimensions['height']) / 1000  # Convert to liters
        
        return dimensions
    
    def draw_detection_results(self, image: np.ndarray, detections: List[Dict], dimensions: List[Dict]) -> np.ndarray:
        """
        Draw detection results and measurements on the image
        
        Args:
            image: Input color image
            detections: List of detection results
            dimensions: List of dimension calculations
            
        Returns:
            Image with drawn results
        """
        result_image = image.copy()
        
        for i, (detection, dims) in enumerate(zip(detections, dimensions)):
            x1, y1, x2, y2 = detection['bbox']
            confidence = detection['confidence']
            
            # Draw bounding box
            cv2.rectangle(result_image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw label with confidence
            label = f"{detection['class_name']}: {confidence:.2f}"
            cv2.putText(result_image, label, (x1, y1 - 10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            # Draw dimensions
            dim_text = f"L:{dims['length']:.1f}cm W:{dims['width']:.1f}cm H:{dims['height']:.1f}cm"
            cv2.putText(result_image, dim_text, (x1, y2 + 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            # Draw volume
            vol_text = f"Volume: {dims['volume']:.2f}L"
            cv2.putText(result_image, vol_text, (x1, y2 + 40), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        return result_image
    
    def run_detection_loop(self, display: bool = True, save_results: bool = False):
        """
        Main detection loop
        
        Args:
            display: Whether to display results in real-time
            save_results: Whether to save detection results
        """
        print("Starting suitcase detection...")
        print("Press 'q' to quit, 's' to save current frame")
        
        frame_count = 0
        
        try:
            while True:
                # Get frames
                color_image, depth_image = self.get_frames()
                if color_image is None or depth_image is None:
                    continue
                
                # Detect suitcases
                detections = self.detect_suitcase(color_image)
                
                # Calculate dimensions for each detection
                dimensions = []
                for detection in detections:
                    dims = self.calculate_suitcase_dimensions(detection['bbox'], depth_image)
                    dimensions.append(dims)
                
                # Draw results
                result_image = self.draw_detection_results(color_image, detections, dimensions)
                
                # Print results to console
                if detections:
                    print(f"\nFrame {frame_count}: Found {len(detections)} suitcase(s)")
                    for i, (detection, dims) in enumerate(zip(detections, dimensions)):
                        print(f"  Suitcase {i+1}:")
                        print(f"    Class: {detection['class_name']}")
                        print(f"    Confidence: {detection['confidence']:.3f}")
                        print(f"    Bounding Box: {detection['bbox']}")
                        print(f"    Dimensions: {dims['length']:.1f}cm x {dims['width']:.1f}cm x {dims['height']:.1f}cm")
                        print(f"    Volume: {dims['volume']:.2f}L")
                
                # Display results
                if display:
                    # Create depth visualization
                    depth_colormap = cv2.applyColorMap(cv2.convertScaleAbs(depth_image, alpha=0.03), cv2.COLORMAP_JET)
                    
                    # Combine images
                    combined = np.hstack((result_image, depth_colormap))
                    cv2.imshow('Suitcase Detection', combined)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('s'):
                        # Save current frame
                        timestamp = int(time.time())
                        cv2.imwrite(f'suitcase_detection_{timestamp}.jpg', result_image)
                        print(f"Frame saved as suitcase_detection_{timestamp}.jpg")
                
                frame_count += 1
                
        except KeyboardInterrupt:
            print("\nDetection stopped by user")
        except Exception as e:
            print(f"Error in detection loop: {e}")
        finally:
            self.cleanup()
    
    def cleanup(self):
        """Clean up resources"""
        if self.pipeline:
            self.pipeline.stop()
        cv2.destroyAllWindows()
        print("Resources cleaned up")


def main():
    parser = argparse.ArgumentParser(description='Suitcase Detection and Measurement System')
    parser.add_argument('--model', type=str, default='yolov8n.pt',
                       help='Path to YOLO model file (default: yolov8n.pt)')
    parser.add_argument('--confidence', type=float, default=0.5,
                       help='Confidence threshold for detections (default: 0.5)')
    parser.add_argument('--no-display', action='store_true',
                       help='Disable real-time display')
    parser.add_argument('--save-results', action='store_true',
                       help='Save detection results')
    
    args = parser.parse_args()
    
    try:
        # Initialize detector
        detector = SuitcaseDetector(
            model_path=args.model,
            confidence_threshold=args.confidence
        )
        
        # Run detection
        detector.run_detection_loop(
            display=not args.no_display,
            save_results=args.save_results
        )
        
    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
