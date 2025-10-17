#!/usr/bin/env python3
"""
Measurement Validation Tool
Tests and validates measurement accuracy with known objects
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import json
import time
from typing import Dict, List, Tuple
import argparse


class MeasurementValidator:
    def __init__(self):
        """Initialize the measurement validator"""
        self.pipeline = None
        self.config = None
        self.camera_intrinsics = None
        self.measurements = []
        self.calibration_data = {}
        
        self._initialize_camera()
    
    def _initialize_camera(self):
        """Initialize RealSense camera"""
        try:
            self.pipeline = rs.pipeline()
            self.config = rs.config()
            self.config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
            self.config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
            
            profile = self.pipeline.start(self.config)
            depth_profile = rs.video_stream_profile(profile.get_stream(rs.stream.depth))
            self.camera_intrinsics = depth_profile.get_intrinsics()
            
            print(f"Camera initialized - fx: {self.camera_intrinsics.fx:.2f}, fy: {self.camera_intrinsics.fy:.2f}")
            
        except Exception as e:
            print(f"Error initializing camera: {e}")
            raise
    
    def get_frames(self) -> Tuple[np.ndarray, np.ndarray]:
        """Get color and depth frames"""
        try:
            frames = self.pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                return None, None
            
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            return color_image, depth_image
            
        except Exception as e:
            print(f"Error getting frames: {e}")
            return None, None
    
    def get_3d_point(self, x: int, y: int, depth_image: np.ndarray) -> np.ndarray:
        """Convert 2D pixel to 3D world coordinates"""
        if 0 <= x < depth_image.shape[1] and 0 <= y < depth_image.shape[0]:
            depth = depth_image[y, x]
            if depth > 0:
                point = rs.rs2_deproject_pixel_to_point(self.camera_intrinsics, [x, y], depth)
                return np.array([p / 1000.0 for p in point])  # Convert to meters
        return None
    
    def measure_distance_between_points(self, point1: Tuple[int, int], point2: Tuple[int, int], 
                                      depth_image: np.ndarray) -> float:
        """Measure distance between two points in centimeters"""
        p1_3d = self.get_3d_point(point1[0], point1[1], depth_image)
        p2_3d = self.get_3d_point(point2[0], point2[1], depth_image)
        
        if p1_3d is not None and p2_3d is not None:
            distance = np.linalg.norm(p2_3d - p1_3d)
            return distance * 100  # Convert to cm
        return 0.0
    
    def measure_bounding_box(self, bbox: List[int], depth_image: np.ndarray) -> Dict[str, float]:
        """Measure dimensions of a bounding box"""
        x1, y1, x2, y2 = bbox
        
        # Get center points
        center_x = (x1 + x2) // 2
        center_y = (y1 + y2) // 2
        
        # Measure length (horizontal)
        left_center = self.get_3d_point(x1, center_y, depth_image)
        right_center = self.get_3d_point(x2, center_y, depth_image)
        
        length = 0
        if left_center is not None and right_center is not None:
            pixel_distance = abs(x2 - x1)
            avg_depth = (left_center[2] + right_center[2]) / 2
            if avg_depth > 0:
                length = (pixel_distance * avg_depth) / self.camera_intrinsics.fx * 100
        
        # Measure width (vertical in image)
        top_center = self.get_3d_point(center_x, y1, depth_image)
        bottom_center = self.get_3d_point(center_x, y2, depth_image)
        
        width = 0
        if top_center is not None and bottom_center is not None:
            pixel_distance = abs(y2 - y1)
            avg_depth = (top_center[2] + bottom_center[2]) / 2
            if avg_depth > 0:
                width = (pixel_distance * avg_depth) / self.camera_intrinsics.fy * 100
        
        return {'length': length, 'width': width}
    
    def interactive_measurement(self):
        """Interactive measurement tool"""
        print("Interactive Measurement Tool")
        print("=" * 40)
        print("Instructions:")
        print("1. Click two points to measure distance between them")
        print("2. Press 'b' to measure bounding box (click and drag)")
        print("3. Press 's' to save measurement")
        print("4. Press 'r' to reset")
        print("5. Press 'q' to quit")
        
        points = []
        bbox_start = None
        bbox_end = None
        measurements = []
        
        def mouse_callback(event, x, y, flags, param):
            nonlocal points, bbox_start, bbox_end
            
            if event == cv2.EVENT_LBUTTONDOWN:
                if len(points) < 2:
                    points.append((x, y))
                    print(f"Point {len(points)}: ({x}, {y})")
                else:
                    print("Maximum 2 points. Press 'r' to reset.")
            
            elif event == cv2.EVENT_MOUSEMOVE and flags == cv2.EVENT_FLAG_LBUTTON:
                if bbox_start is not None:
                    bbox_end = (x, y)
        
        try:
            cv2.namedWindow('Measurement Validator')
            cv2.setMouseCallback('Measurement Validator', mouse_callback)
            
            while True:
                color_image, depth_image = self.get_frames()
                if color_image is None or depth_image is None:
                    continue
                
                display_image = color_image.copy()
                
                # Draw points
                for i, (x, y) in enumerate(points):
                    cv2.circle(display_image, (x, y), 5, (0, 255, 0), -1)
                    cv2.putText(display_image, f"P{i+1}", (x+10, y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                
                # Draw line between points
                if len(points) == 2:
                    cv2.line(display_image, points[0], points[1], (0, 255, 0), 2)
                    
                    # Calculate and display distance
                    distance = self.measure_distance_between_points(points[0], points[1], depth_image)
                    mid_x = (points[0][0] + points[1][0]) // 2
                    mid_y = (points[0][1] + points[1][1]) // 2
                    cv2.putText(display_image, f"{distance:.1f}cm", (mid_x, mid_y-10), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                
                # Draw bounding box
                if bbox_start is not None and bbox_end is not None:
                    cv2.rectangle(display_image, bbox_start, bbox_end, (255, 0, 0), 2)
                
                # Add instructions
                cv2.putText(display_image, "Click 2 points to measure distance", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(display_image, "Press 'b' for bounding box, 's' to save, 'r' to reset, 'q' to quit", 
                           (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
                
                cv2.imshow('Measurement Validator', display_image)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('r'):
                    points.clear()
                    bbox_start = None
                    bbox_end = None
                    print("Reset")
                elif key == ord('s') and len(points) == 2:
                    distance = self.measure_distance_between_points(points[0], points[1], depth_image)
                    measurement = {
                        'type': 'distance',
                        'points': points.copy(),
                        'distance_cm': distance,
                        'timestamp': time.time()
                    }
                    measurements.append(measurement)
                    print(f"Saved measurement: {distance:.1f}cm")
                elif key == ord('b'):
                    if bbox_start is None:
                        bbox_start = points[0] if points else (100, 100)
                        print("Bounding box started. Drag to create box.")
                    else:
                        if bbox_end is not None:
                            bbox = [bbox_start[0], bbox_start[1], bbox_end[0], bbox_end[1]]
                            dims = self.measure_bounding_box(bbox, depth_image)
                            measurement = {
                                'type': 'bounding_box',
                                'bbox': bbox,
                                'dimensions': dims,
                                'timestamp': time.time()
                            }
                            measurements.append(measurement)
                            print(f"Saved bounding box: {dims['length']:.1f}cm x {dims['width']:.1f}cm")
                        bbox_start = None
                        bbox_end = None
            
            # Save measurements to file
            if measurements:
                with open('measurements.json', 'w') as f:
                    json.dump(measurements, f, indent=2)
                print(f"Saved {len(measurements)} measurements to measurements.json")
            
        except KeyboardInterrupt:
            print("\nMeasurement stopped by user")
        finally:
            cv2.destroyAllWindows()
    
    def test_known_objects(self):
        """Test with known object dimensions"""
        print("Known Object Test")
        print("=" * 30)
        print("Test with objects of known dimensions:")
        print("1. Credit card (8.5cm x 5.4cm)")
        print("2. A4 paper (21cm x 29.7cm)")
        print("3. US dollar bill (15.6cm x 6.6cm)")
        print("4. iPhone (varies by model)")
        print("\nPress 't' to test current measurement, 'q' to quit")
        
        test_results = []
        
        try:
            while True:
                color_image, depth_image = self.get_frames()
                if color_image is None or depth_image is None:
                    continue
                
                # Get center depth
                center_x, center_y = depth_image.shape[1] // 2, depth_image.shape[0] // 2
                center_depth = depth_image[center_y, center_x] / 1000.0 if depth_image[center_y, center_x] > 0 else 0
                
                display_image = color_image.copy()
                cv2.line(display_image, (center_x - 20, center_y), (center_x + 20, center_y), (0, 255, 0), 2)
                cv2.line(display_image, (center_x, center_y - 20), (center_x, center_y + 20), (0, 255, 0), 2)
                
                cv2.putText(display_image, f"Depth: {center_depth:.3f}m", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(display_image, "Place known object at center, press 't' to test", (10, 60), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                
                cv2.imshow('Known Object Test', display_image)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('t'):
                    # Test with a 100x60 pixel bounding box
                    bbox = [center_x - 50, center_y - 30, center_x + 50, center_y + 30]
                    dims = self.measure_bounding_box(bbox, depth_image)
                    
                    print(f"\nTest measurement:")
                    print(f"  Bounding box: 100x60 pixels")
                    print(f"  Depth: {center_depth:.3f}m")
                    print(f"  Measured: {dims['length']:.1f}cm x {dims['width']:.1f}cm")
                    print(f"  Expected for 100 pixels at {center_depth:.3f}m: {(100 * center_depth / self.camera_intrinsics.fx * 100):.1f}cm")
                    
                    test_results.append({
                        'depth': center_depth,
                        'measured': dims,
                        'expected_length': 100 * center_depth / self.camera_intrinsics.fx * 100,
                        'expected_width': 60 * center_depth / self.camera_intrinsics.fy * 100
                    })
            
            # Calculate accuracy
            if test_results:
                print(f"\nTest Results Summary:")
                for i, result in enumerate(test_results):
                    length_error = abs(result['measured']['length'] - result['expected_length'])
                    width_error = abs(result['measured']['width'] - result['expected_width'])
                    print(f"  Test {i+1}: Length error: {length_error:.1f}cm, Width error: {width_error:.1f}cm")
                
                avg_length_error = np.mean([abs(r['measured']['length'] - r['expected_length']) for r in test_results])
                avg_width_error = np.mean([abs(r['measured']['width'] - r['expected_width']) for r in test_results])
                print(f"  Average errors: Length: {avg_length_error:.1f}cm, Width: {avg_width_error:.1f}cm")
        
        except KeyboardInterrupt:
            print("\nTest stopped by user")
        finally:
            cv2.destroyAllWindows()
    
    def calibration_wizard(self):
        """Step-by-step calibration wizard"""
        print("Calibration Wizard")
        print("=" * 20)
        print("This wizard will help you calibrate the measurement system.")
        print("You'll need a ruler or object with known dimensions.")
        
        calibration_steps = [
            ("Place a ruler or known object at 1 meter from the camera", 1.0),
            ("Place the same object at 2 meters from the camera", 2.0),
            ("Place the same object at 0.5 meters from the camera", 0.5)
        ]
        
        calibration_data = []
        
        for step, expected_distance in calibration_steps:
            print(f"\nStep: {step}")
            print("Press 'c' when ready to capture, 'q' to quit")
            
            try:
                while True:
                    color_image, depth_image = self.get_frames()
                    if color_image is None or depth_image is None:
                        continue
                    
                    # Get center depth
                    center_x, center_y = depth_image.shape[1] // 2, depth_image.shape[0] // 2
                    center_depth = depth_image[center_y, center_x] / 1000.0 if depth_image[center_y, center_x] > 0 else 0
                    
                    display_image = color_image.copy()
                    cv2.line(display_image, (center_x - 20, center_y), (center_x + 20, center_y), (0, 255, 0), 2)
                    cv2.line(display_image, (center_x, center_y - 20), (center_x, center_y + 20), (0, 255, 0), 2)
                    
                    cv2.putText(display_image, f"Depth: {center_depth:.3f}m", (10, 30), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                    cv2.putText(display_image, f"Expected: {expected_distance:.1f}m", (10, 60), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                    cv2.putText(display_image, "Press 'c' to capture, 'q' to quit", (10, 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    
                    cv2.imshow('Calibration Wizard', display_image)
                    
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        return
                    elif key == ord('c'):
                        calibration_data.append({
                            'expected_distance': expected_distance,
                            'measured_depth': center_depth,
                            'error': abs(center_depth - expected_distance)
                        })
                        print(f"Captured: Expected {expected_distance:.1f}m, Measured {center_depth:.3f}m, Error: {abs(center_depth - expected_distance):.3f}m")
                        break
            
            except KeyboardInterrupt:
                print("\nCalibration stopped by user")
                return
        
        # Analyze calibration data
        if calibration_data:
            print(f"\nCalibration Results:")
            for i, data in enumerate(calibration_data):
                print(f"  Step {i+1}: Error = {data['error']:.3f}m")
            
            avg_error = np.mean([d['error'] for d in calibration_data])
            max_error = max([d['error'] for d in calibration_data])
            
            print(f"  Average error: {avg_error:.3f}m")
            print(f"  Maximum error: {max_error:.3f}m")
            
            if avg_error < 0.05:  # 5cm
                print("  ✓ Calibration is good!")
            elif avg_error < 0.1:  # 10cm
                print("  ⚠ Calibration is acceptable")
            else:
                print("  ✗ Calibration needs improvement")
            
            # Save calibration data
            with open('calibration.json', 'w') as f:
                json.dump(calibration_data, f, indent=2)
            print("  Calibration data saved to calibration.json")
        
        cv2.destroyAllWindows()
    
    def cleanup(self):
        """Clean up resources"""
        if self.pipeline:
            self.pipeline.stop()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Measurement Validation Tool')
    parser.add_argument('--mode', choices=['interactive', 'test', 'calibrate'], default='interactive',
                       help='Validation mode: interactive (point-to-point), test (known objects), calibrate (wizard)')
    
    args = parser.parse_args()
    
    try:
        validator = MeasurementValidator()
        
        if args.mode == 'interactive':
            validator.interactive_measurement()
        elif args.mode == 'test':
            validator.test_known_objects()
        elif args.mode == 'calibrate':
            validator.calibration_wizard()
        
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if 'validator' in locals():
            validator.cleanup()


if __name__ == "__main__":
    main()
