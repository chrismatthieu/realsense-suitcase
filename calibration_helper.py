#!/usr/bin/env python3
"""
Calibration Helper for Suitcase Detector
Helps verify and calibrate measurement accuracy
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import argparse


def measure_known_object():
    """Measure a known object to verify calibration"""
    print("Calibration Helper - Known Object Measurement")
    print("=" * 50)
    
    # Initialize camera
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    
    try:
        profile = pipeline.start(config)
        depth_profile = rs.video_stream_profile(profile.get_stream(rs.stream.depth))
        intrinsics = depth_profile.get_intrinsics()
        
        print(f"Camera intrinsics: fx={intrinsics.fx:.2f}, fy={intrinsics.fy:.2f}")
        print("\nInstructions:")
        print("1. Place a known object (like a credit card, ruler, or book) in front of the camera")
        print("2. Click on two points to measure the distance between them")
        print("3. Press 'q' to quit")
        print("\nClick on two points to measure distance...")
        
        while True:
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue
            
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            # Create a copy for drawing
            display_image = color_image.copy()
            
            # Add instructions
            cv2.putText(display_image, "Click two points to measure distance", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display_image, "Press 'q' to quit", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Calibration Helper', display_image)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        
        pipeline.stop()
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Error: {e}")
        pipeline.stop()
        cv2.destroyAllWindows()


def check_depth_accuracy():
    """Check depth sensor accuracy at different distances"""
    print("Depth Accuracy Check")
    print("=" * 30)
    
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    
    try:
        profile = pipeline.start(config)
        depth_profile = rs.video_stream_profile(profile.get_stream(rs.stream.depth))
        intrinsics = depth_profile.get_intrinsics()
        
        print("Place objects at known distances and check the depth readings:")
        print("Center pixel depth values will be displayed")
        print("Press 'q' to quit")
        
        while True:
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue
            
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            # Get center pixel depth
            center_x, center_y = depth_image.shape[1] // 2, depth_image.shape[0] // 2
            center_depth = depth_image[center_y, center_x]
            
            # Convert to meters
            depth_meters = center_depth / 1000.0 if center_depth > 0 else 0
            
            # Draw crosshair and depth info
            display_image = color_image.copy()
            cv2.line(display_image, (center_x - 20, center_y), (center_x + 20, center_y), (0, 255, 0), 2)
            cv2.line(display_image, (center_x, center_y - 20), (center_x, center_y + 20), (0, 255, 0), 2)
            
            cv2.putText(display_image, f"Depth: {depth_meters:.3f}m ({center_depth}mm)", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_image, "Press 'q' to quit", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Depth Accuracy Check', display_image)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
        
        pipeline.stop()
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Error: {e}")
        pipeline.stop()
        cv2.destroyAllWindows()


def interactive_measurement():
    """Interactive measurement tool"""
    print("Interactive Measurement Tool")
    print("=" * 30)
    
    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    
    points = []
    
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            if len(points) == 2:
                # Calculate distance between two points
                depth_image = param['depth_image']
                intrinsics = param['intrinsics']
                
                point1_3d = None
                point2_3d = None
                
                # Get 3D coordinates for both points
                for i, (px, py) in enumerate(points):
                    if 0 <= px < depth_image.shape[1] and 0 <= py < depth_image.shape[0]:
                        depth = depth_image[py, px]
                        if depth > 0:
                            point_3d = rs.rs2_deproject_pixel_to_point(intrinsics, [px, py], depth)
                            if i == 0:
                                point1_3d = np.array(point_3d)
                            else:
                                point2_3d = np.array(point_3d)
                
                if point1_3d is not None and point2_3d is not None:
                    distance = np.linalg.norm(point2_3d - point1_3d)
                    distance_cm = distance * 100
                    print(f"Distance between points: {distance_cm:.2f} cm")
                
                points.clear()
    
    try:
        profile = pipeline.start(config)
        depth_profile = rs.video_stream_profile(profile.get_stream(rs.stream.depth))
        intrinsics = depth_profile.get_intrinsics()
        
        print("Click on two points to measure distance between them")
        print("Press 'q' to quit, 'r' to reset points")
        
        cv2.namedWindow('Interactive Measurement')
        cv2.setMouseCallback('Interactive Measurement', mouse_callback, 
                           {'depth_image': None, 'intrinsics': intrinsics})
        
        while True:
            frames = pipeline.wait_for_frames()
            depth_frame = frames.get_depth_frame()
            color_frame = frames.get_color_frame()
            
            if not depth_frame or not color_frame:
                continue
            
            depth_image = np.asanyarray(depth_frame.get_data())
            color_image = np.asanyarray(color_frame.get_data())
            
            # Update the callback parameter
            cv2.setMouseCallback('Interactive Measurement', mouse_callback, 
                               {'depth_image': depth_image, 'intrinsics': intrinsics})
            
            # Draw points
            display_image = color_image.copy()
            for i, (x, y) in enumerate(points):
                cv2.circle(display_image, (x, y), 5, (0, 255, 0), -1)
                cv2.putText(display_image, f"P{i+1}", (x+10, y-10), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            cv2.putText(display_image, "Click two points to measure", (10, 30), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.putText(display_image, "Press 'q' to quit, 'r' to reset", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Interactive Measurement', display_image)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                points.clear()
        
        pipeline.stop()
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Error: {e}")
        pipeline.stop()
        cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description='Calibration Helper for Suitcase Detector')
    parser.add_argument('--mode', choices=['depth', 'interactive', 'known'], default='interactive',
                       help='Calibration mode: depth (check depth accuracy), interactive (measure between points), known (measure known object)')
    
    args = parser.parse_args()
    
    if args.mode == 'depth':
        check_depth_accuracy()
    elif args.mode == 'interactive':
        interactive_measurement()
    elif args.mode == 'known':
        measure_known_object()


if __name__ == "__main__":
    main()
