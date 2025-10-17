#!/usr/bin/env python3
"""
Test script to verify depth calculations are working correctly
"""

import pyrealsense2 as rs
import numpy as np
import cv2
import time


def test_depth_calculation():
    """Test depth calculation with a simple object"""
    print("Testing Depth Calculation")
    print("=" * 30)
    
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
        print("Place a known object (like a credit card or ruler) in front of the camera")
        print("Press 'm' to measure, 'q' to quit")
        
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
            depth_meters = center_depth / 1000.0 if center_depth > 0 else 0
            
            # Draw crosshair
            display_image = color_image.copy()
            cv2.line(display_image, (center_x - 20, center_y), (center_x + 20, center_y), (0, 255, 0), 2)
            cv2.line(display_image, (center_x, center_y - 20), (center_x, center_y + 20), (0, 255, 0), 2)
            
            # Display depth info
            cv2.putText(display_image, f"Depth: {depth_meters:.3f}m ({center_depth}mm)", 
                       (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(display_image, "Press 'm' to measure, 'q' to quit", (10, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            cv2.imshow('Depth Test', display_image)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                # Test measurement calculation
                print(f"\nCenter depth: {depth_meters:.3f}m")
                
                # Test pixel to real-world conversion
                # For a 100-pixel wide object at this depth
                test_pixel_width = 100
                real_width_meters = (test_pixel_width * depth_meters) / intrinsics.fx
                real_width_cm = real_width_meters * 100
                
                print(f"100 pixels at {depth_meters:.3f}m depth = {real_width_cm:.1f}cm")
                
                # Test with actual bounding box
                bbox = [center_x - 50, center_y - 30, center_x + 50, center_y + 30]
                x1, y1, x2, y2 = bbox
                
                # Get corner depths
                corners = []
                for x in [x1, x2]:
                    for y in [y1, y2]:
                        if 0 <= x < depth_image.shape[1] and 0 <= y < depth_image.shape[0]:
                            depth = depth_image[y, x]
                            if depth > 0:
                                corners.append(depth / 1000.0)
                
                if corners:
                    avg_depth = np.mean(corners)
                    pixel_width = x2 - x1
                    pixel_height = y2 - y1
                    
                    real_width = (pixel_width * avg_depth) / intrinsics.fx * 100
                    real_height = (pixel_height * avg_depth) / intrinsics.fy * 100
                    
                    print(f"Bounding box {pixel_width}x{pixel_height} pixels at {avg_depth:.3f}m depth")
                    print(f"Real dimensions: {real_width:.1f}cm x {real_height:.1f}cm")
        
        pipeline.stop()
        cv2.destroyAllWindows()
        
    except Exception as e:
        print(f"Error: {e}")
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    test_depth_calculation()
