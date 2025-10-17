#!/usr/bin/env python3
"""
Example usage of the SuitcaseDetector class
Demonstrates how to use the detector programmatically
"""

from suitcase_detector import SuitcaseDetector
import cv2
import time


def single_frame_detection():
    """Example: Detect suitcases in a single frame"""
    print("Single Frame Detection Example")
    print("=" * 40)
    
    # Initialize detector
    detector = SuitcaseDetector(confidence_threshold=0.6)
    
    try:
        # Get a single frame
        color_image, depth_image = detector.get_frames()
        
        if color_image is not None and depth_image is not None:
            # Detect suitcases
            detections = detector.detect_suitcase(color_image)
            
            if detections:
                print(f"Found {len(detections)} suitcase(s)")
                
                # Calculate dimensions for each detection
                for i, detection in enumerate(detections):
                    dimensions = detector.calculate_suitcase_dimensions(
                        detection['bbox'], depth_image
                    )
                    
                    print(f"\nSuitcase {i+1}:")
                    print(f"  Class: {detection['class_name']}")
                    print(f"  Confidence: {detection['confidence']:.3f}")
                    print(f"  Bounding Box: {detection['bbox']}")
                    print(f"  Dimensions: {dimensions['length']:.1f}cm x {dimensions['width']:.1f}cm x {dimensions['height']:.1f}cm")
                    print(f"  Volume: {dimensions['volume']:.2f}L")
                
                # Draw and save results
                result_image = detector.draw_detection_results(color_image, detections, [detector.calculate_suitcase_dimensions(d['bbox'], depth_image) for d in detections])
                cv2.imwrite('single_frame_result.jpg', result_image)
                print(f"\nResult saved as 'single_frame_result.jpg'")
            else:
                print("No suitcases detected in this frame")
        else:
            print("Failed to get frames from camera")
    
    finally:
        detector.cleanup()


def continuous_monitoring():
    """Example: Monitor for suitcases and log measurements"""
    print("Continuous Monitoring Example")
    print("=" * 40)
    
    detector = SuitcaseDetector(confidence_threshold=0.5)
    
    try:
        print("Starting continuous monitoring...")
        print("Press Ctrl+C to stop")
        
        frame_count = 0
        detection_count = 0
        
        while True:
            color_image, depth_image = detector.get_frames()
            
            if color_image is not None and depth_image is not None:
                detections = detector.detect_suitcase(color_image)
                
                if detections:
                    detection_count += 1
                    print(f"\n[{time.strftime('%H:%M:%S')}] Frame {frame_count}: {len(detections)} suitcase(s) detected")
                    
                    for i, detection in enumerate(detections):
                        dimensions = detector.calculate_suitcase_dimensions(
                            detection['bbox'], depth_image
                        )
                        
                        print(f"  Suitcase {i+1}: {dimensions['length']:.1f}x{dimensions['width']:.1f}x{dimensions['height']:.1f}cm, {dimensions['volume']:.2f}L")
                
                frame_count += 1
                
                # Small delay to prevent overwhelming the system
                time.sleep(0.1)
    
    except KeyboardInterrupt:
        print(f"\nMonitoring stopped. Processed {frame_count} frames, detected suitcases in {detection_count} frames.")
    
    finally:
        detector.cleanup()


def measurement_accuracy_test():
    """Example: Test measurement accuracy with known objects"""
    print("Measurement Accuracy Test")
    print("=" * 40)
    
    detector = SuitcaseDetector(confidence_threshold=0.4)
    
    try:
        print("Place a suitcase in front of the camera...")
        print("Press Enter when ready, or 'q' to quit")
        
        while True:
            user_input = input().strip().lower()
            if user_input == 'q':
                break
            
            color_image, depth_image = detector.get_frames()
            
            if color_image is not None and depth_image is not None:
                detections = detector.detect_suitcase(color_image)
                
                if detections:
                    for i, detection in enumerate(detections):
                        dimensions = detector.calculate_suitcase_dimensions(
                            detection['bbox'], depth_image
                        )
                        
                        print(f"\nSuitcase {i+1} measurements:")
                        print(f"  Length: {dimensions['length']:.1f} cm")
                        print(f"  Width:  {dimensions['width']:.1f} cm")
                        print(f"  Height: {dimensions['height']:.1f} cm")
                        print(f"  Volume: {dimensions['volume']:.2f} L")
                        print(f"  Confidence: {detection['confidence']:.3f}")
                else:
                    print("No suitcases detected. Try adjusting the camera position or lighting.")
            
            print("\nPress Enter to measure again, or 'q' to quit")
    
    finally:
        detector.cleanup()


def main():
    """Main function to run examples"""
    print("Suitcase Detector Examples")
    print("=" * 50)
    print("1. Single frame detection")
    print("2. Continuous monitoring")
    print("3. Measurement accuracy test")
    print("4. Exit")
    
    while True:
        try:
            choice = input("\nSelect an example (1-4): ").strip()
            
            if choice == '1':
                single_frame_detection()
            elif choice == '2':
                continuous_monitoring()
            elif choice == '3':
                measurement_accuracy_test()
            elif choice == '4':
                print("Goodbye!")
                break
            else:
                print("Invalid choice. Please select 1-4.")
        
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")


if __name__ == "__main__":
    main()
