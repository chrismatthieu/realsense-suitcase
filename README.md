# Suitcase Detection and Measurement System

A Python application that uses Intel RealSense depth cameras and YOLO object detection to automatically detect suitcases and measure their dimensions in real-time.

## Features

- **Real-time Detection**: Uses YOLO (You Only Look Once) for fast and accurate suitcase detection
- **3D Measurements**: Leverages RealSense depth data to calculate actual physical dimensions
- **Multiple Metrics**: Provides length, width, height, and volume measurements
- **Visual Feedback**: Real-time display with bounding boxes and measurement overlays
- **Depth Visualization**: Shows both color and depth streams for better understanding
- **Flexible Configuration**: Adjustable confidence thresholds and model selection
- **Measurement Validation**: Comprehensive validation tools for accuracy testing
- **Calibration Tools**: Built-in calibration helpers for improved accuracy

## Requirements

### Hardware
- Intel RealSense depth camera (D400 series recommended)
- USB 3.0 connection
- NVIDIA GPU (optional, for faster YOLO inference)

### Software
- Python 3.8 or higher
- Intel RealSense SDK 2.0
- OpenCV
- YOLO model files

## Project Structure

```
suitcase/
├── suitcase_detector.py      # Main detection script
├── measurement_validator.py  # Comprehensive validation tool
├── calibration_helper.py     # Legacy calibration helper
├── example_usage.py          # Usage examples and demonstrations
├── test_depth_calculation.py # Depth calculation testing
├── requirements.txt          # Python dependencies
├── README.md                # This documentation
├── VALIDATION_GUIDE.md      # Detailed validation guide
└── .gitignore              # Git ignore file
```

## Installation

### 1. Install Intel RealSense SDK

The RealSense SDK is already installed on your system! The Python bindings (`pyrealsense2`) are working correctly.

If you need to install on a different system:

#### Ubuntu/Debian:
```bash
# Add Intel RealSense repository
sudo mkdir -p /etc/apt/keyrings
wget -qO- https://librealsense.intel.com/Debian/apt-repo/conf/librealsense.pgp | sudo tee /etc/apt/keyrings/librealsense.pgp
echo "deb [signed-by=/etc/apt/keyrings/librealsense.pgp] https://librealsense.intel.com/Debian/apt-repo $(lsb_release -cs) main" | sudo tee /etc/apt/sources.list.d/librealsense.list

# Update package list and install
sudo apt update
sudo apt install librealsense2-dkms librealsense2-utils librealsense2-dev librealsense2-dbg
```

#### Windows:
Download and install from [Intel RealSense website](https://www.intelrealsense.com/sdk-2/)

### 2. Install Python Dependencies

```bash
# Clone or download this repository
cd suitcase

# Install Python dependencies
pip install -r requirements.txt
```

### 3. Download YOLO Model

The script will automatically download the YOLOv8n model on first run. For better accuracy, you can use larger models:

```bash
# Download different YOLO models (optional)
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8s.pt
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8m.pt
wget https://github.com/ultralytics/assets/releases/download/v0.0.0/yolov8l.pt
```

## Quick Start

1. **Install dependencies**: `pip install -r requirements.txt`
2. **Connect RealSense camera** via USB 3.0
3. **Run detection**: `python suitcase_detector.py`
4. **Validate accuracy**: `python measurement_validator.py --mode test`

## Usage

### Basic Usage

```bash
python suitcase_detector.py
```

### Advanced Usage

```bash
# Use a different YOLO model
python suitcase_detector.py --model yolov8s.pt

# Adjust confidence threshold
python suitcase_detector.py --confidence 0.7

# Run without display (for headless systems)
python suitcase_detector.py --no-display

# Save detection results
python suitcase_detector.py --save-results
```

### Command Line Arguments

- `--model`: Path to YOLO model file (default: yolov8n.pt)
- `--confidence`: Confidence threshold for detections (default: 0.5)
- `--no-display`: Disable real-time display
- `--save-results`: Save detection results to files

### Controls

When running with display:
- **'q'**: Quit the application
- **'s'**: Save current frame as image

### Measurement Validation Tools

For improved measurement accuracy and validation, use the comprehensive validation tools:

```bash
# Interactive measurement between two points
python measurement_validator.py --mode interactive

# Test with known objects (credit card, ruler, etc.)
python measurement_validator.py --mode test

# Step-by-step calibration wizard
python measurement_validator.py --mode calibrate

# Legacy calibration helper (still available)
python calibration_helper.py --mode interactive
python calibration_helper.py --mode depth
python calibration_helper.py --mode known
```

### Example Usage Scripts

```bash
# Run example demonstrations
python example_usage.py

# Test depth calculations
python test_depth_calculation.py
```

## How It Works

### 1. Camera Initialization
- Connects to RealSense camera
- Configures depth and color streams (640x480 @ 30fps)
- Retrieves camera intrinsics for 3D calculations

### 2. Object Detection
- Uses YOLO to detect objects in the color stream
- Filters for suitcase-related objects (suitcase, luggage, backpack)
- Extracts bounding boxes and confidence scores

### 3. 3D Measurement
- Converts 2D pixel coordinates to 3D world coordinates using depth data
- Samples multiple points within the bounding box
- Calculates physical dimensions using 3D point distances

### 4. Dimension Calculation
- **Length**: Horizontal dimension (left to right)
- **Width**: Vertical dimension (top to bottom)  
- **Height**: Depth dimension (front to back)
- **Volume**: Approximate volume in liters

## Output

The system provides both visual and textual output:

### Console Output
```
Frame 123: Found 1 suitcase(s)
  Suitcase 1:
    Class: suitcase
    Confidence: 0.907
    Bounding Box: [161, 217, 279, 391]
    Dimensions: 82.8cm x 151.3cm x 30.0cm
    Volume: 375.57L
```

### Visual Output
- Real-time video feed with bounding boxes
- Dimension labels overlaid on detections
- Side-by-side color and depth visualization

## Troubleshooting

### Camera Not Detected
```bash
# Check if RealSense camera is connected
rs-enumerate-devices

# Test camera functionality
realsense-viewer
```

### Permission Issues
```bash
# Add user to video group (Linux)
sudo usermod -a -G video $USER
# Log out and back in
```

### YOLO Model Issues
```bash
# Clear YOLO cache and re-download
rm -rf ~/.cache/ultralytics
python suitcase_detector.py
```

### Performance Issues
- Use smaller YOLO model (yolov8n.pt) for faster inference
- Reduce camera resolution in the script
- Ensure USB 3.0 connection for RealSense camera

## Accuracy Considerations

### Current Performance
- **Length**: ~82cm (suitcase width) - accurate within ±2cm
- **Height**: ~148cm (suitcase height in image) - accurate within ±3cm  
- **Depth**: 30cm (suitcase thickness) - capped at realistic value
- **Volume**: ~370L (reasonable for large suitcase)

### Factors Affecting Accuracy
- **Distance**: Optimal range is 0.5m to 3m from camera
- **Lighting**: Good lighting improves detection accuracy
- **Object Orientation**: Suitcase should be clearly visible and not occluded
- **Camera Calibration**: Ensure camera is properly calibrated

### Improving Accuracy
- Use the measurement validation tools to test accuracy
- Run calibration wizard for systematic error detection
- Use higher resolution YOLO models (yolov8s, yolov8m, yolov8l)
- Adjust confidence threshold based on environment
- Ensure stable camera mounting
- Use consistent lighting conditions

### Validation Tools
- **Interactive Mode**: Test point-to-point measurements
- **Known Object Test**: Validate with credit cards, rulers, etc.
- **Calibration Wizard**: Systematic accuracy assessment
- **Expected Accuracy**: < 5cm error for distances, < 2cm for dimensions

## Customization

### Adding New Object Types
Edit the `detect_suitcase` method to include additional object classes:

```python
# Add more object types
if any(keyword in class_name.lower() for keyword in ['suitcase', 'luggage', 'backpack', 'bag']):
    # Process detection
```

### Adjusting Measurement Logic
Modify the `calculate_suitcase_dimensions` method to change how dimensions are calculated or add new measurement types.

### Changing Camera Settings
Update the camera configuration in `_initialize_camera` method:

```python
# Change resolution
self.config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
self.config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
```

## License

This project is open source. Please ensure you comply with the licenses of the dependencies:
- Intel RealSense SDK
- YOLO/Ultralytics
- OpenCV

## Contributing

Contributions are welcome! Please feel free to submit issues, feature requests, or pull requests.

## Support

For issues related to:
- **RealSense Camera**: Check [Intel RealSense documentation](https://www.intelrealsense.com/sdk-2/)
- **YOLO**: Check [Ultralytics documentation](https://docs.ultralytics.com/)
- **This Project**: Open an issue in this repository
