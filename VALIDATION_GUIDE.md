# Measurement Validation Guide

This guide helps you validate and improve the accuracy of your suitcase detection measurements.

## Quick Start

### 1. Interactive Measurement Tool
```bash
python measurement_validator.py --mode interactive
```
- Click two points to measure distance between them
- Press 'b' to measure bounding box dimensions
- Press 's' to save measurements
- Press 'r' to reset
- Press 'q' to quit

### 2. Known Object Test
```bash
python measurement_validator.py --mode test
```
- Place known objects (credit card, ruler, etc.) at the center
- Press 't' to test measurements
- Compare with expected dimensions

### 3. Calibration Wizard
```bash
python measurement_validator.py --mode calibrate
```
- Step-by-step calibration at different distances
- Helps identify systematic errors
- Provides accuracy assessment

## Validation Objects

### Standard Test Objects
| Object | Dimensions | Use Case |
|--------|------------|----------|
| Credit Card | 8.5cm × 5.4cm | Small object test |
| US Dollar Bill | 15.6cm × 6.6cm | Medium object test |
| A4 Paper | 21cm × 29.7cm | Large object test |
| Ruler | 30cm | Distance validation |

### Optimal Test Conditions
- **Distance**: 0.5m to 3m from camera
- **Lighting**: Good, even lighting
- **Background**: Contrasting background
- **Stability**: Stable camera and object position

## Expected Accuracy

### Good Performance
- **Distance error**: < 5cm
- **Dimension error**: < 2cm for objects > 20cm
- **Consistency**: < 1cm variation between measurements

### Acceptable Performance
- **Distance error**: < 10cm
- **Dimension error**: < 5cm for objects > 20cm
- **Consistency**: < 2cm variation

## Troubleshooting

### Large Measurement Errors
1. **Check camera distance**: Ensure object is 0.5m-3m away
2. **Verify lighting**: Good lighting improves depth accuracy
3. **Test with known objects**: Use credit card or ruler
4. **Check camera calibration**: Run calibration wizard

### Inconsistent Measurements
1. **Stabilize setup**: Secure camera and object
2. **Check depth data**: Ensure depth sensor is working
3. **Test multiple distances**: Verify accuracy across range
4. **Clean camera lenses**: Remove dust or fingerprints

### No Depth Data
1. **Check camera connection**: Ensure RealSense is connected
2. **Verify USB 3.0**: Use USB 3.0 port for best performance
3. **Test with realsense-viewer**: Verify camera functionality
4. **Check lighting**: Some depth sensors need good lighting

## Calibration Process

### Step 1: Distance Calibration
1. Place ruler at 1m from camera
2. Measure and record error
3. Repeat at 2m and 0.5m
4. Calculate average error

### Step 2: Dimension Calibration
1. Use credit card (8.5cm × 5.4cm)
2. Measure at different distances
3. Compare with expected dimensions
4. Note any systematic errors

### Step 3: Suitcase-Specific Testing
1. Use actual suitcase for testing
2. Measure known dimensions
3. Compare with detection results
4. Adjust confidence thresholds if needed

## Data Files

### measurements.json
Contains saved measurements from interactive mode:
```json
[
  {
    "type": "distance",
    "points": [[100, 200], [300, 400]],
    "distance_cm": 45.2,
    "timestamp": 1234567890
  }
]
```

### calibration.json
Contains calibration data from wizard:
```json
[
  {
    "expected_distance": 1.0,
    "measured_depth": 0.98,
    "error": 0.02
  }
]
```

## Tips for Best Results

1. **Use multiple test objects**: Test with various sizes
2. **Test at different distances**: Verify accuracy across range
3. **Check lighting conditions**: Test in different lighting
4. **Validate with real suitcases**: Test with actual use case
5. **Document results**: Keep track of accuracy improvements

## Integration with Main System

After validation, you can:
1. **Adjust confidence thresholds** in `suitcase_detector.py`
2. **Modify dimension calculation** if systematic errors found
3. **Add calibration offsets** for improved accuracy
4. **Update measurement bounds** based on validation results
