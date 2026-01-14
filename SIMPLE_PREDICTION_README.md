# 🔥 Forest Fire Detection System - Simple GUI

A modern, beautiful, and user-friendly GUI application for forest fire detection using AI technology.

## ✨ Features

### 🎨 Modern Design
- **Dark Theme**: Eye-friendly dark interface with gradient effects
- **Animated Elements**: Smooth progress bars and hover effects
- **Modern Cards**: Clean card-based layout for better organization
- **Responsive Design**: Adapts to different screen sizes

### 🤖 AI-Powered Detection
- **ResNet50 Architecture**: State-of-the-art deep learning model
- **Real-time Analysis**: Fast image processing and prediction
- **Confidence Scoring**: Visual confidence indicators with percentages
- **Multiple Formats**: Support for JPG, PNG, BMP, TIFF images

### 📊 Analysis Features
- **Visual Results**: Clear fire/safe indicators with confidence levels
- **Progress Visualization**: Animated progress bars for probabilities
- **Prediction History**: Track all your analyses with timestamps
- **Export Functionality**: Save results to JSON or CSV formats

### 🎯 User Experience
- **Drag & Drop**: Easy image selection (click to browse)
- **One-Click Analysis**: Simple predict button
- **Clear Results**: Easy-to-understand fire detection results
- **Statistics**: Real-time analysis statistics

## 🚀 Quick Start

### 1. Install Requirements
```bash
pip install tensorflow opencv-python pillow numpy
```

### 2. Run the Application
```bash
python run_prediction_simple.py
```

### 3. Load Your Model
- Click "📁 Load Model" to load your trained weights
- Or click "🏗️ Use Default" for basic functionality

### 4. Analyze Images
- Click "📷 Select Image" to choose your image
- Click "🔍 Analyze" to detect fire
- View results with confidence scores

## 📋 System Requirements

- **Python**: 3.7 or higher
- **RAM**: 4GB minimum (8GB recommended)
- **Storage**: 2GB free space for models
- **OS**: Windows, macOS, or Linux

## 🎮 How to Use

### Loading a Model
1. **Trained Model**: Click "📁 Load Model" and select your `.h5` weights file
2. **Default Model**: Click "🏗️ Use Default" to use ImageNet pretrained model (less accurate)

### Analyzing Images
1. **Select Image**: Click "📷 Select Image" or drag & drop
2. **Run Analysis**: Click "🔍 Analyze" button
3. **View Results**: See fire detection results with confidence scores

### Understanding Results
- **🔥 FIRE DETECTED**: Red indicator means fire is detected
- **✅ SAFE - NO FIRE**: Green indicator means no fire detected
- **Confidence**: Percentage showing model's certainty
- **Progress Bars**: Visual representation of probabilities

### Managing History
- **View History**: All analyses are automatically saved
- **Export Data**: Click "📋 Export" to save results
- **Clear History**: Click "🗑️ Clear" to reset

## 🎨 Interface Guide

### Header Section
- **Title**: Application name with fire emoji
- **Status Indicator**: Shows model loading status
  - 🔴 Red: No model loaded
  - 🟡 Yellow: Default model (limited accuracy)
  - 🟢 Green: Trained model ready

### Left Panel - Image Analysis
- **Model Controls**: Load trained weights or use default
- **Image Controls**: Select, analyze, and clear images
- **Image Display**: Preview of selected image

### Right Panel - Results
- **Analysis Results**: Fire detection outcome
- **Confidence Bars**: Visual probability indicators
- **Recent History**: List of all analyses
- **Statistics**: Summary of predictions

## 🔧 Troubleshooting

### Common Issues

**Model Loading Fails**
- Ensure the `.h5` file is a valid Keras model
- Check file permissions
- Verify model architecture compatibility

**Image Won't Load**
- Supported formats: JPG, JPEG, PNG, BMP, TIFF
- Check file isn't corrupted
- Ensure sufficient disk space

**Slow Predictions**
- Close other applications to free RAM
- Use smaller images (will be resized automatically)
- Consider using GPU acceleration

**Application Won't Start**
- Run `python run_prediction_simple.py` to see error messages
- Check all dependencies are installed
- Verify Python version (3.7+)

### Performance Tips
- **GPU Acceleration**: Install `tensorflow-gpu` for faster predictions
- **Image Size**: Larger images take longer to process
- **Memory**: Close unused applications for better performance

## 📁 File Structure

```
forest-fire-detection/
├── forest_fire_prediction_simple.py    # Main GUI application
├── run_prediction_simple.py            # Application launcher
├── SIMPLE_PREDICTION_README.md         # This documentation
├── requirements_prediction.txt         # Python dependencies
└── models/                             # Your trained models (optional)
    └── your_model.h5
```

## 🎯 Model Information

### Architecture
- **Base Model**: ResNet50 (ImageNet pretrained)
- **Input Size**: 224×224×3 pixels
- **Output**: 2 classes (Fire, No Fire)
- **Fine-tuning**: Last 30 layers trainable

### Expected Performance
- **Accuracy**: 90%+ with proper training data
- **Speed**: ~0.1-0.5 seconds per image
- **Memory**: ~2GB RAM usage

## 🤝 Support

### Getting Help
1. Check this README for common solutions
2. Verify all requirements are installed
3. Test with sample images first
4. Check console output for error messages

### Best Practices
- Use high-quality, clear images
- Ensure good lighting in photos
- Test with various fire/no-fire scenarios
- Keep model files in a dedicated folder

## 🎉 Tips for Best Results

### Image Quality
- **Resolution**: Higher resolution = better accuracy
- **Lighting**: Good lighting improves detection
- **Angle**: Clear view of the scene works best
- **Focus**: Sharp, in-focus images preferred

### Model Usage
- **Trained Weights**: Always use properly trained models
- **Regular Updates**: Retrain with new data periodically
- **Validation**: Test on known fire/no-fire images first

---

**🔥 Happy Fire Detection!** 

This application combines the power of AI with an intuitive interface to help you detect forest fires quickly and accurately.