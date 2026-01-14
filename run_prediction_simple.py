#!/usr/bin/env python3
"""
🔥 Forest Fire Detection System - Simple Prediction GUI
=====================================================

A modern, beautiful GUI for forest fire detection using AI.

Features:
- Modern dark theme with gradient effects
- Real-time fire detection
- Confidence visualization with animated progress bars
- Prediction history with export functionality
- Hover effects and smooth animations
- Support for multiple image formats

Usage:
    python run_prediction_simple.py

Requirements:
    - Python 3.7+
    - TensorFlow 2.x
    - OpenCV
    - PIL/Pillow
    - NumPy
    - tkinter (usually included with Python)

Author: AI Assistant
Version: 1.0
"""

import sys
import os

def check_requirements():
    """Check if all required packages are installed"""
    required_packages = [
        ('tensorflow', 'TensorFlow'),
        ('cv2', 'OpenCV'),
        ('PIL', 'Pillow'),
        ('numpy', 'NumPy')
    ]
    
    missing_packages = []
    
    for package, name in required_packages:
        try:
            __import__(package)
            print(f"✅ {name} is installed")
        except ImportError:
            missing_packages.append(name)
            print(f"❌ {name} is NOT installed")
    
    if missing_packages:
        print(f"\n🚨 Missing packages: {', '.join(missing_packages)}")
        print("\n📦 Install missing packages with:")
        print("pip install tensorflow opencv-python pillow numpy")
        return False
    
    print("\n🎉 All requirements satisfied!")
    return True

def main():
    """Main function to run the application"""
    print("🔥 Forest Fire Detection System")
    print("=" * 40)
    
    # Check requirements
    if not check_requirements():
        input("\nPress Enter to exit...")
        return
    
    try:
        # Import and run the GUI
        print("\n🚀 Starting application...")
        from forest_fire_prediction_simple import main as run_gui
        run_gui()
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure forest_fire_prediction_simple.py is in the same directory")
        input("\nPress Enter to exit...")
        
    except Exception as e:
        print(f"❌ Error starting application: {e}")
        input("\nPress Enter to exit...")

if __name__ == "__main__":
    main()