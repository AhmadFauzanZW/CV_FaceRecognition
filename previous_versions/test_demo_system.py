"""
Quick Test Script for Face Recognition Demo
==========================================

Test the face recognition demo system to ensure all components work properly.
Run this before the main demonstration.
"""

import cv2
import torch
import os
import sys
from pathlib import Path

def test_components():
    """Test all demo system components"""
    
    print("🧪 Testing Face Recognition Demo Components")
    print("=" * 50)
    
    # Test 1: Check if model file exists
    model_path = "saved_models/best_model_efficientnet_b2.pth"
    print(f"📁 Checking model file: {model_path}")
    
    if os.path.exists(model_path):
        print("✅ Model file found")
        
        # Get model size
        size_mb = os.path.getsize(model_path) / (1024 * 1024)
        print(f"   📊 Model size: {size_mb:.1f} MB")
    else:
        print("❌ Model file not found!")
        print("   🔧 Please ensure you have the trained model file")
        return False
    
    # Test 2: Check dependencies
    print(f"\n📦 Testing Dependencies:")
    
    try:
        import torch
        print(f"   ✅ PyTorch: {torch.__version__}")
        print(f"   🖥️  CUDA Available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"   🚀 GPU: {torch.cuda.get_device_name(0)}")
    except ImportError:
        print("   ❌ PyTorch not available")
        return False
    
    try:
        import cv2
        print(f"   ✅ OpenCV: {cv2.__version__}")
    except ImportError:
        print("   ❌ OpenCV not available")
        return False
    
    try:
        import dlib
        print(f"   ✅ dlib available")
    except ImportError:
        print("   ❌ dlib not available")
        return False
    
    try:
        import mediapipe as mp
        print(f"   ✅ MediaPipe: {mp.__version__}")
    except ImportError:
        print("   ❌ MediaPipe not available")
        return False
    
    # Test 3: Check landmarks file
    landmarks_path = "shape_predictor_68_face_landmarks.dat"
    print(f"\n🎯 Checking landmarks file: {landmarks_path}")
    
    if os.path.exists(landmarks_path):
        size_mb = os.path.getsize(landmarks_path) / (1024 * 1024)
        print(f"   ✅ Landmarks file found ({size_mb:.1f} MB)")
    else:
        print("   ❌ Landmarks file not found!")
        return False
    
    # Test 4: Camera test
    print(f"\n📹 Testing Camera:")
    
    cap = cv2.VideoCapture(0)
    if cap.isOpened():
        ret, frame = cap.read()
        if ret:
            print("   ✅ Camera working")
            print(f"   📐 Resolution: {frame.shape[1]}x{frame.shape[0]}")
        else:
            print("   ⚠️  Camera detected but no frame captured")
        cap.release()
    else:
        print("   ❌ Camera not accessible")
        return False
    
    # Test 5: Load model test
    print(f"\n🤖 Testing Model Loading:")
    
    try:
        # Import the demo system
        from face_recognition_demo import FaceRecognitionDemo
        
        # Create demo instance (will try to load model)
        demo = FaceRecognitionDemo(model_path)
        
        if demo.model is not None:
            print("   ✅ Model loaded successfully")
            print(f"   🎯 Device: {demo.device}")
        else:
            print("   ❌ Model loading failed")
            return False
            
    except Exception as e:
        print(f"   ❌ Error loading demo system: {e}")
        return False
    
    print(f"\n🎉 All Tests Passed!")
    print("🚀 System ready for demonstration!")
    
    return True

def quick_camera_preview():
    """Quick camera preview to test video feed"""
    
    print(f"\n📸 Quick Camera Preview (Press 'q' to exit)")
    
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    if not cap.isOpened():
        print("❌ Cannot open camera")
        return
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Add test overlay
        cv2.putText(frame, "Camera Test - Press 'q' to exit", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, f"Resolution: {frame.shape[1]}x{frame.shape[0]}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        cv2.imshow('Camera Test', frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print("✅ Camera test completed")

def main():
    """Main test function"""
    
    print("🔧 Face Recognition Demo - System Test")
    print("=" * 60)
    
    # Run component tests
    if test_components():
        
        # Ask for camera preview
        try:
            response = input("\n📹 Run camera preview test? (y/n): ").strip().lower()
            if response == 'y':
                quick_camera_preview()
        except KeyboardInterrupt:
            print("\n⏹️  Test interrupted")
        
        print(f"\n✨ Ready to run main demo!")
        print(f"🚀 Execute: python face_recognition_demo.py")
        
    else:
        print(f"\n❌ System not ready - please fix issues above")

if __name__ == "__main__":
    main()