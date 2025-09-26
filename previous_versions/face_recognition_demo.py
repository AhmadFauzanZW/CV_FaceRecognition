"""
Face Recognition Demonstration System
=====================================

A comprehensive demonstration of face recognition with:
- Face registration (5-7 photos)
- Real-time face recognition 
- Liveness detection
- Professional UI for team/lecture demonstrations

Author: Face Recognition Team
Date: September 2025
Model: EfficientNet-B2 (70.08% accuracy on LFW dataset)
"""

import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b2
import numpy as np
import pickle
import os
import json
import time
import threading
from datetime import datetime
from collections import deque, defaultdict
import sqlite3
from pathlib import Path
import dlib
from scipy.spatial import distance as dist
import mediapipe as mp

class EfficientNetFaceRecognizer(nn.Module):
    """EfficientNet-B2 model for face recognition"""
    
    def __init__(self, num_classes=423, embedding_size=512):
        super().__init__()
        
        # Load pre-trained EfficientNet-B2
        self.backbone = efficientnet_b2(pretrained=True)
        
        # Get the number of features from the backbone
        # EfficientNet-B2 has 1408 features before the classifier
        num_features = 1408
        
        # Replace the classifier
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, embedding_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(embedding_size, num_classes)
        )
        
        # Feature extraction layer (remove classifier)
        self.feature_extractor = nn.Sequential(
            self.backbone.features,
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten()
        )
        
        # Embedding layer for similarity computation
        self.embedding_layer = nn.Sequential(
            nn.Linear(num_features, embedding_size),
            nn.ReLU()
        )
    
    def forward(self, x):
        """Forward pass"""
        return self.backbone(x)
    
    def extract_features(self, x):
        """Extract feature embeddings"""
        features = self.feature_extractor(x)
        embeddings = self.embedding_layer(features)
        return F.normalize(embeddings, p=2, dim=1)

class LivenessDetector:
    """Advanced liveness detection system"""
    
    def __init__(self):
        # Initialize dlib face detector and landmark predictor
        self.detector = dlib.get_frontal_face_detector()
        
        # Try to load the shape predictor
        predictor_path = "shape_predictor_68_face_landmarks.dat"
        if not os.path.exists(predictor_path):
            print("⚠️  Warning: shape_predictor_68_face_landmarks.dat not found")
            print("📥 Please download from: http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2")
            self.predictor = None
        else:
            self.predictor = dlib.shape_predictor(predictor_path)
        
        # MediaPipe for 3D face mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5
        )
        
        # Liveness parameters
        self.EYE_AR_THRESH = 0.25
        self.EYE_AR_CONSEC_FRAMES = 2
        self.blink_counter = 0
        self.total_blinks = 0
        self.frame_buffer = deque(maxlen=10)
        
        # Head pose tracking
        self.head_poses = deque(maxlen=5)
        
    def eye_aspect_ratio(self, eye):
        """Calculate eye aspect ratio for blink detection"""
        if len(eye) != 6:
            return 0
        
        # Vertical distances
        A = dist.euclidean(eye[1], eye[5])
        B = dist.euclidean(eye[2], eye[4])
        
        # Horizontal distance  
        C = dist.euclidean(eye[0], eye[3])
        
        if C == 0:
            return 0
        
        # Eye aspect ratio
        ear = (A + B) / (2.0 * C)
        return ear
    
    def detect_blinks(self, frame):
        """Detect blinks in frame"""
        if self.predictor is None:
            return 0.3, self.total_blinks  # Return neutral values
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.detector(gray)
        
        for face in faces:
            landmarks = self.predictor(gray, face)
            landmarks = self.shape_to_np(landmarks)
            
            # Extract eye coordinates
            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            
            # Calculate eye aspect ratios
            left_ear = self.eye_aspect_ratio(left_eye)
            right_ear = self.eye_aspect_ratio(right_eye)
            
            # Average the eye aspect ratio
            ear = (left_ear + right_ear) / 2.0
            
            # Check for blink
            if ear < self.EYE_AR_THRESH:
                self.blink_counter += 1
            else:
                if self.blink_counter >= self.EYE_AR_CONSEC_FRAMES:
                    self.total_blinks += 1
                self.blink_counter = 0
            
            return ear, self.total_blinks
        
        return 0.3, self.total_blinks
    
    def analyze_3d_structure(self, frame):
        """Analyze 3D facial structure"""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            landmarks = results.multi_face_landmarks[0]
            
            # Extract key 3D points
            face_3d = []
            for idx in [33, 263, 1, 61, 291, 199]:  # Key facial points
                if idx < len(landmarks.landmark):
                    lm = landmarks.landmark[idx]
                    x = int(lm.x * frame.shape[1])
                    y = int(lm.y * frame.shape[0])
                    z = lm.z * 1000  # Scale Z coordinate
                    face_3d.append([x, y, z])
            
            if len(face_3d) >= 4:
                face_3d = np.array(face_3d)
                depth_variance = np.var(face_3d[:, 2])
                
                return {
                    'depth_variance': depth_variance,
                    'is_3d': depth_variance > 100,
                    'confidence': min(depth_variance / 500, 1.0)
                }
        
        return {'depth_variance': 0, 'is_3d': False, 'confidence': 0.0}
    
    def detect_texture_patterns(self, face_region):
        """Simple texture analysis for spoofing detection"""
        if face_region is None or face_region.size == 0:
            return {'is_real_texture': False, 'confidence': 0.0}
        
        # Convert to grayscale
        gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
        
        # Calculate texture uniformity using Laplacian variance
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        
        # Real skin typically has more texture variation
        is_real = laplacian_var > 100
        confidence = min(laplacian_var / 500, 1.0)
        
        return {
            'laplacian_variance': laplacian_var,
            'is_real_texture': is_real,
            'confidence': confidence
        }
    
    def calculate_liveness_score(self, frame, face_region=None):
        """Calculate overall liveness score"""
        scores = []
        details = {}
        
        # Blink detection
        ear, blinks = self.detect_blinks(frame)
        blink_score = min(blinks * 0.3, 1.0) if blinks > 0 else 0.5
        scores.append(blink_score)
        details['blinks'] = blinks
        details['ear'] = ear
        
        # 3D structure analysis
        structure_analysis = self.analyze_3d_structure(frame)
        structure_score = structure_analysis['confidence']
        scores.append(structure_score)
        details['3d_structure'] = structure_analysis
        
        # Texture analysis (if face region available)
        if face_region is not None:
            texture_analysis = self.detect_texture_patterns(face_region)
            texture_score = texture_analysis['confidence']
            scores.append(texture_score)
            details['texture'] = texture_analysis
        
        # Calculate final score
        overall_score = sum(scores) / len(scores) if scores else 0.0
        is_live = overall_score > 0.6
        
        return {
            'is_live': is_live,
            'confidence': overall_score,
            'details': details
        }
    
    def shape_to_np(self, shape, dtype="int"):
        """Convert dlib shape to numpy array"""
        coords = np.zeros((68, 2), dtype=dtype)
        for i in range(0, 68):
            coords[i] = (shape.part(i).x, shape.part(i).y)
        return coords
    
    def reset_counters(self):
        """Reset liveness detection counters"""
        self.blink_counter = 0
        self.total_blinks = 0

class FaceDatabase:
    """Database for storing registered faces"""
    
    def __init__(self, db_path="face_database.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize SQLite database"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS registered_faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                embedding BLOB NOT NULL,
                photos_count INTEGER NOT NULL,
                registration_date TEXT NOT NULL,
                last_recognized TEXT,
                recognition_count INTEGER DEFAULT 0
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def register_face(self, name, embeddings):
        """Register a new face with multiple embeddings"""
        # Average the embeddings from multiple photos
        avg_embedding = np.mean(embeddings, axis=0)
        embedding_blob = pickle.dumps(avg_embedding)
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO registered_faces 
                (name, embedding, photos_count, registration_date)
                VALUES (?, ?, ?, ?)
            ''', (name, embedding_blob, len(embeddings), datetime.now().isoformat()))
            
            conn.commit()
            return True
        except Exception as e:
            print(f"Error registering face: {e}")
            return False
        finally:
            conn.close()
    
    def get_all_embeddings(self):
        """Get all registered face embeddings"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT name, embedding FROM registered_faces')
        results = cursor.fetchall()
        conn.close()
        
        embeddings = {}
        for name, embedding_blob in results:
            embeddings[name] = pickle.loads(embedding_blob)
        
        return embeddings
    
    def update_recognition(self, name):
        """Update recognition statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE registered_faces 
            SET last_recognized = ?, recognition_count = recognition_count + 1
            WHERE name = ?
        ''', (datetime.now().isoformat(), name))
        
        conn.commit()
        conn.close()
    
    def get_statistics(self):
        """Get database statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*), AVG(photos_count), SUM(recognition_count) FROM registered_faces')
        count, avg_photos, total_recognitions = cursor.fetchone()
        
        cursor.execute('SELECT name, recognition_count FROM registered_faces ORDER BY recognition_count DESC LIMIT 5')
        top_recognized = cursor.fetchall()
        
        conn.close()
        
        return {
            'total_faces': count or 0,
            'avg_photos_per_person': avg_photos or 0,
            'total_recognitions': total_recognitions or 0,
            'top_recognized': top_recognized or []
        }

class FaceRecognitionDemo:
    """Main face recognition demonstration system"""
    
    def __init__(self, model_path="saved_models/best_model_efficientnet_b2.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {self.device}")
        
        # Initialize model
        self.model = None
        self.load_model(model_path)
        
        # Initialize components
        self.liveness_detector = LivenessDetector()
        self.face_database = FaceDatabase()
        
        # Face detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Image preprocessing
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Recognition parameters
        self.similarity_threshold = 0.7
        self.recognition_buffer = deque(maxlen=5)
        
        # UI state
        self.mode = "recognition"  # "recognition" or "registration"
        self.registration_name = ""
        self.registration_photos = []
        self.required_photos = 5
        
        # Statistics
        self.stats = defaultdict(int)
        self.start_time = time.time()
        
    def load_model(self, model_path):
        """Load the trained EfficientNet-B2 model"""
        if not os.path.exists(model_path):
            print(f"❌ Model not found at {model_path}")
            print("🔧 Please ensure the model file exists")
            return
        
        try:
            self.model = EfficientNetFaceRecognizer(num_classes=423)
            
            # Load state dict
            checkpoint = torch.load(model_path, map_location=self.device)
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model.to(self.device)
            self.model.eval()
            
            print(f"✅ Model loaded successfully from {model_path}")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            self.model = None
    
    def detect_faces(self, frame):
        """Detect faces in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        return faces
    
    def extract_face_embedding(self, face_image):
        """Extract face embedding using the trained model"""
        if self.model is None:
            return None
        
        try:
            # Preprocess image
            input_tensor = self.transform(face_image).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                embedding = self.model.extract_features(input_tensor)
                return embedding.cpu().numpy().flatten()
        
        except Exception as e:
            print(f"Error extracting embedding: {e}")
            return None
    
    def recognize_face(self, face_embedding):
        """Recognize face from embedding"""
        if face_embedding is None:
            return None, 0.0
        
        registered_embeddings = self.face_database.get_all_embeddings()
        
        if not registered_embeddings:
            return None, 0.0
        
        best_match = None
        best_similarity = 0.0
        
        for name, registered_embedding in registered_embeddings.items():
            # Calculate cosine similarity
            similarity = np.dot(face_embedding, registered_embedding) / (
                np.linalg.norm(face_embedding) * np.linalg.norm(registered_embedding)
            )
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = name
        
        # Check if similarity meets threshold
        if best_similarity >= self.similarity_threshold:
            return best_match, best_similarity
        
        return None, best_similarity
    
    def register_face_photos(self, name, photos):
        """Register face with multiple photos"""
        embeddings = []
        
        for photo in photos:
            embedding = self.extract_face_embedding(photo)
            if embedding is not None:
                embeddings.append(embedding)
        
        if len(embeddings) >= 3:  # Minimum 3 good embeddings
            success = self.face_database.register_face(name, embeddings)
            return success, len(embeddings)
        
        return False, len(embeddings)
    
    def draw_interface(self, frame):
        """Draw user interface on frame"""
        height, width = frame.shape[:2]
        
        # Create overlay
        overlay = frame.copy()
        
        # Top bar
        cv2.rectangle(overlay, (0, 0), (width, 80), (0, 0, 0), -1)
        
        # Mode indicator
        mode_text = f"Mode: {self.mode.upper()}"
        cv2.putText(overlay, mode_text, (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        
        # Statistics
        stats = self.face_database.get_statistics()
        stats_text = f"Registered: {stats['total_faces']} | Recognitions: {stats['total_recognitions']}"
        cv2.putText(overlay, stats_text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Device info
        device_text = f"Device: {self.device}"
        cv2.putText(overlay, device_text, (width - 200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Registration mode info
        if self.mode == "registration" and self.registration_name:
            reg_info = f"Registering: {self.registration_name} ({len(self.registration_photos)}/{self.required_photos})"
            cv2.putText(overlay, reg_info, (20, height - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Progress bar
            progress = len(self.registration_photos) / self.required_photos
            bar_width = 300
            bar_height = 20
            bar_x = 20
            bar_y = height - 20
            
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height), (50, 50, 50), -1)
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + bar_height), (0, 255, 255), -1)
        
        # Instructions
        if self.mode == "recognition":
            instructions = [
                "Press 'r' to start registration",
                "Press 'q' to quit",
                "Press 's' to show statistics"
            ]
        else:
            instructions = [
                "Press 'c' to capture photo",
                "Press 'f' to finish registration", 
                "Press 'esc' to cancel"
            ]
        
        for i, instruction in enumerate(instructions):
            cv2.putText(overlay, instruction, (width - 300, height - 60 + i * 20), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Blend overlay
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        return frame
    
    def process_frame(self, frame):
        """Process a single frame"""
        processed_frame = frame.copy()
        
        # Detect faces
        faces = self.detect_faces(frame)
        
        for (x, y, w, h) in faces:
            # Extract face region
            face_region = frame[y:y+h, x:x+w]
            
            if face_region.size == 0:
                continue
            
            # Liveness detection
            liveness_result = self.liveness_detector.calculate_liveness_score(frame, face_region)
            
            # Draw face rectangle
            color = (0, 255, 0) if liveness_result['is_live'] else (0, 0, 255)
            cv2.rectangle(processed_frame, (x, y), (x+w, y+h), color, 2)
            
            # Process based on mode
            if self.mode == "recognition" and liveness_result['is_live']:
                # Face recognition
                face_embedding = self.extract_face_embedding(face_region)
                name, similarity = self.recognize_face(face_embedding)
                
                if name:
                    # Update recognition buffer for stability
                    self.recognition_buffer.append((name, similarity))
                    
                    # Get most common recognition in buffer
                    if len(self.recognition_buffer) >= 3:
                        names = [n for n, s in self.recognition_buffer]
                        most_common = max(set(names), key=names.count)
                        
                        if names.count(most_common) >= 2:  # Stable recognition
                            self.face_database.update_recognition(most_common)
                            
                            # Display recognition result
                            avg_similarity = np.mean([s for n, s in self.recognition_buffer if n == most_common])
                            text = f"{most_common} ({avg_similarity:.2f})"
                            cv2.putText(processed_frame, text, (x, y-10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                else:
                    cv2.putText(processed_frame, f"Unknown ({similarity:.2f})", (x, y-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Display liveness status
            liveness_text = f"Live: {liveness_result['confidence']:.2f}"
            cv2.putText(processed_frame, liveness_text, (x, y+h+20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
            
            # Display liveness details
            if 'details' in liveness_result:
                details = liveness_result['details']
                if 'blinks' in details:
                    blink_text = f"Blinks: {details['blinks']}"
                    cv2.putText(processed_frame, blink_text, (x, y+h+40),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return processed_frame
    
    def start_registration(self, name):
        """Start face registration process"""
        self.mode = "registration"
        self.registration_name = name
        self.registration_photos = []
        self.liveness_detector.reset_counters()
        print(f"📷 Starting registration for: {name}")
    
    def capture_registration_photo(self, frame):
        """Capture photo for registration"""
        faces = self.detect_faces(frame)
        
        if len(faces) == 1:  # Exactly one face
            x, y, w, h = faces[0]
            face_region = frame[y:y+h, x:x+w]
            
            # Check liveness
            liveness_result = self.liveness_detector.calculate_liveness_score(frame, face_region)
            
            if liveness_result['is_live'] and liveness_result['confidence'] > 0.6:
                self.registration_photos.append(face_region)
                print(f"📸 Captured photo {len(self.registration_photos)}/{self.required_photos}")
                return True
            else:
                print("❌ Liveness check failed - please look directly at camera")
        else:
            print("❌ Please ensure exactly one face is visible")
        
        return False
    
    def finish_registration(self):
        """Finish face registration process"""
        if len(self.registration_photos) >= 3:
            success, embedding_count = self.register_face_photos(
                self.registration_name, self.registration_photos
            )
            
            if success:
                print(f"✅ Successfully registered {self.registration_name} with {embedding_count} photos")
            else:
                print(f"❌ Failed to register {self.registration_name}")
            
            # Reset registration state
            self.mode = "recognition"
            self.registration_name = ""
            self.registration_photos = []
            
            return success
        else:
            print(f"❌ Need at least 3 photos, only have {len(self.registration_photos)}")
            return False
    
    def show_statistics(self):
        """Display system statistics"""
        stats = self.face_database.get_statistics()
        
        print("\n" + "="*50)
        print("📊 FACE RECOGNITION SYSTEM STATISTICS")
        print("="*50)
        print(f"👥 Total registered faces: {stats['total_faces']}")
        print(f"📷 Average photos per person: {stats['avg_photos_per_person']:.1f}")
        print(f"🔍 Total recognitions: {stats['total_recognitions']}")
        print(f"⏱️  Runtime: {time.time() - self.start_time:.1f} seconds")
        
        if stats['top_recognized']:
            print("\n🏆 Most recognized faces:")
            for name, count in stats['top_recognized']:
                print(f"   • {name}: {count} recognitions")
        
        print("="*50 + "\n")
    
    def run_demo(self):
        """Run the face recognition demonstration"""
        print("\n" + "="*60)
        print("🎯 FACE RECOGNITION DEMONSTRATION SYSTEM")
        print("="*60)
        print("🤖 Model: EfficientNet-B2 (70.08% accuracy on LFW)")
        print(f"🖥️  Device: {self.device}")
        print("🔴 Starting camera...")
        
        # Initialize camera
        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        
        if not cap.isOpened():
            print("❌ Error: Could not open camera")
            return
        
        print("✅ Camera initialized successfully")
        print("\n📋 CONTROLS:")
        print("   • 'r' - Start registration")
        print("   • 'c' - Capture registration photo")
        print("   • 'f' - Finish registration")
        print("   • 's' - Show statistics")
        print("   • 'q' - Quit demo")
        print("   • ESC - Cancel registration")
        
        frame_count = 0
        fps_start_time = time.time()
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("❌ Error reading frame")
                    break
                
                frame_count += 1
                
                # Process frame
                processed_frame = self.process_frame(frame)
                
                # Draw interface
                final_frame = self.draw_interface(processed_frame)
                
                # Calculate and display FPS
                if frame_count % 30 == 0:
                    fps = 30 / (time.time() - fps_start_time)
                    fps_start_time = time.time()
                else:
                    fps = 0
                
                if fps > 0:
                    cv2.putText(final_frame, f"FPS: {fps:.1f}", (final_frame.shape[1] - 100, 60),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                
                # Display frame
                cv2.imshow('Face Recognition Demo', final_frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
                    print("\n👋 Stopping demo...")
                    break
                elif key == ord('r') and self.mode == "recognition":
                    name = input("\nEnter name for registration: ").strip()
                    if name:
                        self.start_registration(name)
                elif key == ord('c') and self.mode == "registration":
                    self.capture_registration_photo(frame)
                elif key == ord('f') and self.mode == "registration":
                    self.finish_registration()
                elif key == ord('s'):
                    self.show_statistics()
                elif key == 27:  # ESC key
                    if self.mode == "registration":
                        print("❌ Registration cancelled")
                        self.mode = "recognition"
                        self.registration_name = ""
                        self.registration_photos = []
        
        except KeyboardInterrupt:
            print("\n⏹️  Demo interrupted by user")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Demo ended successfully")

def main():
    """Main function to run the demonstration"""
    print("🚀 Initializing Face Recognition Demo System...")
    
    # Check for required files
    model_path = "saved_models/best_model_efficientnet_b2.pth"
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        print("🔧 Please ensure you have the trained model file")
        return
    
    try:
        # Create demo instance
        demo = FaceRecognitionDemo(model_path)
        
        if demo.model is None:
            print("❌ Failed to initialize model")
            return
        
        # Run demonstration
        demo.run_demo()
        
    except Exception as e:
        print(f"❌ Error running demo: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()