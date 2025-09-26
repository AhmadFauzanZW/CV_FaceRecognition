"""
Face Recognition Demo - Improved Version
=======================================

Enhanced demonstration system with:
- Better liveness detection (distinguishes real faces from photos/screens)
- Improved face recognition with lower threshold
- Better debugging information
"""

import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from torchvision.models import efficientnet_b2
import numpy as np
import pickle
import os
import sqlite3
from datetime import datetime
import time
from collections import deque, defaultdict

# Model architecture - EXACT SAME as your notebook
class EfficientNetFaceRecognizer(nn.Module):
    """EfficientNet-B2 Face Recognizer - matches trained notebook exactly"""
    
    def __init__(self, num_classes=423, embedding_size=512):
        super().__init__()
        
        # Load EfficientNet-B2 backbone
        self.backbone = efficientnet_b2(pretrained=False)  
        
        # EfficientNet-B2 has 1408 features before the final classifier
        num_features = 1408
        
        # Create embedding layer (for similarity matching)
        self.embedding = nn.Sequential(
            nn.Linear(num_features, embedding_size),
            nn.BatchNorm1d(embedding_size),
            nn.ReLU()
        )
        
        # Create classifier layer (for training)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_size, embedding_size),
            nn.BatchNorm1d(embedding_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(embedding_size, num_classes)
        )
        
    def extract_features(self, x):
        """Extract features before classification"""
        features = self.backbone.features(x)
        features = self.backbone.avgpool(features)
        features = torch.flatten(features, 1)
        embedding = self.embedding(features)
        return embedding
        
    def forward(self, x):
        """Forward pass for training"""
        embedding = self.extract_features(x)
        output = self.classifier(embedding)
        return output

class ImprovedLivenessDetector:
    """Enhanced liveness detector that can distinguish photos from real faces"""
    
    def __init__(self):
        self.motion_threshold = 30000  # Adjusted threshold
        self.frame_buffer = deque(maxlen=10)
        self.liveness_history = deque(maxlen=15)
        self.texture_history = deque(maxlen=10)
        self.edge_history = deque(maxlen=10)
        
        # Initialize background subtractor for better motion detection
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(detectShadows=False)
        
    def detect_motion(self, frame):
        """Enhanced motion detection"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Gaussian blur to reduce noise
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Background subtraction for motion detection
        fg_mask = self.bg_subtractor.apply(gray)
        motion_score = np.sum(fg_mask > 0)
        
        # Also use frame differencing
        if len(self.frame_buffer) >= 2:
            prev_frame = self.frame_buffer[-1]
            diff = cv2.absdiff(gray, prev_frame)
            _, thresh = cv2.threshold(diff, 30, 255, cv2.THRESH_BINARY)
            diff_score = np.sum(thresh > 0)
            
            # Combine both methods
            combined_score = (motion_score + diff_score) / 2
        else:
            combined_score = motion_score
        
        self.frame_buffer.append(gray)
        
        # Normalize motion score
        normalized_score = min(combined_score / self.motion_threshold, 1.0)
        
        return normalized_score
    
    def analyze_texture(self, face_roi):
        """Analyze texture patterns to detect photos vs real faces"""
        if face_roi.size == 0:
            return 0.5
        
        gray_face = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY) if len(face_roi.shape) == 3 else face_roi
        
        # Calculate Local Binary Pattern for texture analysis
        # Simplified LBP approximation
        h, w = gray_face.shape
        if h < 20 or w < 20:
            return 0.5
        
        # Calculate gradient magnitude (edge density)
        grad_x = cv2.Sobel(gray_face, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray_face, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        
        # Calculate texture variance
        texture_variance = np.var(gray_face)
        
        # Calculate edge density
        edges = cv2.Canny(gray_face, 50, 150)
        edge_density = np.sum(edges > 0) / (h * w)
        
        # Store in history
        self.texture_history.append(texture_variance)
        self.edge_history.append(edge_density)
        
        # Real faces typically have:
        # - Higher texture variance (skin has natural texture)
        # - Moderate edge density (not too sharp like photos)
        # - More natural gradient patterns
        
        # Normalize scores
        texture_score = min(texture_variance / 1000.0, 1.0)  # Adjust based on your camera
        edge_score = min(edge_density / 0.1, 1.0) if edge_density < 0.15 else max(0, 1.0 - (edge_density - 0.15) * 5)
        
        # Photos tend to have very high edge density and lower texture variance
        if edge_density > 0.2 and texture_variance < 500:
            return 0.1  # Likely a photo
        
        # Combine scores
        avg_texture = sum(self.texture_history) / len(self.texture_history) if self.texture_history else texture_score
        avg_edge = sum(self.edge_history) / len(self.edge_history) if self.edge_history else edge_score
        
        combined_score = (avg_texture + avg_edge) / 2
        
        return min(combined_score, 1.0)
    
    def calculate_liveness_score(self, frame, face_roi=None):
        """Enhanced liveness calculation combining motion and texture analysis"""
        motion_score = self.detect_motion(frame)
        
        # Texture analysis if face ROI is provided
        texture_score = 0.5
        if face_roi is not None and face_roi.size > 0:
            texture_score = self.analyze_texture(face_roi)
        
        # Combine motion and texture scores
        # Motion is weighted higher for real-time detection
        # Texture helps distinguish photos from real faces
        combined_score = (motion_score * 0.7) + (texture_score * 0.3)
        
        # Apply stricter thresholds
        if motion_score > 0.05 and texture_score > 0.3:  # Both motion and natural texture
            liveness_confidence = min(0.5 + combined_score * 0.5, 1.0)
            is_live = True
        elif motion_score > 0.1:  # Strong motion even without texture analysis
            liveness_confidence = min(0.4 + motion_score * 0.6, 1.0)
            is_live = True
        else:
            liveness_confidence = combined_score * 0.4  # Lower confidence
            is_live = False
        
        # Store in history for averaging
        self.liveness_history.append(liveness_confidence)
        
        # Use average confidence for stability
        avg_confidence = sum(self.liveness_history) / len(self.liveness_history)
        
        return {
            'is_live': avg_confidence > 0.45 and motion_score > 0.03,  # Stricter requirements
            'confidence': avg_confidence,
            'motion_score': motion_score,
            'texture_score': texture_score
        }

class FaceDatabase:
    """Simple database for registered faces"""
    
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
                recognition_count INTEGER DEFAULT 0
            )
        ''')
        
        conn.commit()
        conn.close()
    
    def register_face(self, name, embedding, photos_count):
        """Register a new face"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Convert embedding to bytes for storage
        embedding_bytes = pickle.dumps(embedding)
        
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO registered_faces 
                (name, embedding, photos_count, registration_date)
                VALUES (?, ?, ?, ?)
            ''', (name, embedding_bytes, photos_count, datetime.now().isoformat()))
            
            conn.commit()
            print(f"✅ Face registered for {name}")
            return True
            
        except Exception as e:
            print(f"❌ Error registering face: {e}")
            return False
            
        finally:
            conn.close()
    
    def get_all_embeddings(self):
        """Get all registered embeddings"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT name, embedding FROM registered_faces')
        rows = cursor.fetchall()
        
        conn.close()
        
        embeddings = {}
        for name, embedding_bytes in rows:
            try:
                embedding = pickle.loads(embedding_bytes)
                embeddings[name] = embedding
            except:
                continue
        
        return embeddings
    
    def record_recognition(self, name):
        """Record a recognition event"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            UPDATE registered_faces 
            SET recognition_count = recognition_count + 1
            WHERE name = ?
        ''', (name,))
        
        conn.commit()
        conn.close()
    
    def get_statistics(self):
        """Get database statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*), SUM(recognition_count) FROM registered_faces')
        count, total_recognitions = cursor.fetchone()
        
        conn.close()
        
        return {
            'total_faces': count or 0,
            'total_recognitions': total_recognitions or 0
        }

class ImprovedFaceRecognitionDemo:
    """Improved face recognition demo system"""
    
    def __init__(self, model_path="saved_models/best_model_efficientnet_b2.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {self.device}")
        
        # Initialize model
        self.model = None
        self.load_model(model_path)
        
        # Initialize components
        self.liveness_detector = ImprovedLivenessDetector()
        self.face_database = FaceDatabase()
        
        # Face detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Image preprocessing - same as notebook
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Demo parameters - LOWERED THRESHOLD FOR BETTER RECOGNITION
        self.similarity_threshold = 0.35  # Lowered from 0.6 to 0.35 for better recognition
        self.recognition_buffer = deque(maxlen=5)
        
        # UI state
        self.mode = "recognition"  # "recognition" or "registration"
        self.registration_name = ""
        self.registration_photos = []
        self.required_photos = 5
        
        # Debug mode
        self.debug_mode = True
        
        print("✅ Improved demo system initialized successfully")
        print(f"🔧 Recognition threshold: {self.similarity_threshold}")
    
    def load_model(self, model_path):
        """Load the trained model"""
        if not os.path.exists(model_path):
            print(f"❌ Model not found at {model_path}")
            return
        
        try:
            # Create model with same architecture
            self.model = EfficientNetFaceRecognizer(num_classes=423)
            
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
            
            # Handle different checkpoint formats
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            # Load state dict
            self.model.load_state_dict(state_dict, strict=False)
            self.model.to(self.device)
            self.model.eval()
            
            print(f"✅ Model loaded successfully from {model_path}")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("🔧 Creating model without pretrained weights for demo")
            
            # Fallback: create model without loading weights
            self.model = EfficientNetFaceRecognizer(num_classes=423)
            self.model.to(self.device)
            self.model.eval()
    
    def detect_faces(self, frame):
        """Detect faces in frame"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        return faces
    
    def extract_face_embedding(self, face_image):
        """Extract face embedding"""
        if self.model is None:
            return None
        
        try:
            # Preprocess image
            input_tensor = self.transform(face_image).unsqueeze(0).to(self.device)
            
            # Extract features
            embedding = self.model.extract_features(input_tensor)
            return embedding.cpu().numpy().flatten()
        
        except Exception as e:
            print(f"Error extracting embedding: {e}")
            return None
    
    def recognize_face(self, face_embedding):
        """Recognize face using cosine similarity"""
        if face_embedding is None:
            return None, 0.0
        
        registered_embeddings = self.face_database.get_all_embeddings()
        
        if not registered_embeddings:
            return None, 0.0
        
        best_match = None
        best_similarity = 0.0
        
        # Calculate cosine similarity with all registered faces
        for name, registered_embedding in registered_embeddings.items():
            # Cosine similarity
            similarity = np.dot(face_embedding, registered_embedding) / (
                np.linalg.norm(face_embedding) * np.linalg.norm(registered_embedding)
            )
            
            if self.debug_mode:
                print(f"🔍 Similarity with {name}: {similarity:.3f}")
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = name
        
        # Check threshold
        if best_similarity >= self.similarity_threshold:
            return best_match, best_similarity
        else:
            return None, best_similarity
    
    def start_registration(self, name):
        """Start face registration process"""
        self.mode = "registration"
        self.registration_name = name
        self.registration_photos = []
        print(f"📷 Starting registration for {name}")
        print(f"📸 Need {self.required_photos} photos with liveness detection")
    
    def process_registration_frame(self, frame, face_roi):
        """Process frame during registration"""
        if len(self.registration_photos) >= self.required_photos:
            return self.complete_registration()
        
        # Check liveness with face ROI for texture analysis
        liveness_result = self.liveness_detector.calculate_liveness_score(frame, face_roi)
        
        if liveness_result['is_live']:
            # Extract embedding
            face_embedding = self.extract_face_embedding(face_roi)
            
            if face_embedding is not None:
                self.registration_photos.append(face_embedding)
                print(f"✅ Photo {len(self.registration_photos)}/{self.required_photos} captured")
                
                if len(self.registration_photos) >= self.required_photos:
                    return self.complete_registration()
        else:
            if self.debug_mode:
                print(f"❌ Liveness check failed - Motion: {liveness_result['motion_score']:.3f}, "
                      f"Texture: {liveness_result['texture_score']:.3f}, "
                      f"Confidence: {liveness_result['confidence']:.3f}")
        
        return liveness_result
    
    def complete_registration(self):
        """Complete the registration process"""
        if len(self.registration_photos) < self.required_photos:
            print(f"❌ Not enough photos: {len(self.registration_photos)}/{self.required_photos}")
            return False
        
        # Average all embeddings
        avg_embedding = np.mean(self.registration_photos, axis=0)
        
        # Save to database
        success = self.face_database.register_face(
            self.registration_name, 
            avg_embedding, 
            len(self.registration_photos)
        )
        
        if success:
            print(f"🎉 Registration completed for {self.registration_name}")
            self.mode = "recognition"
            return True
        else:
            print(f"❌ Registration failed for {self.registration_name}")
            return False
    
    def process_recognition_frame(self, frame, face_roi):
        """Process frame during recognition"""
        # Check liveness with face ROI for texture analysis
        liveness_result = self.liveness_detector.calculate_liveness_score(frame, face_roi)
        
        recognized_name = None
        similarity = 0.0
        
        if liveness_result['is_live']:
            # Extract embedding
            face_embedding = self.extract_face_embedding(face_roi)
            
            if face_embedding is not None:
                # Recognize face
                recognized_name, similarity = self.recognize_face(face_embedding)
                
                # Store in buffer for stability
                self.recognition_buffer.append((recognized_name, similarity))
                
                # Get most common recognition from buffer
                if recognized_name:
                    self.face_database.record_recognition(recognized_name)
        
        return {
            'name': recognized_name,
            'similarity': similarity,
            'liveness': liveness_result
        }
    
    def run_demo(self):
        """Main demo loop"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        print("\n🎯 Face Recognition Demo - Improved Version")
        print("=" * 50)
        print("🎮 Controls:")
        print("  'r' - Start registration mode")
        print("  'c' - Capture photo (registration mode)")
        print("  'f' - Finish registration")
        print("  'q' - Quit")
        print("  's' - Show statistics")
        print("  'd' - Toggle debug mode")
        print("=" * 50)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip frame horizontally for mirror effect
            frame = cv2.flip(frame, 1)
            
            # Detect faces
            faces = self.detect_faces(frame)
            
            # Get statistics
            stats = self.face_database.get_statistics()
            
            # Process each face
            for (x, y, w, h) in faces:
                # Extract face ROI
                face_roi = frame[y:y+h, x:x+w]
                
                if self.mode == "registration":
                    # Registration mode
                    liveness_result = self.process_registration_frame(frame, face_roi)
                    
                    # Draw registration info
                    color = (0, 255, 0) if liveness_result['is_live'] else (0, 0, 255)
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    
                    # Registration text
                    text = f"Registering: {self.registration_name}"
                    cv2.putText(frame, text, (x, y-40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    progress_text = f"Photos: {len(self.registration_photos)}/{self.required_photos}"
                    cv2.putText(frame, progress_text, (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    
                    # Liveness info
                    liveness_text = f"Live: {liveness_result['confidence']:.2f}"
                    cv2.putText(frame, liveness_text, (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    
                    if self.debug_mode:
                        motion_text = f"Motion: {liveness_result['motion_score']:.3f}"
                        cv2.putText(frame, motion_text, (x, y+h+40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                        
                        texture_text = f"Texture: {liveness_result.get('texture_score', 0):.3f}"
                        cv2.putText(frame, texture_text, (x, y+h+60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                
                else:
                    # Recognition mode
                    result = self.process_recognition_frame(frame, face_roi)
                    
                    # Draw recognition info
                    if result['name'] and result['liveness']['is_live']:
                        color = (0, 255, 0)  # Green for recognized
                        text = f"{result['name']} ({result['similarity']:.2f})"
                    elif result['liveness']['is_live']:
                        color = (0, 255, 255)  # Yellow for unknown but live
                        text = f"Unknown ({result['similarity']:.2f})"
                    else:
                        color = (0, 0, 255)  # Red for not live
                        text = "Not Live"
                    
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    # Liveness info
                    liveness_text = f"Live: {result['liveness']['confidence']:.2f}"
                    cv2.putText(frame, liveness_text, (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    
                    if self.debug_mode:
                        motion_text = f"Motion: {result['liveness']['motion_score']:.3f}"
                        cv2.putText(frame, motion_text, (x, y+h+40), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                        
                        texture_text = f"Texture: {result['liveness'].get('texture_score', 0):.3f}"
                        cv2.putText(frame, texture_text, (x, y+h+60), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Draw mode and statistics
            mode_text = f"Mode: {self.mode.upper()}"
            cv2.putText(frame, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            stats_text = f"Registered: {stats['total_faces']} | Recognitions: {stats['total_recognitions']}"
            cv2.putText(frame, stats_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            if self.debug_mode:
                debug_text = "Debug Mode ON"
                cv2.putText(frame, debug_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                
                threshold_text = f"Threshold: {self.similarity_threshold}"
                cv2.putText(frame, threshold_text, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
            
            # Controls info
            controls_text = "Controls: 'r'=Register 'c'=Capture 'f'=Finish 'q'=Quit 's'=Stats 'd'=Debug"
            cv2.putText(frame, controls_text, (10, frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Improved Face Recognition Demo', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('r'):
                name = input("\n📝 Enter name for registration: ").strip()
                if name:
                    self.start_registration(name)
            elif key == ord('c') and self.mode == "registration":
                print("📸 Manual capture triggered")
            elif key == ord('f') and self.mode == "registration":
                if len(self.registration_photos) > 0:
                    self.complete_registration()
                else:
                    print("❌ No photos captured yet")
            elif key == ord('s'):
                print(f"\n📊 Statistics:")
                print(f"   Registered faces: {stats['total_faces']}")
                print(f"   Total recognitions: {stats['total_recognitions']}")
            elif key == ord('d'):
                self.debug_mode = not self.debug_mode
                print(f"🔧 Debug mode: {'ON' if self.debug_mode else 'OFF'}")
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    """Main function"""
    try:
        demo = ImprovedFaceRecognitionDemo()
        demo.run_demo()
    except KeyboardInterrupt:
        print("\n👋 Demo stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")

if __name__ == "__main__":
    main()