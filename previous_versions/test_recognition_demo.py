"""
Fixed Face Recognition Demo - Recognition Test
=============================================

This version focuses on fixing the recognition issue first.
No liveness detection - just face recognition to test if the database works.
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
from collections import deque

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

class FaceDatabase:
    """Simple database for registered faces"""
    
    def __init__(self, db_path="face_database.db"):
        self.db_path = db_path
        self.init_database()
        self.print_database_contents()  # Debug: show what's in the database
    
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
    
    def print_database_contents(self):
        """Debug function to print database contents"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT name, photos_count, registration_date FROM registered_faces')
        rows = cursor.fetchall()
        
        conn.close()
        
        print(f"\n📊 Database Contents:")
        print(f"   Database path: {self.db_path}")
        if rows:
            for name, photos, date in rows:
                print(f"   - {name}: {photos} photos, registered {date[:10]}")
        else:
            print("   - No registered faces found")
        print()
    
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
                print(f"🔍 Loaded embedding for {name}: shape {embedding.shape}")
            except Exception as e:
                print(f"❌ Error loading embedding for {name}: {e}")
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

class FixedFaceRecognitionDemo:
    """Fixed face recognition demo - focus on recognition accuracy"""
    
    def __init__(self, model_path="saved_models/best_model_efficientnet_b2.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {self.device}")
        
        # Initialize model
        self.model = None
        self.load_model(model_path)
        
        # Initialize components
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
        
        # Demo parameters - VERY LOW THRESHOLD FOR TESTING
        self.similarity_threshold = 0.25  # Very low threshold for testing
        self.recognition_buffer = deque(maxlen=5)
        
        # UI state
        self.mode = "recognition"  # "recognition" or "registration"
        self.registration_name = ""
        self.registration_photos = []
        self.required_photos = 3  # Reduced for faster testing
        
        print("✅ Fixed demo system initialized successfully")
        print(f"🔧 Recognition threshold: {self.similarity_threshold} (very low for testing)")
    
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
            with torch.no_grad():  # Don't compute gradients
                embedding = self.model.extract_features(input_tensor)
            return embedding.cpu().numpy().flatten()
        
        except Exception as e:
            print(f"Error extracting embedding: {e}")
            return None
    
    def recognize_face(self, face_embedding):
        """Recognize face using cosine similarity with detailed debugging"""
        if face_embedding is None:
            return None, 0.0
        
        registered_embeddings = self.face_database.get_all_embeddings()
        
        if not registered_embeddings:
            print("🔍 No registered embeddings found in database")
            return None, 0.0
        
        print(f"🔍 Testing face against {len(registered_embeddings)} registered faces...")
        
        best_match = None
        best_similarity = 0.0
        
        # Calculate cosine similarity with all registered faces
        for name, registered_embedding in registered_embeddings.items():
            # Ensure both embeddings are numpy arrays
            if isinstance(face_embedding, torch.Tensor):
                face_embedding = face_embedding.cpu().numpy().flatten()
            if isinstance(registered_embedding, torch.Tensor):
                registered_embedding = registered_embedding.cpu().numpy().flatten()
            
            # Cosine similarity
            similarity = np.dot(face_embedding, registered_embedding) / (
                np.linalg.norm(face_embedding) * np.linalg.norm(registered_embedding)
            )
            
            print(f"🔍 Similarity with {name}: {similarity:.4f} (threshold: {self.similarity_threshold})")
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = name
        
        # Check threshold
        if best_similarity >= self.similarity_threshold:
            print(f"✅ Match found: {best_match} with similarity {best_similarity:.4f}")
            return best_match, best_similarity
        else:
            print(f"❌ No match found. Best similarity: {best_similarity:.4f}")
            return None, best_similarity
    
    def start_registration(self, name):
        """Start face registration process"""
        self.mode = "registration"
        self.registration_name = name
        self.registration_photos = []
        print(f"📷 Starting registration for {name}")
        print(f"📸 Need {self.required_photos} photos (NO liveness detection)")
    
    def process_registration_frame(self, frame, face_roi):
        """Process frame during registration - NO LIVENESS CHECK"""
        if len(self.registration_photos) >= self.required_photos:
            return self.complete_registration()
        
        # Extract embedding directly - no liveness check
        face_embedding = self.extract_face_embedding(face_roi)
        
        if face_embedding is not None:
            self.registration_photos.append(face_embedding)
            print(f"✅ Photo {len(self.registration_photos)}/{self.required_photos} captured (embedding shape: {face_embedding.shape})")
            
            if len(self.registration_photos) >= self.required_photos:
                return self.complete_registration()
        
        return True  # Always success for registration
    
    def complete_registration(self):
        """Complete the registration process"""
        if len(self.registration_photos) < self.required_photos:
            print(f"❌ Not enough photos: {len(self.registration_photos)}/{self.required_photos}")
            return False
        
        # Average all embeddings
        avg_embedding = np.mean(self.registration_photos, axis=0)
        print(f"📊 Created average embedding with shape: {avg_embedding.shape}")
        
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
        """Process frame during recognition - NO LIVENESS CHECK"""
        
        # Extract embedding directly - no liveness check
        face_embedding = self.extract_face_embedding(face_roi)
        
        recognized_name = None
        similarity = 0.0
        
        if face_embedding is not None:
            # Recognize face
            recognized_name, similarity = self.recognize_face(face_embedding)
            
            # Store in buffer for stability
            self.recognition_buffer.append((recognized_name, similarity))
            
            # Record recognition
            if recognized_name:
                self.face_database.record_recognition(recognized_name)
        
        return {
            'name': recognized_name,
            'similarity': similarity
        }
    
    def run_demo(self):
        """Main demo loop"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        print("\n🎯 Fixed Face Recognition Demo - Recognition Test")
        print("=" * 60)
        print("🎮 Controls:")
        print("  'r' - Start registration mode")
        print("  'c' - Capture photo (registration mode)")  
        print("  'f' - Finish registration")
        print("  'q' - Quit")
        print("  's' - Show statistics")
        print("=" * 60)
        print("⚠️  NO LIVENESS DETECTION - Testing recognition only")
        print("=" * 60)
        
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
                    # Registration mode - no liveness
                    success = self.process_registration_frame(frame, face_roi)
                    
                    # Draw registration info
                    color = (0, 255, 0)  # Always green for registration
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    
                    # Registration text
                    text = f"Registering: {self.registration_name}"
                    cv2.putText(frame, text, (x, y-40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    progress_text = f"Photos: {len(self.registration_photos)}/{self.required_photos}"
                    cv2.putText(frame, progress_text, (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    
                    # Status
                    status_text = "Press 'c' to capture"
                    cv2.putText(frame, status_text, (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                
                else:
                    # Recognition mode - no liveness
                    result = self.process_recognition_frame(frame, face_roi)
                    
                    # Draw recognition info
                    if result['name']:
                        color = (0, 255, 0)  # Green for recognized
                        text = f"{result['name']} ({result['similarity']:.3f})"
                    else:
                        color = (0, 255, 255)  # Yellow for unknown
                        text = f"Unknown ({result['similarity']:.3f})"
                    
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    # Threshold info
                    threshold_text = f"Threshold: {self.similarity_threshold}"
                    cv2.putText(frame, threshold_text, (x, y+h+20), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
            
            # Draw mode and statistics
            mode_text = f"Mode: {self.mode.upper()}"
            cv2.putText(frame, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            stats_text = f"Registered: {stats['total_faces']} | Recognitions: {stats['total_recognitions']}"
            cv2.putText(frame, stats_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # No liveness warning
            warning_text = "NO LIVENESS DETECTION - Testing Recognition Only"
            cv2.putText(frame, warning_text, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)
            
            # Controls info
            controls_text = "Controls: 'r'=Register 'c'=Capture 'f'=Finish 'q'=Quit 's'=Stats"
            cv2.putText(frame, controls_text, (10, frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            # Show frame
            cv2.imshow('Fixed Face Recognition Demo - Testing', frame)
            
            # Handle keyboard input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('r'):
                name = input("\n📝 Enter name for registration: ").strip()
                if name:
                    self.start_registration(name)
            elif key == ord('c') and self.mode == "registration":
                # Manually capture current face
                faces = self.detect_faces(frame)
                if len(faces) > 0:
                    x, y, w, h = faces[0]  # Take first face
                    face_roi = frame[y:y+h, x:x+w]
                    self.process_registration_frame(frame, face_roi)
                else:
                    print("❌ No face detected")
            elif key == ord('f') and self.mode == "registration":
                if len(self.registration_photos) > 0:
                    self.complete_registration()
                else:
                    print("❌ No photos captured yet")
            elif key == ord('s'):
                print(f"\n📊 Statistics:")
                print(f"   Registered faces: {stats['total_faces']}")
                print(f"   Total recognitions: {stats['total_recognitions']}")
                # Show database contents
                self.face_database.print_database_contents()
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    """Main function"""
    try:
        demo = FixedFaceRecognitionDemo()
        demo.run_demo()
    except KeyboardInterrupt:
        print("\n👋 Demo stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()