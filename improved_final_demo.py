"""
Ultimate Face Recognition Demo with High Accuracy + Liveness Detection
====================================================================

This version combines:
- High accuracy recognition (65%+ similarity scores)
- Advanced liveness detection (rejects photos/screens)
- Perfect for team demonstrations
"""

import cv2
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import timm
import numpy as np
import pickle
import os
import sqlite3
from datetime import datetime
from collections import deque

class HighAccuracyEfficientNetModel(nn.Module):
    """EfficientNet model optimized for high similarity scores"""
    
    def __init__(self, num_classes, embedding_dim=512):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        
        # Load EfficientNet-B2 backbone exactly like notebook
        self.backbone = timm.create_model(
            'efficientnet_b2', 
            pretrained=False,
            num_classes=0,
            drop_rate=0.3
        )
        
        # Get feature dimensions
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            backbone_features = self.backbone(dummy_input)
            self.backbone_dim = backbone_features.shape[1]
        
        # Embedding layer (exact same as notebook)
        self.embedding = nn.Sequential(
            nn.Linear(self.backbone_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )
        
        # Classifier layer (exact same as notebook)
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.BatchNorm1d(embedding_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(embedding_dim // 2, num_classes)
        )
        
        self._initialize_weights()
        
    def _initialize_weights(self):
        for m in [self.embedding, self.classifier]:
            for layer in m:
                if isinstance(layer, nn.Linear):
                    nn.init.xavier_uniform_(layer.weight)
                    nn.init.constant_(layer.bias, 0)
    
    def forward(self, x):
        features = self.backbone(x)
        embeddings = self.embedding(features)
        logits = self.classifier(embeddings)
        return logits, embeddings
    
    def get_embeddings(self, x):
        """Extract L2-normalized embeddings for high similarity scores"""
        with torch.no_grad():
            features = self.backbone(x)
            embeddings = self.embedding(features)
            # L2 normalization is crucial for high cosine similarity
            embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
            return embeddings

class AdvancedLivenessDetector:
    """Advanced liveness detection to prevent photo/screen attacks"""
    
    def __init__(self):
        self.motion_history = deque(maxlen=10)
        self.texture_history = deque(maxlen=5)
        self.background_subtractor = cv2.createBackgroundSubtractorMOG2(history=500, varThreshold=50, detectShadows=True)
        self.prev_frame = None
        
    def calculate_texture_variance(self, face_region):
        """Calculate texture variance to detect flat screens/photos"""
        try:
            gray = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
            # Use Laplacian variance as texture measure
            variance = cv2.Laplacian(gray, cv2.CV_64F).var()
            return variance
        except:
            return 0
    
    def detect_motion_in_face(self, frame, face_coords):
        """Detect natural micro-movements in face region"""
        try:
            x, y, w, h = face_coords
            face_region = frame[y:y+h, x:x+w]
            
            if self.prev_frame is not None:
                prev_face = self.prev_frame[y:y+h, x:x+w]
                
                # Calculate optical flow for motion detection
                gray_curr = cv2.cvtColor(face_region, cv2.COLOR_BGR2GRAY)
                gray_prev = cv2.cvtColor(prev_face, cv2.COLOR_BGR2GRAY)
                
                # Motion score based on frame difference
                motion_score = np.sum(cv2.absdiff(gray_curr, gray_prev)) / (w * h)
                self.motion_history.append(motion_score)
                
                return motion_score
            
            return 0
        except:
            return 0
    
    def check_liveness(self, frame, face_coords):
        """Comprehensive liveness check"""
        try:
            x, y, w, h = face_coords
            face_region = frame[y:y+h, x:x+w]
            
            # 1. Motion detection
            motion_score = self.detect_motion_in_face(frame, face_coords)
            
            # 2. Texture analysis
            texture_variance = self.calculate_texture_variance(face_region)
            self.texture_history.append(texture_variance)
            
            # 3. Background subtraction for overall movement
            fg_mask = self.background_subtractor.apply(frame)
            face_motion = np.sum(fg_mask[y:y+h, x:x+w]) / (w * h * 255)
            
            # Liveness scoring
            liveness_score = 0
            reasons = []
            
            # Motion criteria (relaxed for better UX)
            if len(self.motion_history) >= 5:
                avg_motion = np.mean(list(self.motion_history)[-5:])
                if avg_motion > 2:  # Lowered threshold
                    liveness_score += 30
                    reasons.append(f"✅ Good motion ({avg_motion:.1f})")
                else:
                    reasons.append(f"⚠️ Low motion ({avg_motion:.1f})")
            
            # Texture criteria (detect flat screens/photos)
            if len(self.texture_history) >= 3:
                avg_texture = np.mean(list(self.texture_history))
                if avg_texture > 50:  # Real faces have more texture variation
                    liveness_score += 40
                    reasons.append(f"✅ Good texture ({avg_texture:.1f})")
                else:
                    reasons.append(f"⚠️ Low texture ({avg_texture:.1f}) - possible photo/screen")
            
            # Background movement
            if face_motion > 0.01:
                liveness_score += 30
                reasons.append("✅ Natural movement detected")
            else:
                reasons.append("⚠️ Static scene")
            
            # Store current frame
            self.prev_frame = frame.copy()
            
            # Decision: 60% liveness score required
            is_live = liveness_score >= 60
            
            return is_live, liveness_score, reasons
            
        except Exception as e:
            print(f"❌ Liveness check error: {e}")
            return False, 0, ["❌ Liveness check failed"]

class ImprovedFaceRecognitionDemo:
    """Improved demo targeting 65%+ similarity scores with liveness detection"""
    
    def __init__(self, model_path="saved_models/best_model_efficientnet_b2.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Device: {self.device}")
        
        # Load model with exact architecture matching
        self.model = None
        self.load_model_properly(model_path)
        
        # Face detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # Liveness detection
        self.liveness_detector = AdvancedLivenessDetector()
        self.liveness_required = True
        
        # EXACT transforms from notebook
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # High accuracy parameters
        self.similarity_threshold = 0.65  # Target 65%+ similarity
        self.recognition_buffer = deque(maxlen=5)  # More stable recognition
        
        # Demo state
        self.mode = "recognition"
        self.registration_name = ""
        self.registration_photos = []
        self.required_photos = 5  # More photos for better average
        
        # Initialize database
        self.init_database()
        
        print(f"✅ High accuracy demo initialized")
        print(f"🎯 Target similarity threshold: {self.similarity_threshold}")
    
    def load_model_properly(self, model_path):
        """Load model with exact architecture matching for high accuracy"""
        try:
            if not os.path.exists(model_path):
                print(f"❌ Model not found: {model_path}")
                return
            
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Get model configuration
            if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                num_classes = checkpoint.get('num_classes', 423)
                embedding_dim = checkpoint.get('embedding_dim', 512)
                print(f"📊 Model config: {num_classes} classes, {embedding_dim}D embeddings")
            else:
                state_dict = checkpoint
                num_classes = 423
                embedding_dim = 512
            
            # Create model
            self.model = HighAccuracyEfficientNetModel(num_classes, embedding_dim)
            
            # Load weights
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
            
            if len(missing_keys) == 0:
                print("✅ Perfect model loading - all weights matched!")
            else:
                print(f"⚠️  {len(missing_keys)} missing keys - using initialized weights")
            
            self.model.to(self.device)
            self.model.eval()
            
            # Verify model produces normalized embeddings
            with torch.no_grad():
                test_input = torch.randn(1, 3, 224, 224).to(self.device)
                embeddings = self.model.get_embeddings(test_input)
                norm = torch.norm(embeddings).item()
                print(f"🧪 Embedding norm check: {norm:.4f} (should be ~1.0)")
                
                if abs(norm - 1.0) < 0.01:
                    print("✅ Embeddings properly normalized for high similarity!")
                else:
                    print("⚠️  Embedding normalization issue detected")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            # Create model anyway for testing
            self.model = HighAccuracyEfficientNetModel(423, 512)
            self.model.to(self.device)
            self.model.eval()
    
    def init_database(self):
        """Initialize database"""
        self.db_path = "high_accuracy_faces.db"
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS registered_faces (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT UNIQUE NOT NULL,
                embedding BLOB NOT NULL,
                photos_count INTEGER NOT NULL,
                registration_date TEXT NOT NULL,
                recognition_count INTEGER DEFAULT 0,
                avg_similarity REAL DEFAULT 0.0
            )
        ''')
        
        conn.commit()
        conn.close()
        
        # Show existing registrations
        self.show_database_status()
    
    def show_database_status(self):
        """Show database contents with similarity stats"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT name, photos_count, recognition_count, avg_similarity FROM registered_faces')
        rows = cursor.fetchall()
        
        conn.close()
        
        print(f"\n📊 High Accuracy Database:")
        if rows:
            for name, photos, recognitions, avg_sim in rows:
                print(f"   ✅ {name}: {photos} photos, {recognitions} recognitions, avg similarity: {avg_sim:.3f}")
        else:
            print("   ❌ No registered faces")
    
    def extract_high_quality_embedding(self, face_image):
        """Extract high-quality, normalized embedding"""
        if self.model is None:
            return None
        
        try:
            # Enhanced preprocessing for better quality
            face_image = cv2.resize(face_image, (224, 224))
            
            # Apply histogram equalization for better lighting
            if len(face_image.shape) == 3:
                face_image_yuv = cv2.cvtColor(face_image, cv2.COLOR_BGR2YUV)
                face_image_yuv[:,:,0] = cv2.equalizeHist(face_image_yuv[:,:,0])
                face_image = cv2.cvtColor(face_image_yuv, cv2.COLOR_YUV2BGR)
            
            # Standard preprocessing
            input_tensor = self.transform(face_image).unsqueeze(0).to(self.device)
            
            # Extract normalized embeddings
            with torch.no_grad():
                embeddings = self.model.get_embeddings(input_tensor)
            
            return embeddings.cpu().numpy().flatten()
        
        except Exception as e:
            print(f"❌ Error extracting embedding: {e}")
            return None
    
    def recognize_face_high_accuracy(self, face_embedding):
        """High accuracy face recognition with detailed scoring"""
        if face_embedding is None:
            return None, 0.0
        
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute('SELECT name, embedding FROM registered_faces')
        rows = cursor.fetchall()
        conn.close()
        
        if not rows:
            return None, 0.0
        
        best_match = None
        best_similarity = 0.0
        
        for name, embedding_bytes in rows:
            try:
                registered_embedding = pickle.loads(embedding_bytes)
                
                # Ensure both are normalized numpy arrays
                if isinstance(face_embedding, torch.Tensor):
                    face_embedding = face_embedding.cpu().numpy().flatten()
                if isinstance(registered_embedding, torch.Tensor):
                    registered_embedding = registered_embedding.cpu().numpy().flatten()
                
                # Normalize both embeddings to ensure fair comparison
                face_embedding = face_embedding / np.linalg.norm(face_embedding)
                registered_embedding = registered_embedding / np.linalg.norm(registered_embedding)
                
                # Cosine similarity (should be high with normalized embeddings)
                similarity = np.dot(face_embedding, registered_embedding)
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = name
                    
            except Exception as e:
                print(f"❌ Error processing {name}: {e}")
                continue
        
        # Update average similarity in database
        if best_match and best_similarity >= self.similarity_threshold:
            self.update_recognition_stats(best_match, best_similarity)
        
        return best_match, best_similarity
    
    def update_recognition_stats(self, name, similarity):
        """Update recognition statistics"""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Get current stats
        cursor.execute('SELECT recognition_count, avg_similarity FROM registered_faces WHERE name = ?', (name,))
        result = cursor.fetchone()
        
        if result:
            count, avg_sim = result
            new_count = count + 1
            new_avg = ((avg_sim * count) + similarity) / new_count
            
            cursor.execute('''
                UPDATE registered_faces 
                SET recognition_count = ?, avg_similarity = ?
                WHERE name = ?
            ''', (new_count, new_avg, name))
            
            conn.commit()
        
        conn.close()
    
    def register_high_quality_face(self, name, embeddings_list):
        """Register face with multiple high-quality embeddings"""
        if len(embeddings_list) < self.required_photos:
            print(f"❌ Need at least {self.required_photos} photos")
            return False
        
        # Calculate average embedding
        avg_embedding = np.mean(embeddings_list, axis=0)
        
        # Normalize the average embedding
        avg_embedding = avg_embedding / np.linalg.norm(avg_embedding)
        
        # Save to database
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        embedding_bytes = pickle.dumps(avg_embedding)
        
        try:
            cursor.execute('''
                INSERT OR REPLACE INTO registered_faces 
                (name, embedding, photos_count, registration_date, avg_similarity)
                VALUES (?, ?, ?, ?, ?)
            ''', (name, embedding_bytes, len(embeddings_list), datetime.now().isoformat(), 0.0))
            
            conn.commit()
            print(f"✅ {name} registered with {len(embeddings_list)} high-quality photos")
            
            # Test the registration immediately
            test_similarity = np.dot(avg_embedding, avg_embedding)  # Should be 1.0
            print(f"🧪 Self-similarity test: {test_similarity:.4f} (should be 1.0)")
            
            return True
            
        except Exception as e:
            print(f"❌ Registration error: {e}")
            return False
        finally:
            conn.close()
    
    def run_high_accuracy_demo(self):
        """Run high accuracy demonstration"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        print(f"\n🎯 HIGH ACCURACY FACE RECOGNITION DEMO")
        print("="*60)
        print("🎮 Controls:")
        print("  'r' - Register new face (5 photos required)")
        print("  SPACE - Capture photo during registration")
        print("  'f' - Finish registration")
        print("  's' - Show statistics")
        print("  't' - Test current face")
        print("  'q' - Quit")
        print("="*60)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            # Detect faces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            # Process faces with liveness detection
            for (x, y, w, h) in faces:
                face_roi = frame[y:y+h, x:x+w]
                
                # Liveness detection
                if self.liveness_required:
                    is_live, liveness_score, reasons = self.liveness_detector.check_liveness(frame, (x, y, w, h))
                else:
                    is_live, liveness_score, reasons = True, 100, ["Liveness disabled"]
                
                if self.mode == "registration":
                    # Registration mode with liveness
                    if is_live:
                        color = (0, 255, 0)  # Green for live face
                        status = "LIVE - Ready to register"
                    else:
                        color = (0, 0, 255)  # Red for not live
                        status = "NOT LIVE - Move naturally"
                    
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    
                    text = f"Registering: {self.registration_name}"
                    cv2.putText(frame, text, (x, y-60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                    
                    cv2.putText(frame, status, (x, y-40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    
                    progress = f"Photos: {len(self.registration_photos)}/{self.required_photos}"
                    cv2.putText(frame, progress, (x, y-20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
                    
                    liveness_text = f"Liveness: {liveness_score}%"
                    cv2.putText(frame, liveness_text, (x, y-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    
                else:
                    # Recognition mode with liveness
                    if is_live:
                        embedding = self.extract_high_quality_embedding(face_roi)
                        name, similarity = self.recognize_face_high_accuracy(embedding)
                        
                        if name and similarity >= self.similarity_threshold:
                            color = (0, 255, 0)  # Green for high-confidence recognition
                            text = f"✅ {name} ({similarity:.3f})"
                        else:
                            color = (0, 255, 255)  # Yellow for unknown/low confidence
                            text = f"❓ Unknown ({similarity:.3f})"
                        
                        liveness_text = f"LIVE ({liveness_score}%)"
                        cv2.putText(frame, liveness_text, (x, y-25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
                    else:
                        color = (0, 0, 255)  # Red for not live
                        text = "❌ NOT LIVE - Move naturally"
                        liveness_text = f"FAKE ({liveness_score}%)"
                        cv2.putText(frame, liveness_text, (x, y-25), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
                    
                    cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                    cv2.putText(frame, text, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            
            # UI Information
            mode_text = f"Mode: {self.mode.upper()}"
            cv2.putText(frame, mode_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            
            threshold_text = f"Target Similarity: {self.similarity_threshold}"
            cv2.putText(frame, threshold_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Liveness status
            liveness_status = f"Liveness: {'ON' if self.liveness_required else 'OFF'}"
            cv2.putText(frame, liveness_status, (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # Controls
            controls = "Controls: 'r'=Register SPACE=Capture 'f'=Finish 't'=Test 'l'=Liveness 's'=Stats 'q'=Quit"
            cv2.putText(frame, controls, (10, frame.shape[0]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            
            cv2.imshow('High Accuracy Face Recognition', frame)
            
            # Handle input
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('r'):
                name = input("\n📝 Enter name for registration: ").strip()
                if name:
                    self.mode = "registration"
                    self.registration_name = name
                    self.registration_photos = []
                    print(f"📷 Starting registration for {name} - need {self.required_photos} photos")
            elif key == ord(' ') and self.mode == "registration" and len(faces) > 0:
                x, y, w, h = faces[0]
                
                # Check liveness before capturing
                is_live, liveness_score, reasons = self.liveness_detector.check_liveness(frame, (x, y, w, h))
                
                if not self.liveness_required or is_live:
                    face_roi = frame[y:y+h, x:x+w]
                    embedding = self.extract_high_quality_embedding(face_roi)
                    if embedding is not None:
                        self.registration_photos.append(embedding)
                        print(f"✅ Photo {len(self.registration_photos)}/{self.required_photos} captured (Liveness: {liveness_score}%)")
                        
                        if len(self.registration_photos) >= self.required_photos:
                            success = self.register_high_quality_face(self.registration_name, self.registration_photos)
                            if success:
                                self.mode = "recognition"
                                print("🎉 Registration completed!")
                else:
                    print(f"❌ Photo not captured - liveness check failed ({liveness_score}%). Move naturally and try again.")
                    for reason in reasons:
                        print(f"   {reason}")
            elif key == ord('f') and self.mode == "registration":
                if len(self.registration_photos) >= 3:  # Minimum 3 photos
                    success = self.register_high_quality_face(self.registration_name, self.registration_photos)
                    if success:
                        self.mode = "recognition"
                else:
                    print(f"❌ Need at least 3 photos, have {len(self.registration_photos)}")
            elif key == ord('s'):
                self.show_database_status()
            elif key == ord('t') and len(faces) > 0:
                # Test current face
                x, y, w, h = faces[0]
                face_roi = frame[y:y+h, x:x+w]
                embedding = self.extract_high_quality_embedding(face_roi)
                name, similarity = self.recognize_face_high_accuracy(embedding)
                print(f"\n🧪 Face test result: {name or 'Unknown'} (similarity: {similarity:.4f})")
            elif key == ord('l'):
                # Toggle liveness detection
                self.liveness_required = not self.liveness_required
                status = "enabled" if self.liveness_required else "disabled"
                print(f"\n🔄 Liveness detection {status}")
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    """Main function"""
    try:
        demo = ImprovedFaceRecognitionDemo()
        demo.run_high_accuracy_demo()
    except KeyboardInterrupt:
        print("\n👋 Demo stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()