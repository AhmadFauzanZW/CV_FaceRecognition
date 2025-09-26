"""
Ultra-Simple Face Demo - No Liveness Checking
============================================

Simplified version with no liveness detection for easy testing.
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
from collections import deque

# Same model architecture
class EfficientNetFaceRecognizer(nn.Module):
    def __init__(self, num_classes=423, embedding_size=512):
        super().__init__()
        
        self.backbone = efficientnet_b2(pretrained=False)  
        num_features = 1408
        
        self.embedding = nn.Sequential(
            nn.Linear(num_features, embedding_size),
            nn.BatchNorm1d(embedding_size),
            nn.ReLU()
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(embedding_size, embedding_size),
            nn.BatchNorm1d(embedding_size),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(embedding_size, num_classes)
        )
        
        self.backbone.classifier = nn.Identity()
    
    def forward(self, x):
        features = self.backbone(x)
        embeddings = self.embedding(features)
        output = self.classifier(embeddings)
        return output
    
    def extract_features(self, x):
        with torch.no_grad():
            features = self.backbone(x)
            embeddings = self.embedding(features)
            return torch.nn.functional.normalize(embeddings, p=2, dim=1)

class FaceDatabase:
    def __init__(self, db_path="face_database.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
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
    
    def register_face(self, name, embeddings):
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
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT COUNT(*), SUM(recognition_count) FROM registered_faces')
        count, total_recognitions = cursor.fetchone()
        
        conn.close()
        
        return {
            'total_faces': count or 0,
            'total_recognitions': total_recognitions or 0
        }

class UltraSimpleFaceDemo:
    def __init__(self, model_path="saved_models/best_model_efficientnet_b2.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {self.device}")
        
        # Initialize model
        self.model = None
        self.load_model(model_path)
        
        # Initialize database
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
        
        # Demo parameters
        self.similarity_threshold = 0.6
        self.recognition_buffer = deque(maxlen=5)
        
        # UI state
        self.mode = "recognition"
        self.registration_name = ""
        self.registration_photos = []
        self.required_photos = 3  # Reduced for easier testing
        
        print("✅ Ultra-simple demo initialized (NO LIVENESS CHECKING)")
    
    def load_model(self, model_path):
        if not os.path.exists(model_path):
            print(f"❌ Model not found at {model_path}")
            print("🔧 Creating demo model without pretrained weights")
            self.model = EfficientNetFaceRecognizer(num_classes=423)
            self.model.to(self.device)
            self.model.eval()
            return
        
        try:
            self.model = EfficientNetFaceRecognizer(num_classes=423)
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=True)
            
            if isinstance(checkpoint, dict):
                if 'model_state_dict' in checkpoint:
                    state_dict = checkpoint['model_state_dict']
                elif 'state_dict' in checkpoint:
                    state_dict = checkpoint['state_dict']
                else:
                    state_dict = checkpoint
            else:
                state_dict = checkpoint
            
            self.model.load_state_dict(state_dict, strict=False)
            self.model.to(self.device)
            self.model.eval()
            
            print(f"✅ Model loaded successfully")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("🔧 Creating demo model without pretrained weights")
            
            self.model = EfficientNetFaceRecognizer(num_classes=423)
            self.model.to(self.device)
            self.model.eval()
    
    def detect_faces(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
        return faces
    
    def extract_face_embedding(self, face_image):
        if self.model is None:
            return None
        
        try:
            input_tensor = self.transform(face_image).unsqueeze(0).to(self.device)
            embedding = self.model.extract_features(input_tensor)
            return embedding.cpu().numpy().flatten()
        except Exception as e:
            print(f"Error extracting embedding: {e}")
            return None
    
    def recognize_face(self, face_embedding):
        if face_embedding is None:
            return None, 0.0
        
        registered_embeddings = self.face_database.get_all_embeddings()
        
        if not registered_embeddings:
            return None, 0.0
        
        best_match = None
        best_similarity = 0.0
        
        for name, registered_embedding in registered_embeddings.items():
            similarity = np.dot(face_embedding, registered_embedding) / (
                np.linalg.norm(face_embedding) * np.linalg.norm(registered_embedding)
            )
            
            if similarity > best_similarity:
                best_similarity = similarity
                best_match = name
        
        if best_similarity >= self.similarity_threshold:
            return best_match, best_similarity
        
        return None, best_similarity
    
    def process_frame(self, frame):
        processed_frame = frame.copy()
        
        faces = self.detect_faces(frame)
        
        for (x, y, w, h) in faces:
            face_region = frame[y:y+h, x:x+w]
            
            if face_region.size == 0:
                continue
            
            # Always green - no liveness check
            color = (0, 255, 0)
            cv2.rectangle(processed_frame, (x, y), (x+w, y+h), color, 2)
            
            if self.mode == "recognition":
                face_embedding = self.extract_face_embedding(face_region)
                name, similarity = self.recognize_face(face_embedding)
                
                if name:
                    self.recognition_buffer.append((name, similarity))
                    
                    if len(self.recognition_buffer) >= 3:
                        names = [n for n, s in self.recognition_buffer]
                        most_common = max(set(names), key=names.count)
                        
                        if names.count(most_common) >= 2:
                            self.face_database.update_recognition(most_common)
                            
                            avg_similarity = np.mean([s for n, s in self.recognition_buffer if n == most_common])
                            text = f"{most_common} ({avg_similarity:.2f})"
                            cv2.putText(processed_frame, text, (x, y-10), 
                                      cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                else:
                    cv2.putText(processed_frame, f"Unknown ({similarity:.2f})", (x, y-10),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            
            # Always show as "LIVE" 
            cv2.putText(processed_frame, "LIVE (No Check)", (x, y+h+20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        return processed_frame
    
    def draw_interface(self, frame):
        height, width = frame.shape[:2]
        
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (width, 60), (0, 0, 0), -1)
        
        mode_text = f"Mode: {self.mode.upper()} (NO LIVENESS CHECK)"
        cv2.putText(overlay, mode_text, (20, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        
        stats = self.face_database.get_statistics()
        stats_text = f"Registered: {stats['total_faces']} | Recognitions: {stats['total_recognitions']}"
        cv2.putText(overlay, stats_text, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        if self.mode == "registration" and self.registration_name:
            reg_text = f"Registering: {self.registration_name} ({len(self.registration_photos)}/{self.required_photos})"
            cv2.putText(overlay, reg_text, (20, height - 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            
            progress = len(self.registration_photos) / self.required_photos
            bar_width = 200
            bar_x, bar_y = 20, height - 15
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + bar_width, bar_y + 10), (50, 50, 50), -1)
            cv2.rectangle(overlay, (bar_x, bar_y), (bar_x + int(bar_width * progress), bar_y + 10), (0, 255, 255), -1)
        
        instructions = "Controls: 'r'=Register 'c'=Capture 'f'=Finish 'q'=Quit 's'=Stats"
        cv2.putText(overlay, instructions, (width - 600, height - 10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        return frame
    
    def start_registration(self, name):
        self.mode = "registration"
        self.registration_name = name
        self.registration_photos = []
        print(f"📷 Starting registration for: {name} (NO liveness check required)")
    
    def capture_registration_photo(self, frame):
        """Capture photo WITHOUT liveness check"""
        faces = self.detect_faces(frame)
        
        if len(faces) == 1:
            x, y, w, h = faces[0]
            face_region = frame[y:y+h, x:x+w]
            
            # Check minimum face size
            if w < 50 or h < 50:
                print("❌ Face too small - move closer to camera")
                return False
            
            # NO LIVENESS CHECK - just capture!
            self.registration_photos.append(face_region)
            print(f"📸 Captured photo {len(self.registration_photos)}/{self.required_photos} ✅")
            return True
            
        elif len(faces) == 0:
            print("❌ No face detected - ensure good lighting and face visible")
        else:
            print(f"❌ Multiple faces detected ({len(faces)}) - ensure only one person visible")
        
        return False
    
    def finish_registration(self):
        if len(self.registration_photos) >= 2:  # Even more lenient
            embeddings = []
            for photo in self.registration_photos:
                embedding = self.extract_face_embedding(photo)
                if embedding is not None:
                    embeddings.append(embedding)
            
            if len(embeddings) >= 2:
                success = self.face_database.register_face(self.registration_name, embeddings)
                
                if success:
                    print(f"✅ Successfully registered {self.registration_name} with {len(embeddings)} photos")
                else:
                    print(f"❌ Failed to register {self.registration_name}")
            else:
                print("❌ Failed to extract enough valid embeddings")
                success = False
            
            self.mode = "recognition"
            self.registration_name = ""
            self.registration_photos = []
            
            return success
        else:
            print(f"❌ Need at least 2 photos, only have {len(self.registration_photos)}")
            return False
    
    def run_demo(self):
        print("\n" + "="*60)
        print("🎯 ULTRA-SIMPLE FACE RECOGNITION DEMO")
        print("="*60)
        print("⚠️  NO LIVENESS DETECTION - FOR TESTING ONLY")
        print(f"🖥️  Device: {self.device}")
        print("🔴 Starting camera...")
        
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        print("✅ Camera ready!")
        print("\n📋 SIMPLE CONTROLS:")
        print("   'r' - Start registration")
        print("   'c' - Capture photo (NO liveness check)")
        print("   'f' - Finish registration")
        print("   's' - Show statistics")
        print("   'q' - Quit")
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                processed_frame = self.process_frame(frame)
                final_frame = self.draw_interface(processed_frame)
                
                cv2.imshow('Ultra-Simple Face Demo', final_frame)
                
                key = cv2.waitKey(1) & 0xFF
                
                if key == ord('q'):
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
                    stats = self.face_database.get_statistics()
                    print(f"\n📊 Stats: {stats['total_faces']} faces, {stats['total_recognitions']} recognitions")
        
        except KeyboardInterrupt:
            print("\n⏹️  Demo stopped")
        
        finally:
            cap.release()
            cv2.destroyAllWindows()
            print("✅ Demo ended")

def main():
    print("🚀 Starting Ultra-Simple Face Recognition Demo...")
    
    try:
        demo = UltraSimpleFaceDemo()
        demo.run_demo()
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()