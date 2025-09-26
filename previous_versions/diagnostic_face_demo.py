"""
Diagnostic Face Recognition Demo
===============================

This version will diagnose why similarity scores are low and fix the embedding extraction.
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

class DiagnosticEfficientNetFaceModel(nn.Module):
    """Exact replica of your notebook's EfficientNet model"""
    
    def __init__(self, num_classes, embedding_dim=512):
        super().__init__()
        self.num_classes = num_classes
        self.embedding_dim = embedding_dim
        
        # Load pretrained EfficientNet-B2 (exact same as notebook)
        self.backbone = timm.create_model(
            'efficientnet_b2', 
            pretrained=False,  # Will load your trained weights
            num_classes=0,     # Remove classification head
            drop_rate=0.3
        )
        
        # Get feature dimensions exactly like notebook
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            backbone_features = self.backbone(dummy_input)
            self.backbone_dim = backbone_features.shape[1]
        
        print(f"🔍 Backbone dimension: {self.backbone_dim}")
        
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
        """Initialize weights exactly like notebook"""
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
        """Extract normalized embeddings for similarity computation"""
        with torch.no_grad():
            features = self.backbone(x)
            embeddings = self.embedding(features)
            # L2 normalize (very important for cosine similarity!)
            embeddings = nn.functional.normalize(embeddings, p=2, dim=1)
            return embeddings

class DiagnosticDemo:
    """Diagnostic demo to fix similarity scores"""
    
    def __init__(self, model_path="saved_models/best_model_efficientnet_b2.pth"):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"🖥️  Using device: {self.device}")
        
        # Load and diagnose model
        self.model = None
        self.model_loaded_correctly = False
        self.load_and_diagnose_model(model_path)
        
        # Face detection
        self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        
        # EXACT SAME TRANSFORMS AS NOTEBOOK
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Initialize database
        self.face_database = self.init_database()
        
    def load_and_diagnose_model(self, model_path):
        """Load model with detailed diagnostics"""
        print(f"\n🔍 DIAGNOSING MODEL LOADING...")
        print("="*50)
        
        if not os.path.exists(model_path):
            print(f"❌ Model file not found: {model_path}")
            return
        
        try:
            # Load checkpoint
            print("📂 Loading checkpoint...")
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # Analyze checkpoint structure
            print(f"📋 Checkpoint keys: {list(checkpoint.keys())}")
            
            if 'model_state_dict' in checkpoint:
                state_dict = checkpoint['model_state_dict']
                num_classes = checkpoint.get('num_classes', 423)
                embedding_dim = checkpoint.get('embedding_dim', 512)
                
                print(f"📊 Model config from checkpoint:")
                print(f"   Classes: {num_classes}")
                print(f"   Embedding dim: {embedding_dim}")
                print(f"   Best val acc: {checkpoint.get('best_val_acc', 'Unknown')}")
            else:
                print("⚠️  No model_state_dict found, using checkpoint directly")
                state_dict = checkpoint
                num_classes = 423
                embedding_dim = 512
            
            # Create model with exact architecture
            print("🏗️  Creating model with exact architecture...")
            self.model = DiagnosticEfficientNetFaceModel(num_classes, embedding_dim)
            
            # Load state dict and check matches
            print("⚙️  Loading state dict...")
            missing_keys, unexpected_keys = self.model.load_state_dict(state_dict, strict=False)
            
            print(f"📈 State dict loading results:")
            print(f"   Missing keys: {len(missing_keys)}")
            print(f"   Unexpected keys: {len(unexpected_keys)}")
            
            if len(missing_keys) == 0 and len(unexpected_keys) == 0:
                print("✅ PERFECT MATCH - All weights loaded correctly!")
                self.model_loaded_correctly = True
            elif len(missing_keys) < 5 and len(unexpected_keys) < 5:
                print("⚠️  Minor mismatches, but mostly loaded correctly")
                self.model_loaded_correctly = True
            else:
                print("❌ Major mismatches - embeddings may be random")
                self.model_loaded_correctly = False
                print(f"   Missing: {missing_keys[:3]}...")
                print(f"   Unexpected: {unexpected_keys[:3]}...")
            
            self.model.to(self.device)
            self.model.eval()
            
            # Test model output
            print("🧪 Testing model output...")
            with torch.no_grad():
                test_input = torch.randn(1, 3, 224, 224).to(self.device)
                logits, embeddings = self.model(test_input)
                normalized_embeddings = self.model.get_embeddings(test_input)
                
                print(f"   Input shape: {test_input.shape}")
                print(f"   Logits shape: {logits.shape}")
                print(f"   Embeddings shape: {embeddings.shape}")
                print(f"   Normalized embeddings shape: {normalized_embeddings.shape}")
                print(f"   Embedding norm: {torch.norm(normalized_embeddings).item():.4f}")
                
                if abs(torch.norm(normalized_embeddings).item() - 1.0) < 0.01:
                    print("✅ Embeddings are properly normalized!")
                else:
                    print("❌ Embeddings normalization issue!")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            import traceback
            traceback.print_exc()
    
    def init_database(self):
        """Initialize database and show contents"""
        db_path = "face_database.db"
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        cursor.execute('SELECT name, photos_count, registration_date FROM registered_faces')
        rows = cursor.fetchall()
        
        conn.close()
        
        print(f"\n📊 EXISTING DATABASE:")
        if rows:
            for name, photos, date in rows:
                print(f"   ✅ {name}: {photos} photos, registered {date[:10]}")
        else:
            print("   ❌ No registered faces found")
        
        return db_path
    
    def extract_face_embedding(self, face_image):
        """Extract face embedding with diagnostics"""
        if self.model is None:
            print("❌ Model not loaded")
            return None
        
        try:
            # Preprocess image
            input_tensor = self.transform(face_image).unsqueeze(0).to(self.device)
            
            # Extract embeddings using the EXACT method from notebook
            with torch.no_grad():
                embeddings = self.model.get_embeddings(input_tensor)
            
            return embeddings.cpu().numpy().flatten()
        
        except Exception as e:
            print(f"❌ Error extracting embedding: {e}")
            return None
    
    def test_similarity_with_database(self, face_embedding):
        """Test similarity with detailed analysis"""
        if face_embedding is None:
            return None, 0.0
        
        print(f"\n🔍 DETAILED SIMILARITY ANALYSIS:")
        print("="*40)
        
        # Load registered embeddings
        conn = sqlite3.connect(self.face_database)
        cursor = conn.cursor()
        cursor.execute('SELECT name, embedding FROM registered_faces')
        rows = cursor.fetchall()
        conn.close()
        
        if not rows:
            print("❌ No registered faces in database")
            return None, 0.0
        
        best_match = None
        best_similarity = 0.0
        
        for name, embedding_bytes in rows:
            try:
                registered_embedding = pickle.loads(embedding_bytes)
                
                # Ensure both are numpy arrays
                if isinstance(face_embedding, torch.Tensor):
                    face_embedding = face_embedding.cpu().numpy().flatten()
                if isinstance(registered_embedding, torch.Tensor):
                    registered_embedding = registered_embedding.cpu().numpy().flatten()
                
                # Check embedding properties
                print(f"📊 {name}:")
                print(f"   Current embedding shape: {face_embedding.shape}")
                print(f"   Registered embedding shape: {registered_embedding.shape}")
                print(f"   Current embedding norm: {np.linalg.norm(face_embedding):.4f}")
                print(f"   Registered embedding norm: {np.linalg.norm(registered_embedding):.4f}")
                
                # Cosine similarity
                similarity = np.dot(face_embedding, registered_embedding) / (
                    np.linalg.norm(face_embedding) * np.linalg.norm(registered_embedding)
                )
                
                print(f"   Cosine similarity: {similarity:.4f}")
                
                # Additional metrics
                euclidean_distance = np.linalg.norm(face_embedding - registered_embedding)
                print(f"   Euclidean distance: {euclidean_distance:.4f}")
                
                if similarity > best_similarity:
                    best_similarity = similarity
                    best_match = name
                
                print()
                
            except Exception as e:
                print(f"❌ Error processing {name}: {e}")
        
        print(f"🎯 BEST MATCH: {best_match} with similarity {best_similarity:.4f}")
        
        # Provide improvement suggestions
        if best_similarity < 0.5:
            print("\n💡 IMPROVEMENT SUGGESTIONS:")
            if not self.model_loaded_correctly:
                print("   1. ⚠️  Model weights may not be loaded correctly")
                print("   2. 🔧 Try re-registering your face with current model")
                print("   3. 🎯 Lower the similarity threshold to 0.25")
            else:
                print("   1. 📷 Re-register with better lighting conditions")
                print("   2. 📐 Ensure face is centered and well-lit")
                print("   3. 🔄 Register multiple angles/expressions")
        
        return best_match, best_similarity
    
    def run_diagnostic(self):
        """Run comprehensive diagnostic"""
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("❌ Cannot open camera")
            return
        
        print(f"\n🎯 DIAGNOSTIC MODE")
        print("="*50)
        print("📋 Press 't' to test current face similarity")
        print("📋 Press 'r' to re-register with current model")
        print("📋 Press 'q' to quit")
        print("="*50)
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)
            
            # Detect faces
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)
            
            # Draw faces and info
            for (x, y, w, h) in faces:
                cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
                cv2.putText(frame, "Face detected", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            
            # Show model status
            status_color = (0, 255, 0) if self.model_loaded_correctly else (0, 0, 255)
            status_text = "Model: OK" if self.model_loaded_correctly else "Model: ISSUE"
            cv2.putText(frame, status_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
            
            cv2.putText(frame, "Press 't' to test similarity", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(frame, "Press 'r' to re-register", (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            cv2.imshow('Diagnostic Face Recognition', frame)
            
            key = cv2.waitKey(1) & 0xFF
            
            if key == ord('q'):
                break
            elif key == ord('t') and len(faces) > 0:
                # Test similarity with current face
                x, y, w, h = faces[0]
                face_roi = frame[y:y+h, x:x+w]
                embedding = self.extract_face_embedding(face_roi)
                self.test_similarity_with_database(embedding)
            elif key == ord('r'):
                # Re-register with current model
                name = input("\n📝 Enter name for re-registration: ").strip()
                if name and len(faces) > 0:
                    self.re_register_face(frame, faces[0], name)
        
        cap.release()
        cv2.destroyAllWindows()
    
    def re_register_face(self, frame, face_coords, name):
        """Re-register face with current model"""
        x, y, w, h = face_coords
        face_roi = frame[y:y+h, x:x+w]
        
        embedding = self.extract_face_embedding(face_roi)
        if embedding is not None:
            # Save to database
            conn = sqlite3.connect(self.face_database)
            cursor = conn.cursor()
            
            embedding_bytes = pickle.dumps(embedding)
            
            cursor.execute('''
                INSERT OR REPLACE INTO registered_faces 
                (name, embedding, photos_count, registration_date)
                VALUES (?, ?, ?, ?)
            ''', (name, embedding_bytes, 1, datetime.now().isoformat()))
            
            conn.commit()
            conn.close()
            
            print(f"✅ Re-registered {name} with current model")
            
            # Test similarity immediately
            self.test_similarity_with_database(embedding)
        else:
            print("❌ Failed to extract embedding")

def main():
    """Run diagnostic"""
    try:
        demo = DiagnosticDemo()
        demo.run_diagnostic()
    except KeyboardInterrupt:
        print("\n👋 Diagnostic stopped by user")
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()