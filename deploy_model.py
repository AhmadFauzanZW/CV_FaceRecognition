# LFW Face Recognition Model Deployment
import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import timm
import torch.nn as nn
import numpy as np

# Load model info
model_info = torch.load('lfw_face_recognition_model.pth', map_location='cpu')
class_names = model_info['class_names']
num_classes = len(class_names)

print(f"Loaded LFW Face Recognition Model")
print(f"Classes: {num_classes}")
print(f"Training accuracy: {model_info.get('training_accuracy', 'N/A')}%")

# Recreate model architecture
class FaceRecognitionModel(nn.Module):
    def __init__(self, num_classes, model_name='efficientnet_b2', embedding_dim=512):
        super().__init__()
        self.backbone = timm.create_model(model_name, pretrained=False, num_classes=0, drop_rate=0.3)
        
        # Get backbone dimension
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            backbone_features = self.backbone(dummy_input)
            backbone_dim = backbone_features.shape[1]
        
        self.embedding = nn.Sequential(
            nn.Linear(backbone_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2)
        )
        
        self.classifier = nn.Sequential(
            nn.Linear(embedding_dim, embedding_dim // 2),
            nn.BatchNorm1d(embedding_dim // 2),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(embedding_dim // 2, num_classes)
        )
    
    def forward(self, x):
        features = self.backbone(x)
        embeddings = self.embedding(features)
        logits = self.classifier(embeddings)
        return logits, embeddings

# Load model
print("Loading model weights...")
model = FaceRecognitionModel(num_classes=num_classes)
model.load_state_dict(model_info['model_state_dict'])
model.eval()

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def predict_face(image_path, top_k=5):
    """Predict face identity with top-k results"""
    try:
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0)
        
        with torch.no_grad():
            logits, embeddings = model(input_tensor)
            probs = F.softmax(logits, dim=1)
            top_probs, top_indices = torch.topk(probs, top_k)
        
        results = []
        for i in range(top_k):
            class_idx = top_indices[0][i].item()
            confidence = top_probs[0][i].item()
            class_name = class_names[class_idx]
            results.append((class_name, confidence))
        
        return results
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return []

def get_face_embedding(image_path):
    """Extract normalized face embedding for similarity comparison"""
    try:
        image = Image.open(image_path).convert('RGB')
        input_tensor = transform(image).unsqueeze(0)
        
        with torch.no_grad():
            _, embeddings = model(input_tensor)
            normalized_embedding = F.normalize(embeddings, p=2, dim=1)
        
        return normalized_embedding.squeeze().numpy()
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def compare_faces(image1_path, image2_path):
    """Compare two faces and return similarity score"""
    emb1 = get_face_embedding(image1_path)
    emb2 = get_face_embedding(image2_path)
    
    if emb1 is not None and emb2 is not None:
        similarity = np.dot(emb1, emb2)  # Cosine similarity
        return similarity
    return None

# Example usage:
if __name__ == "__main__":
    # Predict identity
    # results = predict_face('path/to/face/image.jpg')
    # print("Top predictions:")
    # for name, confidence in results:
    #     print(f"  {name}: {confidence:.2%}")
    
    # Compare faces
    # similarity = compare_faces('image1.jpg', 'image2.jpg')
    # if similarity is not None:
    #     print(f"Face similarity: {similarity:.4f}")
    #     if similarity > 0.7:
    #         print("Same person (high confidence)")
    #     elif similarity > 0.5:
    #         print("Possibly same person (medium confidence)")
    #     else:
    #         print("Different person (low similarity)")
    
    print("Model ready for face recognition!")
