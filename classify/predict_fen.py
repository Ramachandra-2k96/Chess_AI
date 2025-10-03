import torch
import argparse
from PIL import Image
from torchvision import transforms
from model import model, predictions_to_fen

# --------------------------
# Device
# --------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------
# Load Model
# --------------------------
checkpoint_path = "./checkpoints_new/best_model.pth"
checkpoint = torch.load(checkpoint_path)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

# --------------------------
# Inference Transform
# --------------------------
inference_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.7543, 0.5811, 0.4100], std=[0.2985, 0.2423, 0.2104])
])

# --------------------------
# Function to Predict FEN
# --------------------------
def predict_fen(image_path):
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    image = inference_transform(image).unsqueeze(0).to(device)  # Add batch dimension
    
    with torch.no_grad():
        output = model(image)
        preds = output.argmax(dim=-1).squeeze(0)  # (64,)
        fen = predictions_to_fen(preds)
    
    return fen

# --------------------------
# Main
# --------------------------
if __name__ == "__main__":
    image_path = "./test_image1.png"
    image_path = "./image2.png"
    image_path = "./image1.png"
    predicted_fen = predict_fen(image_path)
    print(f"Predicted FEN: {predicted_fen}")