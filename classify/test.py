import torch
from model import model
from dataloader import ChessDataset
from torch.utils.data import DataLoader
from tqdm import tqdm

# --------------------------
# Directories
# --------------------------
input_dir = "./parsed_chess/images/test"
label_dir = "./parsed_chess/labels/test"

# --------------------------
# Device
# --------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------
# Load Model
# --------------------------
checkpoint_path = "./checkpoints/best_model.pth"
checkpoint = torch.load(checkpoint_path)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

# --------------------------
# Dataset and Dataloader
# --------------------------
test_dataset = ChessDataset(input_dir, label_dir)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=8)

# --------------------------
# Test and Calculate Per-Square Accuracy
# --------------------------
correct_per_square = torch.zeros(64).to(device)
total_samples = 0

with torch.no_grad():
    with tqdm(test_loader, desc="Testing") as pbar:
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=-1)  # (batch, 64)
            
            # Correct predictions per square
            batch_correct = (preds == labels).float()  # (batch, 64)
            correct_per_square += batch_correct.sum(dim=0)
            
            total_samples += images.size(0)
            
            # Update progress
            pbar.set_postfix(total_samples=total_samples)

# Calculate accuracies
accuracy_per_square = correct_per_square / total_samples
overall_accuracy = accuracy_per_square.mean()

print("Per-Square Accuracy:")
for i in range(64):
    print(f"Square {i}: {accuracy_per_square[i].item():.4f}")

print(f"\nOverall Accuracy: {overall_accuracy.item():.4f}")