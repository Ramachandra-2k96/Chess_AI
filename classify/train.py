import torch
import torch.optim as optim
from model import model, focal_loss
from dataloader import ChessDataset
from torch.utils.data import DataLoader
import os
from tqdm import tqdm
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

# --------------------------
# Directories
# --------------------------
input_dirs = {
    "train": "../parsed_chess/images/train",
    "val": "../parsed_chess/images/val",
    "test": "../parsed_chess/images/test"
}
label_dirs = {
    "train": "../parsed_chess/labels/train",
    "val": "../parsed_chess/labels/val",
    "test": "../parsed_chess/labels/test"
}

# --------------------------
# Hyperparameters
# --------------------------
batch_size = 128
num_epochs = 50
learning_rate = 1e-3
gamma = 2.0  # focal loss parameter
warmup_epochs = 5
checkpoint_dir = "./checkpoints_new"
os.makedirs(checkpoint_dir, exist_ok=True)

# --------------------------
# Device
# --------------------------
device = "cuda" if torch.cuda.is_available() else "cpu"

# --------------------------
# Model, Optimizer
# --------------------------
model.to(device)
optimizer = optim.AdamW(model.parameters(), lr=learning_rate)

# --------------------------
# Scheduler
# --------------------------
warmup_scheduler = LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=warmup_epochs)
cosine_scheduler = CosineAnnealingLR(optimizer, T_max=num_epochs - warmup_epochs)
scheduler = SequentialLR(optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_epochs])

# --------------------------
# Datasets and Dataloaders
# --------------------------
train_dataset = ChessDataset(input_dirs["train"], label_dirs["train"])
val_dataset = ChessDataset(input_dirs["val"], label_dirs["val"], is_train=False)
test_dataset = ChessDataset(input_dirs["test"], label_dirs["test"], is_train=False)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=8)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=8)
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=8)

# --------------------------
# Checkpoint functions
# --------------------------
def save_checkpoint(epoch, loss, is_best=False):
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'loss': loss,
    }
    if is_best:
        torch.save(checkpoint, os.path.join(checkpoint_dir, 'best_model.pth'))
        print(f"Saved best model at epoch {epoch}")
    torch.save(checkpoint, os.path.join(checkpoint_dir, 'latest_model.pth'))

def load_checkpoint():
    latest_path = os.path.join(checkpoint_dir, 'latest_model.pth')
    if os.path.exists(latest_path):
        checkpoint = torch.load(latest_path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        best_loss = checkpoint.get('loss', float('inf'))
        print(f"Resumed from epoch {start_epoch}")
        return start_epoch, best_loss
    return 0, float('inf')

# --------------------------
# Training and Validation
# --------------------------
def train_one_epoch(epoch):
    model.train()
    total_loss = 0
    with tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs} [Train]") as pbar:
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = focal_loss(outputs, labels, gamma=gamma)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / len(train_loader)

def validate():
    model.eval()
    total_loss = 0
    with torch.no_grad():
        with tqdm(val_loader, desc="Validating") as pbar:
            for images, labels in pbar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = focal_loss(outputs, labels, gamma=gamma)
                total_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")
    return total_loss / len(val_loader)

# --------------------------
# Main Training Loop
# --------------------------
if __name__ == "__main__":
    start_epoch, best_val_loss = load_checkpoint()
    
    for epoch in range(start_epoch, num_epochs):
        train_loss = train_one_epoch(epoch)
        val_loss = validate()
        
        print(f"Epoch {epoch+1}: Train Loss: {train_loss:.4f}, Val Lossload_checkpoint: {val_loss:.4f}")
        
        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(epoch, val_loss, is_best=True)
        
        # Save latest
        save_checkpoint(epoch, val_loss)
        
        # Step scheduler
        scheduler.step()
    
    print("Training completed!")
    
    # Optional: Test on test set
    model.eval()
    test_loss = 0
    with torch.no_grad():
        with tqdm(test_loader, desc="Testing") as pbar:
            for images, labels in pbar:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = focal_loss(outputs, labels, gamma=gamma)
                test_loss += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}")
    print(f"Test Loss: {test_loss / len(test_loader):.4f}")
