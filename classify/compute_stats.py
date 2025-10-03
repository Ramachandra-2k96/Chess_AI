import torch
from dataloader import ChessDataset
from torch.utils.data import DataLoader
import numpy as np

# Directories
input_dir = "./parsed_chess/images/train"
label_dir = "./parsed_chess/labels/train"

# Dataset
dataset = ChessDataset(input_dir, label_dir)
dataloader = DataLoader(dataset, batch_size=256, shuffle=False, num_workers=8)

# Compute mean and std
def compute_mean_std(dataloader):
    mean = 0.0
    std = 0.0
    total_images = 0
    for images, _ in dataloader:
        batch_samples = images.size(0)
        images = images.view(batch_samples, images.size(1), -1)
        mean += images.mean(2).sum(0)
        std += images.std(2).sum(0)
        total_images += batch_samples
    
    mean /= total_images
    std /= total_images
    return mean, std

mean, std = compute_mean_std(dataloader)
print(f"Mean: {mean}")
print(f"Std: {std}")