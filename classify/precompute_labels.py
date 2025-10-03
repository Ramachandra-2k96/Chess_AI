import os
import torch
from model import fen_from_path, fen_to_labels
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# Input and output directories
input_dirs = {
    "train": "./parsed_chess/images/train",
    "val": "./parsed_chess/images/val",
    "test": "./parsed_chess/images/test"
}
output_dirs = {
    "train": "./parsed_chess/labels/train",
    "val": "./parsed_chess/labels/val",
    "test": "./parsed_chess/labels/test"
}

# Create output directories
for dir_path in output_dirs.values():
    os.makedirs(dir_path, exist_ok=True)

# Function to process a single image
def process_image(image_path, output_dir):
    fen = fen_from_path(image_path, use_slash=False)
    labels = fen_to_labels(fen)  # Should return (64,) tensor
    # Save as .pt
    base_name = os.path.splitext(os.path.basename(image_path))[0] + '.pt'
    save_path = os.path.join(output_dir, base_name)
    torch.save(labels, save_path)

# Function to process a split
def process_split(split):
    input_dir = input_dirs[split]
    output_dir = output_dirs[split]
    image_files = [os.path.join(input_dir, f) for f in os.listdir(input_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    print(f"[{split}] Starting processing {len(image_files)} images...")
    with ProcessPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
        futures = [executor.submit(process_image, img_path, output_dir) for img_path in image_files]
        for i, future in enumerate(as_completed(futures)):
            if i % 10000 == 0:
                print(f"[{split}] Processed {i} labels...", flush=True)
    print(f"[{split}] Total processed: {len(image_files)} labels.")

# Process all splits
for split in input_dirs.keys():
    print(f"Processing {split} split...")
    process_split(split)

print("✅ All labels saved successfully.")