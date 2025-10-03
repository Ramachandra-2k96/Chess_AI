import os
from datasets import load_dataset
from PIL import Image
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing

# Load dataset
dataset_path = "./chess_dataset"
ds = load_dataset("bingbangboom/chess-puzzles-images-large", cache_dir=dataset_path)

# Output directory
output_dir = "./parsed_chess"
splits = {"train": "train", "validation": "val", "test": "test"}

# Create directories
for split_name in splits.values():
    os.makedirs(os.path.join(output_dir, split_name), exist_ok=True)

# Function to sanitize filename
def clean_filename(board_state: str) -> str:
    return board_state.replace("/", "-") + ".png"

# Function to process a single item
def process_item(item, output_dir, folder_name):
    img: Image.Image = item["image"]
    # Resize to 224x224
    img = img.resize((224, 224), Image.LANCZOS)
    # Clean filename
    filename = clean_filename(item["board_state"])
    # Save image
    save_path = os.path.join(output_dir, folder_name, filename)
    img.save(save_path)

# Function to save resized image
def save_split(split, folder_name):
    with ProcessPoolExecutor(max_workers=multiprocessing.cpu_count()) as executor:
        futures = [executor.submit(process_item, item, output_dir, folder_name) for item in ds[split]]
        for i, future in enumerate(as_completed(futures)):
            if i % 5000 == 0:
                print(f"[{split}] Processed {i} images...")

# Process splits
for split, folder in splits.items():
    print(f"Processing {split} split...")
    save_split(split, folder)

print("✅ All images saved successfully.")
