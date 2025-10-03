import os
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from torchvision import transforms
import random
from PIL import ImageFilter
import torchvision.transforms.functional as TF

class BookStyleAugment:
    def __init__(self, img_size=224):
        self.base = transforms.Resize((img_size, img_size))
    
    def __call__(self, img):
        img = self.base(img)

        # 1. Random blur to simulate bad scan/ink bleeding
        if random.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))

        # 2. Random affine distortions (rotation, skew, scale)
        if random.random() < 0.4:
            angle = random.uniform(-5, 5)   # slight tilt
            translate = (random.uniform(-5, 5), random.uniform(-5, 5))
            scale = random.uniform(0.9, 1.1)
            shear = random.uniform(-5, 5)
            img = TF.affine(img, angle=angle, translate=translate,
                            scale=scale, shear=shear)

        # 3. Random erased patches (simulate ink missing / smudges)
        if random.random() < 0.3:
            img = TF.to_tensor(img)
            _, h, w = img.shape
            for _ in range(random.randint(1, 3)):
                x = random.randint(0, w-1)
                y = random.randint(0, h-1)
                h_erase = random.randint(5, 20)
                w_erase = random.randint(5, 20)
                img[:, y:y+h_erase, x:x+w_erase] = 1.0  # white patch
            img = TF.to_pil_image(img)

        # 4. Random contrast/brightness jitter (simulate faded ink or dark scans)
        if random.random() < 0.5:
            img = TF.adjust_contrast(img, random.uniform(0.5, 1.5))
            img = TF.adjust_brightness(img, random.uniform(0.7, 1.3))

        return img

class ChessDataset(Dataset):
    def __init__(self, image_dir, label_dir, is_train=True):
        self.image_dir = image_dir
        self.label_dir = label_dir
        mean = [0.7543, 0.5811, 0.4100]
        std = [0.2985, 0.2423, 0.2104]
        self.image_files = [f for f in os.listdir(image_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        if is_train:
            self.transform = transforms.Compose([
                BookStyleAugment(img_size=224),
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ])
        else:
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean, std)
            ])

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_name = self.image_files[idx]
        img_path = os.path.join(self.image_dir, img_name)
        label_name = os.path.splitext(img_name)[0] + '.pt'
        label_path = os.path.join(self.label_dir, label_name)

        # Load image
        image = Image.open(img_path).convert('RGB')
        image = self.transform(image)

        # Load label
        label = torch.load(label_path)

        return image, label