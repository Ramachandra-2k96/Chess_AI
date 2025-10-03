import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from edgenext import edgenext_xx_small_backbone
from torch.nn import functional as F
import os
# --------------------------
# Define model
# --------------------------
class ChessBoardClassifier(nn.Module):
    def __init__(self, backbone_fn, num_classes=13, pretrained=False):
        super().__init__()
        self.backbone = backbone_fn(pretrained=pretrained)
        feature_dim = 168
        self.fc = nn.Linear(feature_dim, 64 * num_classes)
        self.num_classes = num_classes

    def forward(self, x):
        features = self.backbone(x)
        out = self.fc(features)
        out = out.view(-1, 64, self.num_classes)
        return out

model = ChessBoardClassifier(edgenext_xx_small_backbone, num_classes=13, pretrained=False)
model.eval()

# --------------------------
# Preprocessing
# --------------------------
def preprocess_image(image_path, img_size=256):
    img = Image.open(image_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])
    return transform(img).unsqueeze(0)  # (1,3,H,W)

# --------------------------
# Map classes
# --------------------------
PIECE_CLASSES = [
    'P', 'N', 'B', 'R', 'Q', 'K',  # White
    'p', 'n', 'b', 'r', 'q', 'k',  # Black
    None                            # Empty
]
CLASS_MAP = {p: i for i, p in enumerate(PIECE_CLASSES) if p is not None}
CLASS_MAP[None] = 12  # empty

# --------------------------
# Convert FEN string (with - instead of /) to 64-class labels
# --------------------------
def fen_to_labels(fen_str):
    """
    fen_str: 'rnbqkbnr-pppppppp-8-8-8-8-PPPPPPPP-RNBQKBNR' style
    Returns: torch.LongTensor shape (64,)
    """
    rows = fen_str.split('-')
    labels = []
    for row in rows:
        for c in row:
            if c.isdigit():
                labels.extend([12] * int(c))  # empty squares
            else:
                labels.append(CLASS_MAP[c])
    return torch.tensor(labels, dtype=torch.long)  # (64,)

# --------------------------
# Convert predictions to FEN
# --------------------------
def predictions_to_fen(preds):
    fen_rows = []
    for rank in range(8):
        row_str = ''
        empty_count = 0
        for file in range(8):
            idx = rank * 8 + file
            piece_idx = preds[idx].item()
            piece = PIECE_CLASSES[piece_idx]
            if piece is None:
                empty_count += 1
            else:
                if empty_count > 0:
                    row_str += str(empty_count)
                    empty_count = 0
                row_str += piece
        if empty_count > 0:
            row_str += str(empty_count)
        fen_rows.append(row_str)
    return '/'.join(fen_rows)

# --------------------------
# Inference + loss
# --------------------------

def focal_loss(logits, targets, gamma=2.0, reduction='mean'):
    """
    Args:
        logits: (B, 64, num_classes)
        targets: (B, 64)
        gamma: focusing parameter
        reduction: 'mean' or 'sum'
    """
    B, S, C = logits.shape
    logits = logits.view(-1, C)       # (B*64, num_classes)
    targets = targets.view(-1)        # (B*64,)

    ce_loss = F.cross_entropy(logits, targets, reduction='none')  # (B*64,)
    pt = torch.exp(-ce_loss)
    loss = ((1 - pt) ** gamma) * ce_loss

    if reduction == 'mean':
        return loss.mean()
    elif reduction == 'sum':
        return loss.sum()
    else:
        return loss

# --------------------------
# Updated predict_and_compute_loss with Focal Loss
# --------------------------
def predict_and_compute_loss(image_path, fen_path_format, gamma=2.0):
    x = preprocess_image(image_path)  # (1,3,H,W)
    target_labels = fen_to_labels(fen_path_format).unsqueeze(0)  # (1,64)

    with torch.no_grad():
        out = model(x)  # (1,64,13)
        preds = out.argmax(-1).squeeze(0)  # (64,)
        fen_pred = predictions_to_fen(preds)

        # Compute focal loss
        loss = focal_loss(out, target_labels, gamma=gamma)

    return fen_pred, loss.item()


def fen_from_path(image_path, use_slash=True):
    """
    Extracts FEN string from an image path.
    
    Args:
        image_path (str): Full path, e.g., 'parsed_chess/train/rRr5-2PQ1pk1-3Bp3-3nP3-7p-4b2P-6PK-8.png'
        use_slash (bool): Whether to return standard FEN with '/' instead of '-'
    
    Returns:
        str: FEN string
    """
    # Get filename without extension
    filename = os.path.basename(image_path)
    name, _ = os.path.splitext(filename)
    
    # Replace - with / if requested
    if use_slash:
        fen = name.replace('-', '/')
    else:
        fen = name
    return fen

# --------------------------
# Example usage
# --------------------------
# image_path = "parsed_chess/train/rRr5-2PQ1pk1-3Bp3-3nP3-7p-4b2P-6PK-8.png"  # replace with actual image
# fen_path = fen_from_path(image_path, use_slash=False)  # 'rRr5-2PQ1pk1-3Bp3-3nP3-7p-4b2P-6PK-8'
# pred_fen, loss_val = predict_and_compute_loss(image_path, fen_path)
# print("Predicted FEN:", pred_fen)
# print("Loss:", loss_val)
