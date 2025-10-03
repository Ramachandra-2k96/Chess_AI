import os
import random
from PIL import Image, ImageDraw, ImageFont
import concurrent.futures  # For multithreading
import itertools  # For ordered sampling

# Paths
CHESSBOARD_DIR = "/home/ramachandra/Desktop/Projects/1Oct/parsed_chess/images/coco/test"  # Chess board images
RANDOM_IMAGES_DIR = "/home/ramachandra/Desktop/Projects/1Oct/parsed_chess/images/coco/val2017"  # Random images
OUTPUT_DIR = "synthetic_dataset/"
IMAGES_DIR = os.path.join(OUTPUT_DIR, "images/")
LABELS_DIR = os.path.join(OUTPUT_DIR, "labels/")
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(LABELS_DIR, exist_ok=True)
IMG_SIZE = (595, 842)  # A4 aspect ratio (595x842 pixels at 72 DPI, ~1:1.414)

# Expanded chess book paragraphs for denser, book-like content
CHESS_PARAGRAPHS = [
    "The King's Indian Defense is one of the most popular and aggressive defenses against 1.d4. Black allows White to establish a strong pawn center with the intention of striking back later.",
    "In this position, White has a clear advantage in the center. The pawn structure favors White, but Black has dynamic piece play on the queenside.",
    "The Sicilian Defense leads to sharp tactical positions. White often gains space advantage while Black aims for counterplay on the half-open c-file.",
    "Central pawn breaks are crucial in closed positions. Timing is everything when deciding to advance pawns in the center.",
    "Rook endgames require precise calculation. Even a single tempo can make the difference between a draw and a win.",
    "The bishop pair is a significant advantage in open positions. Bishops control long diagonals and complement each other well.",
    "Knight outposts on the 5th or 6th rank can be devastating. A well-placed knight is often worth more than a bishop in closed positions.",
    "Pawn chains determine the strategic plan. Attack the base of the opponent's pawn chain to undermine their position.",
    "The isolated queen pawn provides dynamic possibilities but can become weak in the endgame. Proper piece coordination is essential.",
    "Prophylaxis is a key concept in positional chess. Preventing your opponent's plans is just as important as executing your own.",
    "Endgame technique is about converting advantages into wins. Patience and accuracy are key in simplified positions.",
    "Opening principles emphasize rapid development and king safety. Control the center and avoid early weaknesses.",
    "Middlegame strategy revolves around pawn structure and piece activity. Initiative often decides the outcome.",
    # Added many more for density
    "The French Defense invites White to build a strong pawn center, but Black can counter with ...c5 or ...f6 breaks.",
    "In the Ruy Lopez, White develops harmoniously while Black fights for equality in the center.",
    "Zugzwang is a powerful weapon in endgames, forcing the opponent to make disadvantageous moves.",
    "The Nimzo-Indian Defense pins the knight on c3, challenging White's control of the center.",
    "Attacking the king requires coordination of pieces and pawns. Open lines are essential for success.",
    "Defensive resources include counterattacks and simplification. Never underestimate the opponent's chances.",
    "The Queen's Gambit Declined leads to solid, positional battles where pawn structure is paramount.",
    "In blitz chess, calculation is secondary to intuition and pattern recognition.",
    "The Alekhine's Defense provokes weaknesses in White's position by attacking the center early.",
    "Endgame studies often reveal deep tactical motifs. Practice converting small advantages.",
    "The Caro-Kann Defense aims for a solid pawn structure, avoiding early complications.",
    "Piece activity is more important than material in many middlegame positions.",
    "The Benoni Defense allows Black to create imbalances with ...c5, leading to sharp play.",
    "Castling early provides king safety, but sometimes delaying it is necessary for development.",
    "The Scotch Game leads to open positions where tactics dominate over strategy.",
    "In closed openings, maneuvering is key. Patience is required to improve piece positions.",
    "The Pirc Defense invites White to overextend, creating counterplay opportunities.",
    "Rook lifts are powerful in attacks, bringing rooks to the seventh rank.",
    "The London System offers a solid setup for beginners, focusing on development.",
    "In the King's Gambit, White sacrifices a pawn for rapid development and attack.",
    "Endgame principles include the rule of the square and opposition in king and pawn endings.",
    "The Slav Defense is a reliable choice against 1.d4, leading to complex middlegames.",
    "Tactical motifs like pins, skewers, and forks are essential tools in chess.",
    "The English Opening transposes into various structures, offering flexibility.",
    "In the Dutch Defense, Black fianchettoes the king bishop for a kingside attack.",
    "The Reti Opening emphasizes hypermodern principles, controlling the center indirectly.",
    "Pawn storms on the kingside can create decisive attacks if timed correctly.",
    "The Grunfeld Defense challenges the center with ...d5, leading to dynamic play.",
    "In the Vienna Game, White aims for a quick kingside attack after 1.e4 e5 2.Nc3.",
    "The Four Knights Game leads to balanced positions with chances for both sides.",
    "Endgame conversion requires accurate play; even won positions can be lost with mistakes.",
    "The Trompowsky Attack surprises opponents with 1.d4 Nf6 2.Bg5, targeting the knight.",
    "Positional sacrifices improve piece activity and create long-term advantages.",
    "The Budapest Gambit offers Black quick development at the cost of a pawn.",
    "In the Italian Game, White develops pieces harmoniously for a central attack.",
    "The Hedgehog Setup in the English Opening provides flexibility and counterplay.",
    "King safety is paramount; always assess threats before launching your own attack.",
    "The Catalan Opening combines d4 and g3, leading to strategic battles.",
    "In the Philidor Defense, Black defends solidly against 1.e4 e5 2.Nf3 d6.",
    "The Evans Gambit sacrifices a pawn for rapid development in the Giuoco Piano.",
    "Endgame technique includes triangulation and zugzwang to gain an advantage.",
    "The Modern Defense with ...g6 and ...Bg7 prepares for kingside counterplay.",
    "Opening traps can win games quickly, but they require precise knowledge.",
    "The Stonewall Attack in the Dutch Defense creates a strong pawn chain.",
    "In the Scotch Gambit, White gambits a pawn for the initiative.",
    "The Colle System offers a simple setup for White with d4, Nf3, and e3.",
    "Tactical awareness is crucial; always look for checks, captures, and threats.",
]

def wrap_text(text, font, max_width, draw):
    """Wrap text to fit within max_width, with basic justification"""
    words = text.split()
    lines = []
    current_line = []
    
    for word in words:
        test_line = ' '.join(current_line + [word])
        bbox = draw.textbbox((0, 0), test_line, font=font)
        width = bbox[2] - bbox[0]
        
        if width <= max_width:
            current_line.append(word)
        else:
            if current_line:
                lines.append(' '.join(current_line))
            current_line = [word]
    
    if current_line:
        lines.append(' '.join(current_line))
    
    return lines

def create_text_bg(size=(595, 842), occupied_boxes=[], columns=3, page_num=1):
    """Create a book-like template with multi-column text, headers, footers, avoiding occupied areas"""
    bg = Image.new("RGB", size, "white")
    draw = ImageDraw.Draw(bg)
    
    try:
        font = ImageFont.truetype("arial.ttf", 12)  # Smaller font for density
        header_font = ImageFont.truetype("arial.ttf", 14)
        footer_font = ImageFont.truetype("arial.ttf", 10)
    except:
        font = ImageFont.load_default()
        header_font = font
        footer_font = font
    
    W, H = size
    margin = 30
    line_spacing = 16  # Tighter for book density
    paragraph_spacing = 20
    column_width = (W - 2 * margin - (columns - 1) * 15) // columns  # Space between columns
    column_x_starts = [margin + i * (column_width + 15) for i in range(columns)]
    
    # Add header (centered)
    header = "Chapter 5: Advanced Tactics"
    header_bbox = draw.textbbox((0, 0), header, font=header_font)
    header_width = header_bbox[2] - header_bbox[0]
    draw.text((W//2 - header_width//2, margin//2), header, fill=(0, 0, 0), font=header_font)
    
    # Add footer (page number)
    footer = f"Page {page_num}"
    footer_bbox = draw.textbbox((0, 0), footer, font=footer_font)
    footer_width = footer_bbox[2] - footer_bbox[0]
    draw.text((W//2 - footer_width//2, H - margin//2), footer, fill=(0, 0, 0), font=footer_font)
    
    # Template: Divide into columns and fill rows sequentially, skipping occupied areas
    y_start = margin + 30  # Below header
    y_end = H - margin - 30  # Above footer
    row_height = line_spacing
    
    paragraph_pool = CHESS_PARAGRAPHS.copy()
    random.shuffle(paragraph_pool)
    para_iter = iter(paragraph_pool)
    
    for col_idx in range(columns):
        x_start = column_x_starts[col_idx]
        y_pos = y_start
        
        while y_pos < y_end:
            try:
                paragraph = next(para_iter)
            except StopIteration:
                break  # No more paragraphs
            
            # Check if the current row overlaps with any occupied box
            row_box = (x_start, y_pos, x_start + column_width, y_pos + row_height)
            overlap = any(boxes_overlap(row_box, occ_box) for occ_box in occupied_boxes)
            if overlap:
                y_pos += row_height  # Skip this row
                continue
            
            # Wrap and draw the paragraph in this column
            lines = wrap_text(paragraph, font, column_width, draw)
            for line in lines:
                if y_pos >= y_end:
                    break
                # Double-check overlap for each line
                line_box = (x_start, y_pos, x_start + column_width, y_pos + row_height)
                if any(boxes_overlap(line_box, occ_box) for occ_box in occupied_boxes):
                    y_pos += row_height
                    continue
                draw.text((x_start, y_pos), line, fill=(0, 0, 0), font=font)
                y_pos += line_spacing
            
            y_pos += paragraph_spacing  # Space after paragraph
    
    return bg

def boxes_overlap(box1, box2, threshold=10):
    """Check if two boxes overlap with a threshold"""
    x1, y1, x2, y2 = box1
    x1_p, y1_p, x2_p, y2_p = box2
    
    # Add threshold padding
    x1 -= threshold
    y1 -= threshold
    x2 += threshold
    y2 += threshold
    
    # Check if boxes don't overlap
    if x2 < x1_p or x2_p < x1 or y2 < y1_p or y2_p < y1:
        return False
    return True

def iou(box1, box2):
    """Calculate Intersection over Union"""
    x1, y1, x2, y2 = box1
    x1_p, y1_p, x2_p, y2_p = box2
    
    xi1, yi1 = max(x1, x1_p), max(y1, y1_p)
    xi2, yi2 = min(x2, x2_p), min(y2, y2_p)
    inter_w, inter_h = max(0, xi2 - xi1), max(0, yi2 - yi1)
    intersection = inter_w * inter_h
    
    area1 = (x2 - x1) * (y2 - y1)
    area2 = (x2_p - x1_p) * (y2_p - y1_p)
    union = area1 + area2 - intersection
    
    return intersection / union if union > 0 else 0

def generate_page(image_id, boards_per_page=5, random_images_per_page=3, chess_iter=None, random_list=None):
    """Generate a synthetic chess book page with chess boards and random images, book-like placement"""
    W, H = IMG_SIZE
    placed_boxes = []
    bboxes = []  # Only for chessboards
    
    # Get available images
    all_boards = sorted(os.listdir(CHESSBOARD_DIR))  # Sort for ordered access
    all_random = os.listdir(RANDOM_IMAGES_DIR)
    
    if len(all_boards) < boards_per_page:
        boards_per_page = len(all_boards)
    if len(all_random) < random_images_per_page:
        random_images_per_page = len(all_random)
    
    # Select chess boards in order (using iterator to minimize repetition)
    if chess_iter is None:
        chess_iter = itertools.cycle(all_boards)
    board_files = [next(chess_iter) for _ in range(boards_per_page)]
    
    # Select random images randomly
    random_files = random.sample(all_random, random_images_per_page)
    
    # Combine all images to place (boards first, then random)
    all_images_to_place = [(bf, 'chess') for bf in board_files] + [(rf, 'random') for rf in random_files]
    random.shuffle(all_images_to_place)  # Shuffle placement order
    
    # Place images in book-like positions (e.g., top, bottom, between columns) without overlap
    book_positions = [
        # Top margin
        (W//2 - 150, 50, W//2 + 150, 250),
        # Bottom margin
        (W//2 - 150, H - 250, W//2 + 150, H - 50),
        # Left column area
        (50, H//3, 250, H//3 + 200),
        # Right column area
        (W - 250, H//3, W - 50, H//3 + 200),
        # Center
        (W//2 - 100, H//2 - 100, W//2 + 100, H//2 + 100),
    ]
    
    for img_file, img_type in all_images_to_place:
        if img_type == 'chess':
            img_path = os.path.join(CHESSBOARD_DIR, img_file)
        else:
            img_path = os.path.join(RANDOM_IMAGES_DIR, img_file)
        
        try:
            img = Image.open(img_path).convert("RGBA")
        except:
            continue
        
        # Resize proportionally to fit A4
        orig_w, orig_h = img.size
        scale = random.uniform(0.2, 0.4)
        new_w = int(W * scale)
        new_h = int(new_w * orig_h / orig_w)  # Maintain aspect ratio
        img = img.resize((new_w, new_h))
        
        # Try placing in predefined book-like positions without overlap
        placed = False
        random.shuffle(book_positions)  # Randomize order for variety
        for pos in book_positions:
            px, py, px2, py2 = pos
            pw, ph = px2 - px, py2 - py
            if new_w <= pw and new_h <= ph:
                x, y = px + (pw - new_w) // 2, py + (ph - new_h) // 2  # Center in position
                new_box = (x, y, x + new_w, y + new_h, img_type)
                
                # Check overlap
                if all(iou(new_box[:4], pb[:4]) == 0 for pb in placed_boxes):
                    placed_boxes.append(new_box)
                    placed = True
                    break
        
        if not placed:
            # Fallback to random placement if no book position fits
            for attempt in range(50):
                x = random.randint(20, W - new_w - 20)
                y = random.randint(60, H - new_h - 20)
                new_box = (x, y, x + new_w, y + new_h, img_type)
                
                if all(iou(new_box[:4], pb[:4]) == 0 for pb in placed_boxes):
                    placed_boxes.append(new_box)
                    placed = True
                    break
        
        if not placed:
            continue
    
    # Create background with multi-column text template avoiding all placed images
    bg = create_text_bg(IMG_SIZE, [box[:4] for box in placed_boxes], columns=3, page_num=image_id+1)  # 3 columns for book-like density
    
    # Paste images and create labels only for chessboards
    for box_info in placed_boxes:
        x, y, x2, y2, img_type = box_info
        new_w = x2 - x
        new_h = y2 - y
        
        # Load and paste the image
        if img_type == 'chess':
            img_file = board_files[len([b for b in placed_boxes[:placed_boxes.index(box_info)+1] if b[4] == 'chess']) - 1]
            img_path = os.path.join(CHESSBOARD_DIR, img_file)
        else:
            img_file = random_files[len([b for b in placed_boxes[:placed_boxes.index(box_info)+1] if b[4] == 'random']) - 1]
            img_path = os.path.join(RANDOM_IMAGES_DIR, img_file)
        
        try:
            img = Image.open(img_path).convert("RGBA")
            img = img.resize((new_w, new_h))
            bg.paste(img, (x, y), img)
        except:
            continue
        
        # Create YOLO bbox ONLY for chessboards
        if img_type == 'chess':
            x_center = (x + new_w / 2) / W
            y_center = (y + new_h / 2) / H
            w_norm = new_w / W
            h_norm = new_h / H
            bboxes.append(f"{x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}")
    
    # Save image and labels in separate folders
    img_path = os.path.join(IMAGES_DIR, f"page_{image_id}.jpg")
    txt_path = os.path.join(LABELS_DIR, f"page_{image_id}.txt")
    
    bg.save(img_path, quality=95)
    
    with open(txt_path, "w") as f:
        f.write("\n".join(bboxes))
    
    chess_count = len([b for b in placed_boxes if b[4] == 'chess'])
    random_count = len([b for b in placed_boxes if b[4] == 'random'])
    print(f"Generated page {image_id} with {chess_count} chessboards and {random_count} random images (annotated: {len(bboxes)} chessboards only)")
    return img_path, txt_path

# Generate dataset with multithreading
if __name__ == "__main__":
    num_pages = 10  # Change to desired number
    chess_iter = itertools.cycle(sorted(os.listdir(CHESSBOARD_DIR)))  # Global iterator for ordered chess sampling
    
    def generate_single_page(i):
        boards_count = random.randint(2, 5)  # 2-5 chess boards per page
        random_count = random.randint(1, 4)  # 1-4 random images per page
        return generate_page(i, boards_per_page=boards_count, random_images_per_page=random_count, chess_iter=chess_iter)
    
    # Use ThreadPoolExecutor for multithreading (adjust max_workers as needed)
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, os.cpu_count())) as executor:
        futures = [executor.submit(generate_single_page, i) for i in range(num_pages)]
        for future in concurrent.futures.as_completed(futures):
            future.result()  # Wait for completion
    
    print(f"\nDataset generation complete! Generated {num_pages} pages in '{OUTPUT_DIR}' (images in 'images/', labels in 'labels/')")