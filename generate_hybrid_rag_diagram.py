"""
Generate 16:9 aspect ratio diagram for Hybrid RAG without LLM system.
"""

from PIL import Image, ImageDraw, ImageFont
import os

def create_hybrid_rag_diagram():
    """Create a 16:9 diagram showing Hybrid RAG without LLM architecture."""
    
    # 16:9 aspect ratio dimensions
    width = 1920
    height = 1080
    
    # Create image with white background
    img = Image.new('RGB', (width, height), color='white')
    draw = ImageDraw.Draw(img)
    
    # Color scheme
    colors = {
        'pdf': '#FF6B6B',          # Red
        'extraction': '#4ECDC4',   # Teal
        'chunking': '#45B7D1',     # Blue
        'dense': '#96CEB4',        # Green
        'sparse': '#FFEAA7',        # Yellow
        'fusion': '#DDA0DD',       # Plum
        'output': '#98D8C8',       # Mint
        'arrow': '#2C3E50',        # Dark gray
        'text': '#2C3E50'          # Dark gray
    }
    
    # Box dimensions
    box_width = 180
    box_height = 70
    
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48)
        text_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 20)
        small_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except:
        title_font = ImageFont.load_default()
        text_font = ImageFont.load_default()
        small_font = ImageFont.load_default()
    
    # Draw title
    title = "Hybrid RAG Without LLM Architecture"
    title_bbox = draw.textbbox((0, 0), title, font=title_font)
    title_x = (width - (title_bbox[2] - title_bbox[0])) // 2
    draw.text((title_x, 30), title, fill=colors['text'], font=title_font)
    
    # Stage 1: Input and Processing (top row)
    start_x = 100
    start_y = 120
    
    stages_top = [
        ('PDF Input', colors['pdf']),
        ('Text Extraction', colors['extraction']),
        ('Text Chunking', colors['chunking'])
    ]
    
    current_x = start_x
    for i, (label, color) in enumerate(stages_top):
        box_x1 = current_x
        box_y1 = start_y
        box_x2 = current_x + box_width
        box_y2 = start_y + box_height
        
        draw.rectangle([box_x1, box_y1, box_x2, box_y2], fill=color, outline=colors['arrow'], width=3)
        
        text_bbox = draw.textbbox((0, 0), label, font=text_font)
        text_x = box_x1 + (box_width - (text_bbox[2] - text_bbox[0])) // 2
        text_y = box_y1 + (box_height - (text_bbox[3] - text_bbox[1])) // 2
        draw.text((text_x, text_y), label, fill=colors['text'], font=text_font)
        
        if i < len(stages_top) - 1:
            arrow_start_x = box_x2
            arrow_start_y = start_y + box_height // 2
            arrow_end_x = current_x + box_width + 80
            arrow_end_y = start_y + box_height // 2
            
            draw.line([arrow_start_x, arrow_start_y, arrow_end_x, arrow_end_y], 
                     fill=colors['arrow'], width=4)
            draw.polygon([
                (arrow_end_x, arrow_end_y),
                (arrow_end_x - 12, arrow_end_y - 8),
                (arrow_end_x - 12, arrow_end_y + 8)
            ], fill=colors['arrow'])
        
        current_x += box_width + 80
    
    # Draw branching arrow from chunking to both retrieval methods
    chunking_x = start_x + 2 * (box_width + 80)
    chunking_y = start_y + box_height
    branch_y = 280
    
    # Vertical line down
    draw.line([chunking_x + box_width // 2, chunking_y, 
               chunking_x + box_width // 2, branch_y], 
              fill=colors['arrow'], width=4)
    
    # Horizontal line for branching
    branch_left_x = 300
    branch_right_x = 1100
    draw.line([branch_left_x, branch_y, branch_right_x, branch_y], 
              fill=colors['arrow'], width=4)
    
    # Vertical lines to retrieval methods
    dense_x = 400
    sparse_x = 1000
    retrieval_y = 320
    
    draw.line([dense_x, branch_y, dense_x, retrieval_y], fill=colors['arrow'], width=4)
    draw.line([sparse_x, branch_y, sparse_x, retrieval_y], fill=colors['arrow'], width=4)
    
    # Stage 2: Dual Retrieval (middle row)
    retrieval_stages = [
        ('Dense Retrieval\n(Vector Search)', colors['dense'], dense_x),
        ('Sparse Retrieval\n(BM25 Search)', colors['sparse'], sparse_x)
    ]
    
    for label, color, x in retrieval_stages:
        box_x1 = x - box_width // 2
        box_y1 = retrieval_y
        box_x2 = x + box_width // 2
        box_y2 = retrieval_y + box_height
        
        draw.rectangle([box_x1, box_y1, box_x2, box_y2], fill=color, outline=colors['arrow'], width=3)
        
        # Handle multi-line text
        lines = label.split('\n')
        total_height = len(lines) * 20
        start_text_y = box_y1 + (box_height - total_height) // 2
        
        for i, line in enumerate(lines):
            text_bbox = draw.textbbox((0, 0), line, font=text_font)
            text_x = x - (text_bbox[2] - text_bbox[0]) // 2
            draw.text((text_x, start_text_y + i * 20), line, fill=colors['text'], font=text_font)
    
    # Draw arrows from retrieval methods to fusion
    fusion_x = 700
    fusion_y = 500
    
    draw.line([dense_x, retrieval_y + box_height, fusion_x - 100, fusion_y], 
              fill=colors['arrow'], width=4)
    draw.line([sparse_x, retrieval_y + box_height, fusion_x + 100, fusion_y], 
              fill=colors['arrow'], width=4)
    
    # Arrow heads
    draw.polygon([
        (fusion_x - 100, fusion_y),
        (fusion_x - 115, fusion_y - 8),
        (fusion_x - 115, fusion_y + 8)
    ], fill=colors['arrow'])
    draw.polygon([
        (fusion_x + 100, fusion_y),
        (fusion_x + 115, fusion_y - 8),
        (fusion_x + 115, fusion_y + 8)
    ], fill=colors['arrow'])
    
    # Stage 3: Fusion and Output
    fusion_stages = [
        ('Reciprocal Rank Fusion\n(RRF)', colors['fusion']),
        ('Output: Fused Results', colors['output'])
    ]
    
    current_x = fusion_x - box_width // 2
    for i, (label, color) in enumerate(fusion_stages):
        box_x1 = current_x
        box_y1 = fusion_y + (i * 100)
        box_x2 = current_x + box_width
        box_y2 = fusion_y + (i * 100) + box_height
        
        draw.rectangle([box_x1, box_y1, box_x2, box_y2], fill=color, outline=colors['arrow'], width=3)
        
        lines = label.split('\n')
        total_height = len(lines) * 20
        start_text_y = box_y1 + (box_height - total_height) // 2
        
        for j, line in enumerate(lines):
            text_bbox = draw.textbbox((0, 0), line, font=text_font)
            text_x = box_x1 + (box_width - (text_bbox[2] - text_bbox[0])) // 2
            draw.text((text_x, start_text_y + j * 20), line, fill=colors['text'], font=text_font)
        
        if i < len(fusion_stages) - 1:
            arrow_start_x = current_x + box_width // 2
            arrow_start_y = box_y2
            arrow_end_x = current_x + box_width // 2
            arrow_end_y = box_y2 + 70
            
            draw.line([arrow_start_x, arrow_start_y, arrow_end_x, arrow_end_y], 
                     fill=colors['arrow'], width=4)
            draw.polygon([
                (arrow_end_x, arrow_end_y),
                (arrow_end_x - 12, arrow_end_y - 8),
                (arrow_end_x + 12, arrow_end_y - 8)
            ], fill=colors['arrow'])
    
    # Add description text at bottom
    description = """
    Hybrid RAG Pipeline:
    1. PDF Input → Text Extraction → Text Chunking (500-char chunks, 50-char overlap)
    2. Dual Retrieval: Dense (semantic search with FAISS) + Sparse (BM25 keyword search)
    3. Reciprocal Rank Fusion (RRF): Combines and reranks results from both methods
    4. Output: Returns top-k fused chunks with metadata and retrieval method info
    
    Advantages: Better accuracy, handles diverse queries, reduces missed documents
    """
    
    # Draw description background
    desc_y = 750
    draw.rectangle([50, desc_y, width - 50, height - 50], fill='#F8F9FA', outline=colors['arrow'], width=2)
    
    # Draw description text
    lines = description.strip().split('\n')
    line_height = 22
    for i, line in enumerate(lines):
        draw.text((70, desc_y + 20 + i * line_height), line, fill=colors['text'], font=small_font)
    
    # Save image
    output_path = "hybrid_rag_diagram.png"
    img.save(output_path, 'PNG', dpi=(300, 300))
    print(f"Hybrid RAG diagram saved as: {output_path}")
    print(f"Dimensions: {width}x{height} (16:9 aspect ratio)")
    
    return output_path

if __name__ == "__main__":
    create_hybrid_rag_diagram()
