"""
Generate 16:9 aspect ratio diagram for Naive RAG without LLM system.
"""

from PIL import Image, ImageDraw, ImageFont
import os

def create_naive_rag_diagram():
    """Create a 16:9 diagram showing Naive RAG without LLM architecture."""
    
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
        'embedding': '#96CEB4',    # Green
        'vector_store': '#FFEAA7', # Yellow
        'retrieval': '#DDA0DD',    # Plum
        'output': '#98D8C8',       # Mint
        'arrow': '#2C3E50',        # Dark gray
        'text': '#2C3E50'          # Dark gray
    }
    
    # Box dimensions
    box_width = 200
    box_height = 80
    start_x = 100
    start_y = 400
    
    # Title
    try:
        title_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 48)
        text_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
    except:
        title_font = ImageFont.load_default()
        text_font = ImageFont.load_default()
    
    # Draw title
    title = "Naive RAG Without LLM Architecture"
    title_bbox = draw.textbbox((0, 0), title, font=title_font)
    title_x = (width - (title_bbox[2] - title_bbox[0])) // 2
    draw.text((title_x, 30), title, fill=colors['text'], font=title_font)
    
    # Define stages
    stages = [
        ('PDF Input', colors['pdf']),
        ('Text Extraction', colors['extraction']),
        ('Text Chunking', colors['chunking']),
        ('Embedding Generation', colors['embedding']),
        ('Vector Store (FAISS)', colors['vector_store']),
        ('Retrieval (Semantic Search)', colors['retrieval']),
        ('Output: Retrieved Chunks', colors['output'])
    ]
    
    # Draw boxes and arrows
    current_x = start_x
    for i, (label, color) in enumerate(stages):
        # Draw box
        box_x1 = current_x
        box_y1 = start_y
        box_x2 = current_x + box_width
        box_y2 = start_y + box_height
        
        draw.rectangle([box_x1, box_y1, box_x2, box_y2], fill=color, outline=colors['arrow'], width=3)
        
        # Draw text
        text_bbox = draw.textbbox((0, 0), label, font=text_font)
        text_x = box_x1 + (box_width - (text_bbox[2] - text_bbox[0])) // 2
        text_y = box_y1 + (box_height - (text_bbox[3] - text_bbox[1])) // 2
        draw.text((text_x, text_y), label, fill=colors['text'], font=text_font)
        
        # Draw arrow to next box (except last)
        if i < len(stages) - 1:
            arrow_start_x = box_x2
            arrow_start_y = start_y + box_height // 2
            arrow_end_x = current_x + box_width + 100
            arrow_end_y = start_y + box_height // 2
            
            # Draw arrow line
            draw.line([arrow_start_x, arrow_start_y, arrow_end_x, arrow_end_y], 
                     fill=colors['arrow'], width=4)
            
            # Draw arrow head
            draw.polygon([
                (arrow_end_x, arrow_end_y),
                (arrow_end_x - 15, arrow_end_y - 10),
                (arrow_end_x - 15, arrow_end_y + 10)
            ], fill=colors['arrow'])
        
        current_x += box_width + 100
    
    # Add description text at bottom
    description = """
    Naive RAG Pipeline:
    1. PDF Input: Load PDF document from docs folder
    2. Text Extraction: Extract text using PyPDF2
    3. Text Chunking: Split text into 500-char chunks with 50-char overlap
    4. Embedding Generation: Convert chunks to vectors using HuggingFace embeddings
    5. Vector Store: Store embeddings in FAISS for fast similarity search
    6. Retrieval: Semantic search to find relevant chunks
    7. Output: Return retrieved chunks with metadata
    """
    
    try:
        desc_font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except:
        desc_font = ImageFont.load_default()
    
    # Draw description background
    desc_y = 600
    draw.rectangle([50, desc_y, width - 50, height - 50], fill='#F8F9FA', outline=colors['arrow'], width=2)
    
    # Draw description text
    lines = description.strip().split('\n')
    line_height = 25
    for i, line in enumerate(lines):
        draw.text((70, desc_y + 20 + i * line_height), line, fill=colors['text'], font=desc_font)
    
    # Save image
    output_path = "naive_rag_diagram.png"
    img.save(output_path, 'PNG', dpi=(300, 300))
    print(f"Naive RAG diagram saved as: {output_path}")
    print(f"Dimensions: {width}x{height} (16:9 aspect ratio)")
    
    return output_path

if __name__ == "__main__":
    create_naive_rag_diagram()
