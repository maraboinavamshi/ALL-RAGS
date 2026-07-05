# Hybrid RAG - Documentation

## Overview

Hybrid RAG is an advanced implementation that combines semantic search with keyword matching for superior retrieval accuracy. This approach leverages the strengths of both dense (vector-based) and sparse (keyword-based) retrieval methods, fused using Reciprocal Rank Fusion (RRF).

## Architecture

The system uses a dual retrieval pipeline:

```
PDF Input → Text Extraction → Chunking → Documents
                                        ↓
                    ┌───────────────────┴───────────────────┐
                    ↓                                       ↓
            Dense Retrieval                        Sparse Retrieval
            (Vector Search)                         (BM25 Search)
                    ↓                                       ↓
            Top-k Semantic Chunks                 Top-k Keyword Chunks
                    └───────────────────┬───────────────────┘
                                        ↓
                            Reciprocal Rank Fusion
                                        ↓
                                Fused Results
                                        ↓
                                Response Generation

#########################    Architecture ####################################

                                PDFs
                                │
                                ▼
                                Text Extraction
                                │
                                ▼
                                Chunking
                                │
                                ├── FAISS + Embeddings
                                │      (Dense Search)
                                │
                                └── BM25
                                        (Keyword Search)
                                        │
                                        ▼
                                Reciprocal Rank Fusion
                                        │
                                        ▼
                                Top Relevant Chunks
                                (No LLM Generation)                        
```

## Components

### 1. PDF Text Extraction
- Uses PyPDF2 for text extraction
- Handles multi-page documents
- Preserves document structure

### 2. Text Chunking
- RecursiveCharacterTextSplitter with intelligent splitting
- Chunk size: 500 characters
- Overlap: 50 characters
- Maintains context between chunks

### 3. Dense Retrieval (Semantic Search)
- **Method**: Vector embeddings using HuggingFace embeddings (sentence-transformers/all-MiniLM-L6-v2)
- **Database**: FAISS vector store
- **Similarity**: Cosine similarity
- **Strengths**: Understands semantic meaning and context
- **Weaknesses**: May miss exact keyword matches

### 4. Sparse Retrieval (Keyword Search)
- **Method**: BM25 algorithm
- **Implementation**: LangChain BM25Retriever
- **Strengths**: Excellent for exact keyword matching
- **Weaknesses**: Limited semantic understanding

### 5. Reciprocal Rank Fusion (RRF)
- **Purpose**: Combine results from both retrieval methods
- **Formula**: `score(d) = Σ 1 / (k + rank_i(d))`
- **Parameter k**: Controls ranking impact (default: 60)
- **Result**: Reranked documents with combined scores

### 6. Output
- Returns retrieved chunks with metadata
- No LLM generation (retrieval-only system)
- Includes retrieval method information (hybrid, dense, or sparse)
- Shows source document information

## Why Hybrid RAG?

### Advantages Over Naive RAG

1. **Better Retrieval Accuracy**: Combines semantic and keyword matching
2. **Handles Diverse Queries**: Works for both conceptual and specific questions
3. **Reduces Missed Documents**: Less likely to miss relevant information
4. **Improved Context**: Provides more comprehensive context to LLM
5. **Robust to Vocabulary Issues**: Keyword search catches terms embeddings might miss

### When to Use Hybrid RAG

- Documents with technical terminology
- Queries with specific names, dates, or numbers
- Mixed conceptual and factual questions
- When accuracy is critical
- Documents with diverse content types

## Installation

### Prerequisites
- Python 3.11 or higher
- pip (Python package manager)

### Virtual Environment Setup

#### Linux/macOS
```bash
# Create virtual environment
python3 -m venv .venv

# Activate virtual environment
source .venv/bin/activate

# Install dependencies
pip install -r ../requirements.txt

# Deactivate when done
deactivate
```

#### Windows (Command Prompt)
```cmd
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.venv\Scripts\activate.bat

# Install dependencies
pip install -r ..\requirements.txt

# Deactivate when done
deactivate
```

#### Windows (PowerShell)
```powershell
# Create virtual environment
python -m venv .venv

# Activate virtual environment
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r ..\requirements.txt

# Deactivate when done
deactivate
```

### Alternative Installation (Without Virtual Environment)
```bash
# Install directly to system Python (not recommended)
pip install -r ../requirements.txt
```

### Verify Installation
```bash
# Test Python imports
python -c "import PyPDF2; import langchain; import torch; print('Dependencies installed successfully')"
```

### Note on PyTorch
The system uses PyTorch for local embeddings. The requirements.txt includes the CPU version of PyTorch. If you need GPU support, install PyTorch with CUDA following the official instructions from pytorch.org.

## Usage

### Basic Usage

```python
from hybrid_rag import HybridRAG

# Initialize with your PDF file
rag = HybridRAG(pdf_path="document.pdf")

# Process the PDF (run once)
rag.process_pdf()

# Query the system
question = "What are the key technical specifications mentioned?"
result = rag.query(question)

print(f"Answer: {result['answer']}")
print(f"Retrieval Method: {result['retrieval_method']}")
```

### Understanding the Retrieval Process

```python
# The hybrid process works as follows:
# 1. Dense retrieval finds semantically similar chunks
# 2. Sparse retrieval finds keyword-matching chunks
# 3. RRF fuses and reranks the results
# 4. Top chunks provide context for answer generation
```

## Process Flow

### Step 1: Initialization
```python
rag = HybridRAG(pdf_path="document.pdf")
```
- Validates PDF path
- Sets up text splitter, embeddings, and LLM
- Configures both retrieval systems

### Step 2: PDF Processing
```python
rag.process_pdf()
```
1. Extracts text from PDF
2. Splits text into chunks
3. Creates Document objects with metadata
4. Builds vector store (dense retrieval)
5. Creates BM25 retriever (sparse retrieval)
6. Sets up hybrid retriever with RRF
7. Configures QA chain

### Step 3: Querying
```python
result = rag.query("Your question")
```
1. Performs dense semantic search
2. Performs sparse keyword search
3. Fuses results using RRF
4. Selects top-k fused documents
5. Generates answer using fused context
6. Returns answer with retrieval method info

## Reciprocal Rank Fusion Explained

### The Algorithm

```python
def reciprocal_rank_fusion(dense_results, sparse_results, k=60):
    scores = defaultdict(float)
    
    # Score dense results
    for rank, doc in enumerate(dense_results):
        scores[doc_id] += 1 / (k + rank + 1)
    
    # Score sparse results
    for rank, doc in enumerate(sparse_results):
        scores[doc_id] += 1 / (k + rank + 1)
    
    # Return top documents by score
    return sorted_by_score(scores)[:k]
```

### How It Works

1. Each document gets a score from each retrieval method
2. Higher ranks (lower rank number) get higher scores
3. Scores from both methods are summed
4. Documents are reranked by total score
5. Top documents are selected for context

### Parameter Tuning

- **k = 60**: Default, good balance
- **Lower k**: Gives more weight to top ranks
- **Higher k**: Flattens score distribution

## Key Features

- **Dual Retrieval**: Semantic + keyword search
- **Intelligent Fusion**: RRF for optimal result combination
- **Metadata Tracking**: Tracks document sources and retrieval method
- **Flexible Architecture**: Easy to modify retrieval strategies
- **Type Hints**: Full type annotations
- **Error Handling**: Comprehensive error messages

## Comparison: Naive vs Hybrid RAG

| Feature | Naive RAG | Hybrid RAG |
|---------|-----------|------------|
| Retrieval Method | Semantic only | Semantic + Keyword |
| Accuracy | Good | Better |
| Speed | Faster | Slightly slower |
| Complexity | Simple | Moderate |
| Use Case | General questions | Technical/specific questions |
| Vocabulary Handling | Limited | Excellent |

## Best Practices

1. **PDF Quality**: Use text-based PDFs for best results
2. **Chunk Size**: Adjust based on document type (800-1200)
3. **RRF Parameter**: Tune k based on your needs (40-80)
4. **Query Formulation**: Be specific for better hybrid performance
5. **Persistent Storage**: Use dedicated directories per document

## Example Output

```
Question: What are the technical specifications?
Answer: The document specifies that the system uses a 2.5GHz processor, 16GB RAM, and supports up to 1TB of storage with NVMe SSD technology.

Retrieval Method: hybrid (semantic + keyword)
Sources used: 4
```

## Advanced Usage

### Custom RRF Parameter

```python
# Modify RRF k parameter for different ranking behavior
rag = HybridRAG(pdf_path="document.pdf")
rag.k = 40  # More weight on top ranks
rag.process_pdf()
```

### Custom Retrieval Weights

```python
# Modify the HybridRetriever class for custom weighting
# This requires extending the base class
```

## Troubleshooting

### Poor Retrieval Results
```
Answer doesn't match expected information
```
**Solution**: 
- Check PDF text extraction quality
- Adjust chunk size and overlap
- Tune RRF parameter k
- Try different query formulations

### Slow Performance
```
Query takes too long to process
```
**Solution**:
- Reduce k in retrievers
- Use smaller chunk size
- Consider caching embeddings

### BM25 Issues
```
BM25 retriever not working correctly
```
**Solution**:
- Ensure documents have proper metadata
- Check text chunking quality
- Verify document list is not empty

## File Structure

```
hybrid rag/
├── hybrid_rag_without_llm.py  # Main implementation
├── README.md                   # This documentation
├── faiss_db/                   # Vector store (created automatically)
└── document.pdf                # Your PDF file (add this)
```

## Dependencies

- PyPDF2: PDF text extraction
- langchain: RAG framework
- langchain-community: BM25 retriever and FAISS
- langchain-text-splitters: Text splitting
- faiss-cpu: Vector database for dense retrieval
- sentence-transformers: Local embeddings (HuggingFace)
- torch: PyTorch for sentence-transformers
- Additional dependencies: regex, tokenizers, safetensors, scikit-learn, scipy

## Performance Considerations

### Memory Usage
- Vector store: ~1MB per 1000 chunks
- BM25 index: Minimal memory footprint
- Total: Suitable for documents up to 1000 pages

### Processing Time
- PDF extraction: ~1 second per page
- Embedding generation: ~0.5 seconds per chunk
- Retrieval: <1 second
- Generation: ~2-5 seconds

### Scalability
- Works best with documents <500 pages
- For larger documents, consider chunking strategies
- Vector store can be persisted for reuse

## Future Enhancements

Possible improvements to consider:
- Query expansion for better retrieval
- Cross-encoder reranking
- Multi-hop reasoning
- Citation generation
- Streaming responses

## Conclusion

Hybrid RAG provides a significant improvement over naive approaches by combining multiple retrieval strategies. The fusion of semantic and keyword search ensures both conceptual understanding and exact matching, leading to more accurate and comprehensive answers.
