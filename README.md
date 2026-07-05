# ALL RAGS - Retrieval Augmented Generation Systems

A comprehensive collection of RAG (Retrieval Augmented Generation) implementations for PDF document processing and semantic search. This repository contains both naive and hybrid retrieval systems that work without LLM generation, focusing on efficient document retrieval using local embeddings.

## 📁 Repository Structure

```
ALL RAGS/
├── naive rag/                    # Naive RAG implementation
│   ├── naive_rag_without_llm.py # Main script
│   └── README.md                # Documentation
├── hybrid rag/                   # Hybrid RAG implementation
│   ├── hybrid_rag_without_llm.py # Main script
│   └── README.md                # Documentation
├── docs/                        # PDF documents for processing
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## 🚀 Features

### Naive RAG
- Simple retrieval-only system for PDF documents
- Uses local HuggingFace embeddings (no API key required)
- FAISS vector store for efficient similarity search
- Interactive chat interface
- Chunk size: 500 characters with 50 character overlap

### Hybrid RAG
- Advanced retrieval combining semantic and keyword search
- Dense retrieval: Vector embeddings for semantic understanding
- Sparse retrieval: BM25 for exact keyword matching
- Reciprocal Rank Fusion (RRF) to combine results
- Interactive chat interface with retrieval method comparison
- Chunk size: 500 characters with 50 character overlap

## 🛠️ Installation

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
pip install -r requirements.txt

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
pip install -r requirements.txt

# Deactivate when done
deactivate
```

### Alternative Installation (Without Virtual Environment)
```bash
# Install directly to system Python (not recommended)
pip install -r requirements.txt
```

### Verify Installation
```bash
# Test Python imports
python -c "import PyPDF2; import langchain; print('Dependencies installed successfully')"
```

## 📖 Usage

### Naive RAG

```bash
# Using Python 3.11 directly
python3.11 "naive rag/naive_rag_without_llm.py"

# Or with virtual environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
python "naive rag/naive_rag_without_llm.py"
```

The system will:
1. Process all PDF files in the `docs/` folder
2. Create text chunks and generate embeddings
3. Build a FAISS vector store
4. Launch an interactive chat interface
5. Retrieve relevant chunks based on your queries

### Hybrid RAG

```bash
# Using Python 3.11 directly
python3.11 "hybrid rag/hybrid_rag_without_llm.py"

# Or with virtual environment
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
python "hybrid rag/hybrid_rag_without_llm.py"
```

The system will:
1. Process all PDF files in the `docs/` folder
2. Create text chunks and generate embeddings
3. Build FAISS vector store (dense retrieval)
4. Build BM25 retriever (sparse retrieval)
5. Launch an interactive chat interface
6. Show comparison between dense, sparse, and hybrid retrieval

## 🔧 Configuration

### Chunk Size and Overlap

Both systems use the following default settings:
- **Chunk size**: 500 characters
- **Chunk overlap**: 50 characters

To modify these, edit the `RecursiveCharacterTextSplitter` initialization in the respective Python files:

```python
self.text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,      # Change this value
    chunk_overlap=50,    # Change this value
    length_function=len
)
```

### Number of Retrieved Chunks

You can adjust the number of chunks retrieved by modifying the `k` parameter in the main function:

```python
results = rag.retrieve(query, k=5)  # Retrieve top 5 chunks
```

## 📊 Technical Details

### Embeddings
- **Model**: sentence-transformers/all-MiniLM-L6-v2
- **Type**: Local HuggingFace embeddings
- **Size**: ~80MB (downloaded on first run)
- **API Key**: Not required (free, local)

### Vector Store
- **Technology**: FAISS (Facebook AI Similarity Search)
- **Type**: CPU-optimized for efficiency
- **Persistence**: Saved to disk for reuse

### Text Splitter
- **Method**: RecursiveCharacterTextSplitter
- **Strategy**: Splits at sentence boundaries
- **Overlap**: Maintains context between chunks

## 🔒 Security & Privacy

- **No API keys required**: Uses local embeddings
- **No data sent to external services**: All processing is local
- **PDF files are read-only**: Original documents are never modified
- **Vector stores are local**: Stored in your project directory

## 📝 Requirements

See `requirements.txt` for the complete list of dependencies:

- Python 3.11+
- PyPDF2: PDF text extraction
- langchain: RAG framework
- langchain-community: Community integrations
- langchain-text-splitters: Text splitting
- faiss-cpu: Vector database
- sentence-transformers: Local embeddings
- torch: PyTorch for sentence-transformers
- rank_bm25: BM25 algorithm for hybrid RAG
- Additional dependencies: regex, tokenizers, safetensors, scikit-learn, scipy

## 🤝 Contributing

Contributions are welcome! Please feel free to submit issues or pull requests.

## 📄 License

This project is provided as-is for educational and research purposes.

## 🙏 Acknowledgments

- LangChain for the RAG framework
- HuggingFace for sentence-transformers
- Facebook AI Research for FAISS
- The open-source community for various tools and libraries

## 📞 Support

For issues or questions, please refer to the individual README files in the `naive rag/` and `hybrid rag/` directories.

---

**Note**: This repository is designed for educational purposes and demonstrates various RAG implementation patterns without requiring API keys or external services.
