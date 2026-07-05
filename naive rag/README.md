# Naive RAG - Documentation

## Overview

Naive RAG is a straightforward implementation of Retrieval-Augmented Generation that processes PDF documents and enables question-answering over their content. This approach follows the principle of simplicity: clean code, clear logic, and effective results.

## Architecture

The system follows a linear pipeline:

```
PDF Input → Text Extraction → Chunking → Embedding → Vector Store → Retrieval → Generation
```

## Components

### 1. PDF Text Extraction
- Uses PyPDF2 to extract text from PDF files
- Handles multi-page documents
- Preserves text order and structure

### 2. Text Chunking
- Employs RecursiveCharacterTextSplitter from LangChain
- Chunk size: 1000 characters
- Overlap: 200 characters (ensures context continuity)
- Splits intelligently at sentence boundaries

### 3. Embedding Generation
- Uses HuggingFace embeddings (sentence-transformers/all-MiniLM-L6-v2)
- Free, local embeddings (no API key required)
- Converts text chunks to vector representations
- Captures semantic meaning of text

### 4. Vector Storage
- FAISS vector database for efficient similarity search
- Persists to disk for reuse
- Supports fast retrieval of relevant chunks

### 5. Retrieval
- Semantic similarity search
- Returns top-k most relevant chunks (k=4)
- Uses cosine similarity for matching

### 6. Output
- Returns retrieved chunks with metadata
- No LLM generation (retrieval-only system)
- Includes source document information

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
python -c "import PyPDF2; import langchain; print('Dependencies installed successfully')"
```

## Usage

### Basic Usage

```python
from naive_rag import NaiveRAG

# Initialize with your PDF file
rag = NaiveRAG(pdf_path="document.pdf")

# Process the PDF (run once)
rag.process_pdf()

# Query the system
question = "What is the main topic of this document?"
result = rag.query(question)

print(f"Answer: {result['answer']}")
```

### Loading Existing Vector Store

```python
# Skip processing if vector store already exists
rag = NaiveRAG(pdf_path="document.pdf", persist_directory="./chroma_db")
rag.load_existing_vectorstore()

# Query directly
result = rag.query("Your question here")
```

## Process Flow

### Step 1: Initialization
```python
rag = NaiveRAG(pdf_path="document.pdf")
```
- Validates PDF path
- Sets up text splitter, embeddings, and LLM
- Configures vector store directory

### Step 2: PDF Processing
```python
rag.process_pdf()
```
1. Extracts text from PDF
2. Splits text into chunks
3. Creates embeddings for each chunk
4. Stores in Chroma vector database
5. Sets up QA chain

### Step 3: Querying
```python
result = rag.query("Your question")
```
1. Embeds the query
2. Searches vector store for similar chunks
3. Passes chunks as context to LLM
4. Returns answer with source documents

## Key Features

- **Simple API**: Minimal code to get started
- **Persistent Storage**: Vector store persists across sessions
- **Source Tracking**: Returns source documents for verification
- **Error Handling**: Clear error messages for common issues
- **Type Hints**: Full type annotations for better IDE support

## Limitations

- **Single Retrieval Method**: Only uses semantic search
- **No Reranking**: Results not reranked after retrieval
- **Basic Chunking**: Fixed chunk size may not suit all documents
- **No Query Expansion**: Doesn't handle complex queries well

## Best Practices

1. **PDF Quality**: Use text-based PDFs (not scanned images)
2. **Chunk Size**: Adjust chunk size based on document type
3. **Overlap**: Maintain overlap for context continuity
4. **Temperature**: Keep low for factual answers
5. **Persistent Directory**: Use dedicated directory for each PDF

## Example Output

```
Question: What is the main topic of this document?
Answer: The document discusses the implementation of RAG systems for question answering over PDF documents.

Sources used: 4
```

## Troubleshooting

### PDF Not Found
```
FileNotFoundError: PDF file not found: document.pdf
```
**Solution**: Ensure PDF path is correct and file exists.

### API Key Error
```
openai.error.AuthenticationError: No API key provided
```
**Solution**: Set OPENAI_API_KEY environment variable.

### Empty Results
```
Answer: I don't know.
```
**Solution**: Check if PDF text was extracted correctly, try different query.

## File Structure

```
naive rag/
├── naive_rag_without_llm.py  # Main implementation
├── README.md                  # This documentation
├── faiss_db/                  # Vector store (created automatically)
└── document.pdf               # Your PDF file (add this)
```

## Dependencies

- PyPDF2: PDF text extraction
- langchain: RAG framework
- langchain-community: Community integrations
- langchain-text-splitters: Text splitting
- faiss-cpu: Vector database
- sentence-transformers: Local embeddings (HuggingFace)
- torch: PyTorch for sentence-transformers
- Additional dependencies: regex, tokenizers, safetensors, scikit-learn, scipy

## Next Steps

For improved retrieval accuracy, consider the **Hybrid RAG** implementation which combines semantic search with keyword matching for better results.
