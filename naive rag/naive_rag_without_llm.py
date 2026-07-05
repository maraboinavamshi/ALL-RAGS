#!/usr/local/bin/python3.11
"""
Naive RAG without LLM
Simple retrieval-only system for PDF documents.

This implementation focuses on retrieval without generation:
- Extract text from PDF
- Split into chunks
- Create embeddings
- Store in vector database
- Retrieve relevant chunks
- Return raw text (no LLM generation)

Author: Guido van Rossum style - Simple, readable, Pythonic
"""

import os
from typing import List, Optional
from pathlib import Path

import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document


class NaiveRAGWithoutLLM:
    """A simple retrieval system without LLM generation.
    Uses local HuggingFace embeddings - no API key required.
    """
    
    def __init__(self, pdf_path: str = None, persist_directory: str = "./chroma_db", docs_folder: str = "../docs"):
        """
        Initialize the retrieval system.
        
        Args:
            pdf_path: Path to the PDF file (optional, will use docs folder if not provided)
            persist_directory: Directory to store vector database
            docs_folder: Folder containing PDF files (default: ../docs for main ALL RAGS docs folder)
        """
        if pdf_path is None:
            # OLD CODE - Commented out: Read from local ./docs folder
            # docs_path = Path(docs_folder)
            # if not docs_path.exists():
            #     raise FileNotFoundError(f"Docs folder not found: {docs_path}")
            # 
            # pdf_files = list(docs_path.glob("*.pdf"))
            # if not pdf_files:
            #     raise FileNotFoundError(f"No PDF files found in {docs_path}")
            # 
            # self.pdf_paths = pdf_files
            # print(f"Found {len(pdf_files)} PDF file(s) in docs folder:")
            # for pdf in pdf_files:
            #     print(f"  - {pdf.name}")
            
            # NEW CODE - Read from main ALL RAGS docs folder
            # Get the parent directory (ALL RAGS) and append docs folder
            current_dir = Path(__file__).parent.parent
            main_docs_path = current_dir / "docs"
            
            if not main_docs_path.exists():
                raise FileNotFoundError(f"Main docs folder not found: {main_docs_path}")
            
            pdf_files = list(main_docs_path.glob("*.pdf"))
            if not pdf_files:
                raise FileNotFoundError(f"No PDF files found in {main_docs_path}")
            
            self.pdf_paths = pdf_files
            print(f"Found {len(pdf_files)} PDF file(s) in main docs folder:")
            for pdf in pdf_files:
                print(f"  - {pdf.name}")
        else:
            self.pdf_paths = [Path(pdf_path)]
            print(f"Using PDF: {pdf_path}")
        
        self.persist_directory = persist_directory
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        # Use HuggingFace embeddings (free, local, no API key needed)
        # First run will download a small model (~80MB)
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vectorstore = None
        
    def extract_text_from_pdf(self, pdf_path: Path) -> str:
        """Extract all text from a single PDF file."""
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        text = ""
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text()
        
        return text
    
    def extract_text_from_pdfs(self) -> List[dict]:
        """Extract text from all PDF files with metadata."""
        all_text = []
        for pdf_path in self.pdf_paths:
            print(f"  Processing: {pdf_path.name}")
            text = self.extract_text_from_pdf(pdf_path)
            all_text.append({
                "text": text,
                "source": str(pdf_path),
                "filename": pdf_path.name
            })
        return all_text
    
    def create_chunks(self, text: str, source: str, filename: str) -> List[dict]:
        """Split text into manageable chunks with metadata."""
        chunks = self.text_splitter.split_text(text)
        chunk_dicts = []
        for i, chunk in enumerate(chunks):
            chunk_dicts.append({
                "page_content": chunk,
                "metadata": {
                    "source": source,
                    "filename": filename,
                    "chunk_index": i
                }
            })
        return chunk_dicts
    
    def create_vector_store(self, all_chunks: List[dict]) -> FAISS:
        """Create and persist vector store from text chunks with metadata."""
        # Convert dictionaries to Document objects
        documents = [
            Document(page_content=chunk["page_content"], metadata=chunk["metadata"])
            for chunk in all_chunks
        ]
        self.vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        # Save to disk
        self.vectorstore.save_local(self.persist_directory)
        return self.vectorstore
    
    def process_pdf(self) -> None:
        """Process multiple PDF files: extract, chunk, and create vector store."""
        print("Extracting text from PDF files...")
        pdf_data = self.extract_text_from_pdfs()
        
        print("Creating text chunks...")
        all_chunks = []
        for data in pdf_data:
            chunks = self.create_chunks(data["text"], data["source"], data["filename"])
            all_chunks.extend(chunks)
            print(f"  Created {len(chunks)} chunks from {data['filename']}")
        
        print(f"Total chunks created: {len(all_chunks)}")
        
        print("Creating vector store...")
        self.create_vector_store(all_chunks)
        
        print("PDF processing complete!")
    
    def retrieve(self, query: str, k: int = 4) -> List[dict]:
        """
        Retrieve relevant chunks for a query.
        
        Args:
            query: The search query
            k: Number of chunks to retrieve
            
        Returns:
            List of dictionaries with chunk content and metadata
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call process_pdf() first.")
        
        results = self.vectorstore.similarity_search(query, k=k)
        
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata
            }
            for doc in results
        ]
    
    def retrieve_with_scores(self, query: str, k: int = 4) -> List[dict]:
        """
        Retrieve relevant chunks with similarity scores.
        
        Args:
            query: The search query
            k: Number of chunks to retrieve
            
        Returns:
            List of dictionaries with chunk content, metadata, and score
        """
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call process_pdf() first.")
        
        results = self.vectorstore.similarity_search_with_score(query, k=k)
        
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": score
            }
            for doc, score in results
        ]
    
    def load_existing_vectorstore(self) -> None:
        """Load an existing vector store from disk."""
        self.vectorstore = FAISS.load_local(
            self.persist_directory,
            self.embeddings,
            allow_dangerous_deserialization=True
        )


def main():
    """Interactive chat interface for the Naive RAG without LLM system."""
    # Initialize - will automatically use PDF from docs folder
    print("Initializing Naive RAG system...")
    rag = NaiveRAGWithoutLLM()
    
    # Process the PDF (run once)
    print("Processing PDF documents...")
    rag.process_pdf()
    
    print("\n" + "="*50)
    print("Naive RAG Chat Interface")
    print("="*50)
    print("Type your questions below. Type 'quit' or 'exit' to stop.")
    print("="*50 + "\n")
    
    # Interactive chat loop
    while True:
        try:
            query = input("Your question: ").strip()
            
            if not query:
                continue
                
            if query.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye!")
                break
            
            # Retrieve relevant chunks
            results = rag.retrieve(query, k=3)
            
            print(f"\nQuery: {query}")
            print(f"\nRetrieved {len(results)} chunks:")
            for i, result in enumerate(results, 1):
                # print(f"\n--- Chunk {i} ---")
                print(f"\n{i}")
                print(result["content"][:300] + "...")
                print(f"Source: {result['metadata'].get('filename', 'Unknown')}")
            
            print("\n" + "-"*50 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
