#!/usr/local/bin/python3.11
"""
Hybrid RAG without LLM
Advanced retrieval-only system combining semantic and keyword search.

This implementation focuses on retrieval without generation:
- Extract text from PDF
- Split into chunks
- Create embeddings (dense retrieval)
- Create BM25 index (sparse retrieval)
- Combine using Reciprocal Rank Fusion
- Retrieve relevant chunks
- Return raw text (no LLM generation)

Author: Guido van Rossum style - Elegant, efficient, Pythonic
"""

import os
from typing import List, Dict, Optional
from pathlib import Path
from collections import defaultdict

import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document


class HybridRAGWithoutLLM:
    """
    A hybrid retrieval system combining semantic and keyword search without LLM.
    
    The hybrid approach uses:
    1. Dense retrieval: Vector embeddings for semantic understanding
    2. Sparse retrieval: BM25 for exact keyword matching
    3. Fusion: Reciprocal Rank Fusion to combine results
    """
    
    def __init__(self, pdf_path: str = None, persist_directory: str = "./chroma_db", docs_folder: str = "../docs"):
        """
        Initialize the Hybrid RAG system.
        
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
            chunk_size=500,
            chunk_overlap=50,
            length_function=len
        )
        # Use HuggingFace embeddings (free, local, no API key needed)
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2"
        )
        self.vectorstore = None
        self.bm25_retriever = None
        self.documents = []
        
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
    
    def create_chunks(self, text: str, source: str, filename: str) -> List[Document]:
        """Split text into manageable chunks with metadata."""
        chunks = self.text_splitter.split_text(text)
        documents = []
        for i, chunk in enumerate(chunks):
            documents.append(
                Document(
                    page_content=chunk, 
                    metadata={
                        "index": len(self.documents) + i,
                        "source": source,
                        "filename": filename,
                        "chunk_index": i
                    }
                )
            )
        return documents
    
    def create_vector_store(self, documents: List[Document]) -> FAISS:
        """Create and persist vector store from documents."""
        self.vectorstore = FAISS.from_documents(
            documents=documents,
            embedding=self.embeddings
        )
        # Save to disk
        self.vectorstore.save_local(self.persist_directory)
        return self.vectorstore
    
    def create_bm25_retriever(self, documents: List[Document]) -> BM25Retriever:
        """Create BM25 retriever for keyword search."""
        self.bm25_retriever = BM25Retriever.from_documents(documents)
        self.bm25_retriever.k = 4
        return self.bm25_retriever
    
    def reciprocal_rank_fusion(
        self, 
        dense_results: List[Document], 
        sparse_results: List[Document],
        k: int = 60
    ) -> List[Document]:
        """
        Combine results using Reciprocal Rank Fusion (RRF).
        
        RRF formula: score(d) = sum(1 / (k + rank_i(d)))
        
        Args:
            dense_results: Results from semantic search
            sparse_results: Results from keyword search
            k: Constant to control ranking impact
            
        Returns:
            Fused and reranked documents
        """
        scores = defaultdict(float)
        
        # Score dense results
        for rank, doc in enumerate(dense_results):
            doc_id = doc.metadata.get("index", str(doc.page_content))
            scores[doc_id] += 1 / (k + rank + 1)
        
        # Score sparse results
        for rank, doc in enumerate(sparse_results):
            doc_id = doc.metadata.get("index", str(doc.page_content))
            scores[doc_id] += 1 / (k + rank + 1)
        
        # Sort by score
        sorted_docs = sorted(
            scores.items(), 
            key=lambda x: x[1], 
            reverse=True
        )
        
        # Return top documents
        top_indices = [doc_id for doc_id, _ in sorted_docs[:4]]
        return [doc for doc in self.documents if doc.metadata.get("index") in top_indices]
    
    def process_pdf(self) -> None:
        """Process multiple PDF files: extract, chunk, and create retrievers."""
        print("Extracting text from PDF files...")
        pdf_data = self.extract_text_from_pdfs()
        
        print("Creating text chunks...")
        all_documents = []
        for data in pdf_data:
            documents = self.create_chunks(data["text"], data["source"], data["filename"])
            all_documents.extend(documents)
            print(f"  Created {len(documents)} chunks from {data['filename']}")
        
        print(f"Total documents created: {len(all_documents)}")
        self.documents = all_documents
        
        print("Creating vector store (dense retrieval)...")
        self.create_vector_store(all_documents)
        
        print("Creating BM25 retriever (sparse retrieval)...")
        self.create_bm25_retriever(all_documents)
        
        print("PDF processing complete!")
    
    def retrieve(self, query: str, k: int = 4) -> List[dict]:
        """
        Retrieve relevant chunks using hybrid search.
        
        Args:
            query: The search query
            k: Number of chunks to retrieve
            
        Returns:
            List of dictionaries with chunk content and metadata
        """
        if self.vectorstore is None or self.bm25_retriever is None:
            raise ValueError("Retrievers not initialized. Call process_pdf() first.")
        
        # Dense retrieval
        dense_docs = self.vectorstore.similarity_search(query, k=k)
        
        # Sparse retrieval
        sparse_docs = self.bm25_retriever.invoke(query)
        
        # Fuse results
        fused_docs = self.reciprocal_rank_fusion(dense_docs, sparse_docs)
        
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "retrieval_method": "hybrid (semantic + keyword)"
            }
            for doc in fused_docs
        ]
    
    def retrieve_with_scores(self, query: str, k: int = 4) -> List[dict]:
        """
        Retrieve relevant chunks with similarity scores.
        
        Args:
            query: The search query
            k: Number of chunks to retrieve
            
        Returns:
            List of dictionaries with chunk content, metadata, and scores
        """
        if self.vectorstore is None or self.bm25_retriever is None:
            raise ValueError("Retrievers not initialized. Call process_pdf() first.")
        
        # Dense retrieval with scores
        dense_results = self.vectorstore.similarity_search_with_score(query, k=k)
        
        # Sparse retrieval
        sparse_docs = self.bm25_retriever.invoke(query)
        
        # Fuse results
        dense_docs = [doc for doc, _ in dense_results]
        fused_docs = self.reciprocal_rank_fusion(dense_docs, sparse_docs)
        
        # Calculate combined scores
        dense_scores = {doc.metadata.get("index", str(doc.page_content)): score 
                       for doc, score in dense_results}
        
        results = []
        for doc in fused_docs:
            doc_id = doc.metadata.get("index", str(doc.page_content))
            results.append({
                "content": doc.page_content,
                "metadata": doc.metadata,
                "dense_score": dense_scores.get(doc_id, 0),
                "retrieval_method": "hybrid (semantic + keyword)"
            })
        
        return results
    
    def retrieve_dense_only(self, query: str, k: int = 4) -> List[dict]:
        """
        Retrieve using only dense (semantic) search.
        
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
                "metadata": doc.metadata,
                "retrieval_method": "dense (semantic only)"
            }
            for doc in results
        ]
    
    def retrieve_sparse_only(self, query: str, k: int = 4) -> List[dict]:
        """
        Retrieve using only sparse (keyword) search.
        
        Args:
            query: The search query
            k: Number of chunks to retrieve
            
        Returns:
            List of dictionaries with chunk content and metadata
        """
        if self.bm25_retriever is None:
            raise ValueError("BM25 retriever not initialized. Call process_pdf() first.")
        
        results = self.bm25_retriever.invoke(query)
        
        return [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "retrieval_method": "sparse (keyword only)"
            }
            for doc in results
        ]
    
    def load_existing_vectorstore(self) -> None:
        """Load an existing vector store from disk."""
        self.vectorstore = FAISS.load_local(
            self.persist_directory,
            self.embeddings,
            allow_dangerous_deserialization=True
        )
        print("Note: BM25 retriever needs to be recreated from documents")


def main():
    """Interactive chat interface for the Hybrid RAG without LLM system."""
    # Initialize - will automatically use PDF from docs folder
    print("Initializing Hybrid RAG system...")
    rag = HybridRAGWithoutLLM()
    
    # Process the PDF (run once)
    print("Processing PDF documents...")
    rag.process_pdf()
    
    print("\n" + "="*50)
    print("Hybrid RAG Chat Interface")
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
            
            # Retrieve using hybrid search
            results = rag.retrieve(query, k=5)
            
            print(f"\nQuery: {query}")
            print(f"\nRetrieved {len(results)} chunks using hybrid search:")
            for i, result in enumerate(results, 1):
                print(f"\n--- Chunk {i} ({result['retrieval_method']}) ---")
                print(result["content"][:300] + "...")
                print(f"Source: {result['metadata'].get('filename', 'Unknown')}")
            
            # Compare retrieval methods
            print("\n" + "-"*50)
            print("Retrieval method comparison:")
            print("-"*50)
            
            dense_results = rag.retrieve_dense_only(query, k=2)
            print(f"\nDense only (semantic): {len(dense_results)} chunks")
            
            sparse_results = rag.retrieve_sparse_only(query, k=2)
            print(f"Sparse only (keyword): {len(sparse_results)} chunks")
            
            print("\n" + "="*50 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\nError: {e}\n")


if __name__ == "__main__":
    main()
