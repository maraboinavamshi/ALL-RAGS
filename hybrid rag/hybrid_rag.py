"""
Hybrid RAG Implementation
An advanced approach combining semantic search with keyword search for better retrieval.

This implementation enhances retrieval by:
- Using both dense (semantic) and sparse (keyword) retrieval
- Combining results using reciprocal rank fusion (RRF)
- Providing more comprehensive and accurate answers

Author: Guido van Rossum style - Elegant, efficient, Pythonic
"""

import os
from typing import List, Dict, Optional, Tuple
from pathlib import Path
from collections import defaultdict

import PyPDF2
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.schema import Document
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


class HybridRAG:
    """
    A hybrid RAG system combining semantic and keyword search.
    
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
            chunk_size=1000,
            chunk_overlap=200,
            length_function=len
        )
        self.embeddings = OpenAIEmbeddings()
        self.llm = ChatOpenAI(model_name="gpt-3.5-turbo", temperature=0)
        self.vectorstore = None
        self.bm25_retriever = None
        self.hybrid_retriever = None
        self.qa_chain = None
        self.documents = []
        
    def extract_text_from_pdf(self, pdf_path: Path) -> str:
        """Extract all text from a single PDF file."""
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        text = ""
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page_num, page in enumerate(pdf_reader.pages):
                page_text = page.extract_text()
                text += page_text
        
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
    
    def create_vector_store(self, documents: List[Document]) -> Chroma:
        """Create and persist vector store from documents."""
        self.vectorstore = Chroma.from_documents(
            documents=documents,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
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
    
    def create_hybrid_retriever(self):
        """Create a hybrid retriever combining dense and sparse search."""
        dense_retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        
        def hybrid_search(query: str) -> List[Document]:
            """Perform hybrid search combining both methods."""
            dense_docs = dense_retriever.get_relevant_documents(query)
            sparse_docs = self.bm25_retriever.get_relevant_documents(query)
            
            fused_docs = self.reciprocal_rank_fusion(dense_docs, sparse_docs)
            return fused_docs
        
        self.hybrid_retriever = hybrid_search
    
    def setup_qa_chain(self):
        """Set up the question-answering chain."""
        if self.hybrid_retriever is None:
            raise ValueError("Hybrid retriever not initialized. Call process_pdf() first.")
        
        prompt_template = """Use the following pieces of context to answer the question at the end.
The context has been retrieved using both semantic search and keyword matching for comprehensive results.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}

Question: {question}

Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        from langchain.chains import RetrievalQA
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=self.vectorstore.as_retriever(),
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
    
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
        
        print("Creating vector store (dense retrieval)...")
        self.create_vector_store(all_documents)
        
        print("Creating BM25 retriever (sparse retrieval)...")
        self.create_bm25_retriever(all_documents)
        
        print("Creating hybrid retriever...")
        self.create_hybrid_retriever()
        
        print("Setting up QA chain...")
        self.setup_qa_chain()
        
        print("PDF processing complete!")
    
    def query(self, question: str) -> dict:
        """
        Query the hybrid RAG system with a question.
        
        Args:
            question: The question to ask
            
        Returns:
            Dictionary with answer and source documents
        """
        if self.qa_chain is None:
            raise ValueError("QA chain not initialized. Call process_pdf() first.")
        
        # Use hybrid retriever for better context
        relevant_docs = self.hybrid_retriever(question)
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        # Generate answer
        from langchain.chains import LLMChain
        from langchain.prompts import PromptTemplate
        
        prompt_template = """Use the following pieces of context to answer the question at the end.
The context has been retrieved using both semantic search and keyword matching for comprehensive results.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}

Question: {question}

Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        chain = LLMChain(llm=self.llm, prompt=PROMPT)
        answer = chain.run(context=context, question=question)
        
        return {
            "answer": answer,
            "source_documents": relevant_docs,
            "retrieval_method": "hybrid (semantic + keyword)"
        }
    
    def load_existing_vectorstore(self) -> None:
        """Load an existing vector store from disk."""
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        # Note: BM25 needs to be recreated from documents
        print("Warning: BM25 retriever needs to be recreated from documents")


class HybridRetriever:
    """
    Custom retriever that combines dense and sparse retrieval.
    Implements the hybrid search pattern.
    """
    
    def __init__(self, dense_retriever, sparse_retriever, k: int = 60):
        """
        Initialize hybrid retriever.
        
        Args:
            dense_retriever: Vector store retriever (semantic)
            sparse_retriever: BM25 retriever (keyword)
            k: RRF constant
        """
        self.dense_retriever = dense_retriever
        self.sparse_retriever = sparse_retriever
        self.k = k
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """Retrieve relevant documents using hybrid search."""
        dense_docs = self.dense_retriever.get_relevant_documents(query)
        sparse_docs = self.sparse_retriever.get_relevant_documents(query)
        
        # Combine using RRF
        scores = defaultdict(float)
        
        for rank, doc in enumerate(dense_docs):
            doc_id = doc.metadata.get("index", str(doc.page_content))
            scores[doc_id] += 1 / (self.k + rank + 1)
        
        for rank, doc in enumerate(sparse_docs):
            doc_id = doc.metadata.get("index", str(doc.page_content))
            scores[doc_id] += 1 / (self.k + rank + 1)
        
        # Sort and return top documents
        all_docs = dense_docs + sparse_docs
        seen = set()
        unique_docs = []
        
        for doc in all_docs:
            doc_id = doc.metadata.get("index", str(doc.page_content))
            if doc_id not in seen:
                seen.add(doc_id)
                unique_docs.append(doc)
        
        # Sort by score
        unique_docs.sort(
            key=lambda x: scores.get(x.metadata.get("index", str(x.page_content)), 0),
            reverse=True
        )
        
        return unique_docs[:4]


def main():
    """Example usage of the Hybrid RAG system."""
    # Initialize - will automatically use PDF from docs folder
    rag = HybridRAG()
    
    # Process the PDF (run once)
    rag.process_pdf()
    
    # Query the system
    question = "What is the main topic of this document?"
    result = rag.query(question)
    
    print(f"\nQuestion: {question}")
    print(f"Answer: {result['answer']}")
    print(f"\nRetrieval Method: {result['retrieval_method']}")
    print(f"Sources used: {len(result['source_documents'])}")


if __name__ == "__main__":
    main()
