"""
Naive RAG Implementation
A simple, clean approach to Retrieval-Augmented Generation using PDF documents.

This implementation follows the principle of simplicity:
- Extract text from PDF
- Split into chunks
- Create embeddings
- Store in vector database
- Retrieve relevant chunks
- Generate response

Author: Guido van Rossum style - Simple, readable, Pythonic
"""

import os
from typing import List, Optional
from pathlib import Path

import PyPDF2
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


class NaiveRAG:
    """A straightforward RAG implementation for PDF documents."""
    
    def __init__(self, pdf_path: str = None, persist_directory: str = "./chroma_db", docs_folder: str = "../docs"):
        """
        Initialize the Naive RAG system.
        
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
        self.qa_chain = None
        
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
    
    def create_vector_store(self, all_chunks: List[dict]) -> Chroma:
        """Create and persist vector store from text chunks with metadata."""
        self.vectorstore = Chroma.from_documents(
            documents=all_chunks,
            embedding=self.embeddings,
            persist_directory=self.persist_directory
        )
        return self.vectorstore
    
    def setup_qa_chain(self):
        """Set up the question-answering chain."""
        if self.vectorstore is None:
            raise ValueError("Vector store not initialized. Call process_pdf() first.")
        
        retriever = self.vectorstore.as_retriever(
            search_type="similarity",
            search_kwargs={"k": 4}
        )
        
        prompt_template = """Use the following pieces of context to answer the question at the end.
If you don't know the answer, just say that you don't know, don't try to make up an answer.

Context: {context}

Question: {question}

Answer:"""
        
        PROMPT = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )
        
        self.qa_chain = RetrievalQA.from_chain_type(
            llm=self.llm,
            chain_type="stuff",
            retriever=retriever,
            return_source_documents=True,
            chain_type_kwargs={"prompt": PROMPT}
        )
    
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
        
        print("Setting up QA chain...")
        self.setup_qa_chain()
        
        print("PDF processing complete!")
    
    def query(self, question: str) -> dict:
        """
        Query the RAG system with a question.
        
        Args:
            question: The question to ask
            
        Returns:
            Dictionary with answer and source documents
        """
        if self.qa_chain is None:
            raise ValueError("QA chain not initialized. Call process_pdf() first.")
        
        result = self.qa_chain({"query": question})
        return {
            "answer": result["result"],
            "source_documents": result["source_documents"]
        }
    
    def load_existing_vectorstore(self) -> None:
        """Load an existing vector store from disk."""
        self.vectorstore = Chroma(
            persist_directory=self.persist_directory,
            embedding_function=self.embeddings
        )
        self.setup_qa_chain()


def main():
    """Example usage of the Naive RAG system."""
    # Initialize - will automatically use PDF from docs folder
    rag = NaiveRAG()
    
    # Process the PDF (run once)
    rag.process_pdf()
    
    # Query the system
    question = "What is the main topic of this document?"
    result = rag.query(question)
    
    print(f"\nQuestion: {question}")
    print(f"Answer: {result['answer']}")
    print(f"\nSources used: {len(result['source_documents'])}")


if __name__ == "__main__":
    main()
