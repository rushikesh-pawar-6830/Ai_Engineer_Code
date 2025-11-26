"""
PDF Processing utilities for document loading and chunking.
"""
from typing import List, Dict, Any
from pypdf import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os

from src.config import Config


class PDFProcessor:
    """Handles PDF document loading and text chunking."""
    
    def __init__(self):
        """Initialize PDF processor with text splitter."""
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=Config.CHUNK_SIZE,
            chunk_overlap=Config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_pdf(self, pdf_path: str) -> str:
        """
        Load and extract text from a PDF file.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Extracted text from the PDF
        """
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF file not found: {pdf_path}")
        
        reader = PdfReader(pdf_path)
        text = ""
        
        for page in reader.pages:
            text += page.extract_text() + "\n"
        
        return text.strip()
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into chunks.
        
        Args:
            text: Input text to chunk
            
        Returns:
            List of text chunks
        """
        chunks = self.text_splitter.split_text(text)
        return chunks
    
    def process_pdf(self, pdf_path: str) -> List[Dict[str, Any]]:
        """
        Process PDF: load and chunk with metadata.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            List of dictionaries with text chunks and metadata
        """
        # Load PDF
        full_text = self.load_pdf(pdf_path)
        
        # Chunk text
        chunks = self.chunk_text(full_text)
        
        # Create documents with metadata
        documents = []
        for idx, chunk in enumerate(chunks):
            documents.append({
                "text": chunk,
                "metadata": {
                    "source": os.path.basename(pdf_path),
                    "chunk_id": idx,
                    "total_chunks": len(chunks)
                }
            })
        
        return documents
    
    def load_multiple_pdfs(self, pdf_directory: str) -> List[Dict[str, Any]]:
        """
        Load and process multiple PDFs from a directory.
        
        Args:
            pdf_directory: Directory containing PDF files
            
        Returns:
            List of all document chunks from all PDFs
        """
        all_documents = []
        
        if not os.path.exists(pdf_directory):
            raise FileNotFoundError(f"Directory not found: {pdf_directory}")
        
        pdf_files = [f for f in os.listdir(pdf_directory) if f.endswith('.pdf')]
        
        if not pdf_files:
            raise ValueError(f"No PDF files found in {pdf_directory}")
        
        for pdf_file in pdf_files:
            pdf_path = os.path.join(pdf_directory, pdf_file)
            documents = self.process_pdf(pdf_path)
            all_documents.extend(documents)
        
        return all_documents


def get_pdf_processor() -> PDFProcessor:
    """Get PDFProcessor instance."""
    return PDFProcessor()
