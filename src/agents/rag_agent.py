"""
RAG (Retrieval-Augmented Generation) Agent for PDF question answering.
"""
from typing import List, Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

from src.config import Config
from src.vector_store.qdrant_manager import get_qdrant_manager
from src.utils.pdf_processor import get_pdf_processor


class RAGAgent:
    """Handles RAG-based question answering from PDF documents."""
    
    def __init__(self):
        """Initialize RAG Agent."""
        self.qdrant_manager = get_qdrant_manager()
        self.pdf_processor = get_pdf_processor()
        self.llm = ChatOpenAI(
            model=Config.LLM_MODEL,
            temperature=Config.LLM_TEMPERATURE,
            openai_api_key=Config.OPENAI_API_KEY
        )
        self.collection_name = Config.QDRANT_COLLECTION_PDF
    
    def load_pdf_to_vectorstore(self, pdf_path: str) -> Dict[str, Any]:
        """
        Load a PDF and store its embeddings in Qdrant.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Dictionary with loading status
        """
        try:
            # Process PDF
            documents = self.pdf_processor.process_pdf(pdf_path)
            
            # Extract texts and metadata
            texts = [doc["text"] for doc in documents]
            metadatas = [doc["metadata"] for doc in documents]
            
            # Add to vector store
            doc_ids = self.qdrant_manager.add_documents(
                collection_name=self.collection_name,
                texts=texts,
                metadatas=metadatas
            )
            
            return {
                "success": True,
                "message": f"Loaded {len(documents)} chunks from PDF",
                "num_chunks": len(documents),
                "doc_ids": doc_ids
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def load_pdf_directory(self, pdf_directory: str) -> Dict[str, Any]:
        """
        Load all PDFs from a directory into the vector store.
        
        Args:
            pdf_directory: Directory containing PDF files
            
        Returns:
            Dictionary with loading status
        """
        try:
            # Process all PDFs
            documents = self.pdf_processor.load_multiple_pdfs(pdf_directory)
            
            # Extract texts and metadata
            texts = [doc["text"] for doc in documents]
            metadatas = [doc["metadata"] for doc in documents]
            
            # Add to vector store
            doc_ids = self.qdrant_manager.add_documents(
                collection_name=self.collection_name,
                texts=texts,
                metadatas=metadatas
            )
            
            return {
                "success": True,
                "message": f"Loaded {len(documents)} chunks from directory",
                "num_chunks": len(documents),
                "doc_ids": doc_ids
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": str(e)
            }
    
    def retrieve_context(self, query: str, top_k: int = 3) -> List[Dict[str, Any]]:
        """
        Retrieve relevant context from vector store.
        
        Args:
            query: User query
            top_k: Number of top results to retrieve
            
        Returns:
            List of relevant document chunks
        """
        results = self.qdrant_manager.search(
            collection_name=self.collection_name,
            query=query,
            limit=top_k
        )
        return results
    
    def answer_question(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """
        Answer a question using RAG.
        
        Args:
            query: User question
            top_k: Number of context chunks to retrieve
            
        Returns:
            Dictionary with answer and metadata
        """
        try:
            # Retrieve relevant context
            retrieved_docs = self.retrieve_context(query, top_k)
            
            if not retrieved_docs:
                return {
                    "success": False,
                    "answer": "No relevant information found in the documents.",
                    "sources": []
                }
            
            # Prepare context
            context = "\n\n".join([
                f"[Source {i+1}]: {doc['text']}"
                for i, doc in enumerate(retrieved_docs)
            ])
            
            # Create prompt
            prompt = ChatPromptTemplate.from_messages([
                ("system", "You are a helpful assistant that answers questions based on the provided context. "
                          "If the answer is not in the context, say so clearly."),
                ("user", "Context:\n{context}\n\nQuestion: {question}\n\nAnswer:")
            ])
            
            # Generate answer
            chain = prompt | self.llm
            response = chain.invoke({
                "context": context,
                "question": query
            })
            
            answer = response.content
            
            # Prepare sources
            sources = [
                {
                    "text": doc["text"][:200] + "...",
                    "score": doc["score"],
                    "metadata": doc["metadata"]
                }
                for doc in retrieved_docs
            ]
            
            return {
                "success": True,
                "answer": answer,
                "sources": sources,
                "num_sources": len(sources)
            }
        
        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "answer": f"Error generating answer: {str(e)}"
            }
    
    def get_collection_stats(self) -> Dict[str, Any]:
        """Get statistics about the PDF collection."""
        return self.qdrant_manager.get_collection_info(self.collection_name)


def get_rag_agent() -> RAGAgent:
    """Get RAGAgent instance."""
    return RAGAgent()
