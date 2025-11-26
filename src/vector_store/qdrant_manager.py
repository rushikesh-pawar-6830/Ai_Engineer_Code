"""
Qdrant Vector Store Manager with In-Memory Mode.
"""
from typing import List, Dict, Any, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import uuid

from src.config import Config


class QdrantManager:
    """Manages Qdrant vector database operations in memory."""
    
    def __init__(self):
        """Initialize Qdrant client in memory mode."""
        # Initialize Qdrant in memory mode
        self.client = QdrantClient(location=Config.QDRANT_LOCATION)
        
        # Initialize embedding model
        self.embedding_model = SentenceTransformer(Config.EMBEDDING_MODEL)
        
        # Create collections
        self._create_collections()
    
    def _create_collections(self):
        """Create collections for PDF documents and weather data."""
        collections = [
            Config.QDRANT_COLLECTION_PDF,
            Config.QDRANT_COLLECTION_WEATHER
        ]
        
        for collection_name in collections:
            # Check if collection exists
            try:
                self.client.get_collection(collection_name)
                print(f"Collection '{collection_name}' already exists.")
            except Exception:
                # Create collection if it doesn't exist
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(
                        size=Config.VECTOR_SIZE,
                        distance=Distance.COSINE
                    )
                )
                print(f"Created collection '{collection_name}'.")
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Generate embedding for a given text.
        
        Args:
            text: Input text to embed
            
        Returns:
            List of floats representing the embedding
        """
        embedding = self.embedding_model.encode(text)
        return embedding.tolist()
    
    def add_documents(
        self,
        collection_name: str,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        """
        Add documents to a collection.
        
        Args:
            collection_name: Name of the collection
            texts: List of text documents
            metadatas: Optional list of metadata dictionaries
            
        Returns:
            List of document IDs
        """
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        points = []
        doc_ids = []
        
        for idx, (text, metadata) in enumerate(zip(texts, metadatas)):
            doc_id = str(uuid.uuid4())
            doc_ids.append(doc_id)
            
            # Generate embedding
            embedding = self.generate_embedding(text)
            
            # Create point
            point = PointStruct(
                id=doc_id,
                vector=embedding,
                payload={
                    "text": text,
                    **metadata
                }
            )
            points.append(point)
        
        # Upload points
        self.client.upsert(
            collection_name=collection_name,
            points=points
        )
        
        print(f"Added {len(points)} documents to '{collection_name}'.")
        return doc_ids
    
    def search(
        self,
        collection_name: str,
        query: str,
        limit: int = 5
    ) -> List[Dict[str, Any]]:
        """
        Search for similar documents in a collection.
        
        Args:
            collection_name: Name of the collection
            query: Search query
            limit: Maximum number of results
            
        Returns:
            List of search results with text and metadata
        """
        # Generate query embedding
        query_embedding = self.generate_embedding(query)
        
        # Search
        search_results = self.client.search(
            collection_name=collection_name,
            query_vector=query_embedding,
            limit=limit
        )
        
        # Format results
        results = []
        for result in search_results:
            results.append({
                "id": result.id,
                "score": result.score,
                "text": result.payload.get("text", ""),
                "metadata": {k: v for k, v in result.payload.items() if k != "text"}
            })
        
        return results
    
    def get_collection_info(self, collection_name: str) -> Dict[str, Any]:
        """
        Get information about a collection.
        
        Args:
            collection_name: Name of the collection
            
        Returns:
            Dictionary with collection information
        """
        try:
            collection = self.client.get_collection(collection_name)
            return {
                "name": collection_name,
                "vectors_count": collection.vectors_count,
                "points_count": collection.points_count,
                "status": "ready"
            }
        except Exception as e:
            return {
                "name": collection_name,
                "error": str(e),
                "status": "error"
            }
    
    def delete_collection(self, collection_name: str):
        """Delete a collection."""
        self.client.delete_collection(collection_name)
        print(f"Deleted collection '{collection_name}'.")
    
    def clear_collection(self, collection_name: str):
        """Clear all documents from a collection."""
        # Delete and recreate collection
        self.delete_collection(collection_name)
        self.client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(
                size=Config.VECTOR_SIZE,
                distance=Distance.COSINE
            )
        )
        print(f"Cleared collection '{collection_name}'.")


# Singleton instance
_qdrant_manager = None


def get_qdrant_manager() -> QdrantManager:
    """Get or create QdrantManager singleton instance."""
    global _qdrant_manager
    if _qdrant_manager is None:
        _qdrant_manager = QdrantManager()
    return _qdrant_manager
