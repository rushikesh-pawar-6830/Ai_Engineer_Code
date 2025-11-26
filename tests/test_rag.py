"""
Unit tests for RAG Agent.
"""
import pytest
from unittest.mock import patch, MagicMock
from src.agents.rag_agent import RAGAgent, get_rag_agent


@pytest.fixture
def rag_agent():
    """Create a RAGAgent instance for testing."""
    with patch('src.agents.rag_agent.get_qdrant_manager'):
        with patch('src.agents.rag_agent.get_pdf_processor'):
            agent = RAGAgent()
            return agent


def test_rag_agent_initialization(rag_agent):
    """Test RAGAgent initialization."""
    assert rag_agent is not None
    assert rag_agent.collection_name is not None


def test_retrieve_context(rag_agent):
    """Test context retrieval from vector store."""
    # Mock search results
    mock_results = [
        {
            "id": "1",
            "score": 0.95,
            "text": "This is a test document about AI.",
            "metadata": {"source": "test.pdf"}
        }
    ]
    
    rag_agent.qdrant_manager.search = MagicMock(return_value=mock_results)
    
    results = rag_agent.retrieve_context("What is AI?", top_k=3)
    
    assert len(results) > 0
    assert results[0]["text"] == "This is a test document about AI."


def test_answer_question_success(rag_agent):
    """Test successful question answering."""
    # Mock retrieval
    mock_docs = [
        {
            "id": "1",
            "score": 0.95,
            "text": "AI stands for Artificial Intelligence.",
            "metadata": {"source": "test.pdf"}
        }
    ]
    rag_agent.qdrant_manager.search = MagicMock(return_value=mock_docs)
    
    # Mock LLM response
    mock_response = MagicMock()
    mock_response.content = "AI stands for Artificial Intelligence, which is the simulation of human intelligence."
    rag_agent.llm.invoke = MagicMock(return_value=mock_response)
    
    result = rag_agent.answer_question("What is AI?")
    
    assert result["success"] is True
    assert "answer" in result
    assert len(result["sources"]) > 0


def test_answer_question_no_context(rag_agent):
    """Test question answering with no relevant context."""
    # Mock empty retrieval
    rag_agent.qdrant_manager.search = MagicMock(return_value=[])
    
    result = rag_agent.answer_question("What is quantum computing?")
    
    assert result["success"] is False
    assert "No relevant information" in result["answer"]


def test_load_pdf_to_vectorstore(rag_agent):
    """Test loading PDF to vector store."""
    # Mock PDF processing
    mock_documents = [
        {"text": "Chunk 1", "metadata": {"source": "test.pdf", "chunk_id": 0}},
        {"text": "Chunk 2", "metadata": {"source": "test.pdf", "chunk_id": 1}}
    ]
    rag_agent.pdf_processor.process_pdf = MagicMock(return_value=mock_documents)
    rag_agent.qdrant_manager.add_documents = MagicMock(return_value=["id1", "id2"])
    
    result = rag_agent.load_pdf_to_vectorstore("test.pdf")
    
    assert result["success"] is True
    assert result["num_chunks"] == 2


def test_get_collection_stats(rag_agent):
    """Test getting collection statistics."""
    mock_stats = {
        "name": "pdf_documents",
        "vectors_count": 10,
        "points_count": 10,
        "status": "ready"
    }
    rag_agent.qdrant_manager.get_collection_info = MagicMock(return_value=mock_stats)
    
    stats = rag_agent.get_collection_stats()
    
    assert stats["name"] == "pdf_documents"
    assert stats["points_count"] == 10
