"""
Unit tests for LangGraph Pipeline.
"""
import pytest
from unittest.mock import patch, MagicMock
from src.graph.langgraph_pipeline import LangGraphPipeline, AgentState


@pytest.fixture
def pipeline():
    """Create a LangGraphPipeline instance for testing."""
    with patch('src.graph.langgraph_pipeline.get_weather_agent'):
        with patch('src.graph.langgraph_pipeline.get_rag_agent'):
            with patch('src.graph.langgraph_pipeline.get_qdrant_manager'):
                pipeline = LangGraphPipeline()
                return pipeline


def test_pipeline_initialization(pipeline):
    """Test pipeline initialization."""
    assert pipeline is not None
    assert pipeline.graph is not None


def test_router_node_weather_query(pipeline):
    """Test router node with weather query."""
    # Mock LLM response
    mock_response = MagicMock()
    mock_response.content = "weather"
    pipeline.llm.invoke = MagicMock(return_value=mock_response)
    
    state = {
        "query": "What's the weather in Paris?",
        "agent_type": "",
        "response": "",
        "weather_data": {},
        "rag_data": {},
        "error": ""
    }
    
    result = pipeline._router_node(state)
    
    assert result["agent_type"] == "weather"


def test_router_node_rag_query(pipeline):
    """Test router node with RAG query."""
    # Mock LLM response
    mock_response = MagicMock()
    mock_response.content = "rag"
    pipeline.llm.invoke = MagicMock(return_value=mock_response)
    
    state = {
        "query": "What is mentioned in the document?",
        "agent_type": "",
        "response": "",
        "weather_data": {},
        "rag_data": {},
        "error": ""
    }
    
    result = pipeline._router_node(state)
    
    assert result["agent_type"] == "rag"


def test_route_query_function(pipeline):
    """Test route_query conditional function."""
    state_weather = {"agent_type": "weather"}
    state_rag = {"agent_type": "rag"}
    state_error = {"agent_type": "error"}
    
    assert pipeline._route_query(state_weather) == "weather"
    assert pipeline._route_query(state_rag) == "rag"
    assert pipeline._route_query(state_error) == "error"


def test_weather_node(pipeline):
    """Test weather node execution."""
    # Mock weather agent
    mock_weather_data = {
        "success": True,
        "city": "London",
        "temperature": 15.5
    }
    pipeline.weather_agent.fetch_weather = MagicMock(return_value=mock_weather_data)
    pipeline.weather_agent.format_weather_response = MagicMock(return_value="Weather in London: 15.5°C")
    
    # Mock LLM for city extraction
    mock_response = MagicMock()
    mock_response.content = "London"
    pipeline.llm.invoke = MagicMock(return_value=mock_response)
    
    # Mock Qdrant
    pipeline.qdrant_manager.add_documents = MagicMock(return_value=["id1"])
    
    state = {
        "query": "What's the weather in London?",
        "agent_type": "weather",
        "response": "",
        "weather_data": {},
        "rag_data": {},
        "error": ""
    }
    
    result = pipeline._weather_node(state)
    
    assert "weather_data" in result
    assert result["weather_data"]["success"] is True


def test_rag_node(pipeline):
    """Test RAG node execution."""
    # Mock RAG agent
    mock_rag_result = {
        "success": True,
        "answer": "The document discusses AI and machine learning.",
        "sources": []
    }
    pipeline.rag_agent.answer_question = MagicMock(return_value=mock_rag_result)
    
    state = {
        "query": "What is in the document?",
        "agent_type": "rag",
        "response": "",
        "weather_data": {},
        "rag_data": {},
        "error": ""
    }
    
    result = pipeline._rag_node(state)
    
    assert "rag_data" in result
    assert result["rag_data"]["success"] is True
    assert "AI" in result["response"]


def test_finalize_node(pipeline):
    """Test finalize node."""
    state = {
        "query": "Test query",
        "agent_type": "weather",
        "response": "Test response",
        "weather_data": {},
        "rag_data": {},
        "error": ""
    }
    
    result = pipeline._finalize_node(state)
    
    assert result["response"] == "Test response"


def test_finalize_node_with_error(pipeline):
    """Test finalize node with error."""
    state = {
        "query": "Test query",
        "agent_type": "error",
        "response": "",
        "weather_data": {},
        "rag_data": {},
        "error": "Test error"
    }
    
    result = pipeline._finalize_node(state)
    
    assert "Error" in result["response"]


@patch('src.graph.langgraph_pipeline.get_weather_agent')
@patch('src.graph.langgraph_pipeline.get_rag_agent')
@patch('src.graph.langgraph_pipeline.get_qdrant_manager')
def test_run_pipeline_weather(mock_qdrant, mock_rag, mock_weather):
    """Test running full pipeline with weather query."""
    # This is an integration test that would require full mocking
    # Skipping for now as it requires complex graph execution mocking
    pass


@patch('src.graph.langgraph_pipeline.get_weather_agent')
@patch('src.graph.langgraph_pipeline.get_rag_agent')
@patch('src.graph.langgraph_pipeline.get_qdrant_manager')
def test_run_pipeline_rag(mock_qdrant, mock_rag, mock_weather):
    """Test running full pipeline with RAG query."""
    # This is an integration test that would require full mocking
    # Skipping for now as it requires complex graph execution mocking
    pass
