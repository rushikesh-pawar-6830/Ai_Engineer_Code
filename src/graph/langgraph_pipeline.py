"""
LangGraph Pipeline for orchestrating weather and RAG agents.
"""
from typing import TypedDict, Literal, Annotated, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate

from src.config import Config
from src.agents.weather_agent import get_weather_agent
from src.agents.rag_agent import get_rag_agent
from src.vector_store.qdrant_manager import get_qdrant_manager


# Define the state
class AgentState(TypedDict):
    """State for the agent graph."""
    query: str
    agent_type: str  # "weather" or "rag"
    response: str
    weather_data: dict
    rag_data: dict
    error: str


class LangGraphPipeline:
    """Orchestrates the agentic pipeline using LangGraph."""
    
    def __init__(self):
        """Initialize the pipeline."""
        self.llm = ChatOpenAI(
            model=Config.LLM_MODEL,
            temperature=Config.LLM_TEMPERATURE,
            openai_api_key=Config.OPENAI_API_KEY
        )
        self.weather_agent = get_weather_agent()
        self.rag_agent = get_rag_agent()
        self.qdrant_manager = get_qdrant_manager()
        
        # Build the graph
        self.graph = self._build_graph()
    
    def _build_graph(self):
        """Build the LangGraph state graph."""
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("router", self._router_node)
        workflow.add_node("weather_agent", self._weather_node)
        workflow.add_node("rag_agent", self._rag_node)
        workflow.add_node("finalize", self._finalize_node)
        
        # Set entry point
        workflow.set_entry_point("router")
        
        # Add conditional edges from router
        workflow.add_conditional_edges(
            "router",
            self._route_query,
            {
                "weather": "weather_agent",
                "rag": "rag_agent",
                "error": "finalize"
            }
        )
        
        # Add edges to finalize
        workflow.add_edge("weather_agent", "finalize")
        workflow.add_edge("rag_agent", "finalize")
        workflow.add_edge("finalize", END)
        
        return workflow.compile()
    
    def _router_node(self, state: AgentState) -> AgentState:
        """
        Router node: Determines which agent to use.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with agent_type
        """
        query = state["query"]
        
        # Use LLM to classify the query
        prompt = ChatPromptTemplate.from_messages([
            ("system", "You are a query classifier. Classify the user query into one of these categories:\n"
                      "- 'weather': If the query is about weather, temperature, climate, or meteorological conditions\n"
                      "- 'rag': If the query is about document content, asking questions about uploaded PDFs, or general knowledge\n"
                      "Respond with ONLY the category name (weather or rag), nothing else."),
            ("user", "{query}")
        ])
        
        try:
            chain = prompt | self.llm
            response = chain.invoke({"query": query})
            agent_type = response.content.strip().lower()
            
            # Validate response
            if agent_type not in ["weather", "rag"]:
                # Default to RAG if unclear
                agent_type = "rag"
            
            state["agent_type"] = agent_type
            print(f"[Router] Query classified as: {agent_type}")
        
        except Exception as e:
            state["agent_type"] = "error"
            state["error"] = f"Router error: {str(e)}"
            print(f"[Router] Error: {str(e)}")
        
        return state
    
    def _route_query(self, state: AgentState) -> Literal["weather", "rag", "error"]:
        """
        Routing function for conditional edges.
        
        Args:
            state: Current agent state
            
        Returns:
            Next node to execute
        """
        agent_type = state.get("agent_type", "error")
        return agent_type
    
    def _weather_node(self, state: AgentState) -> AgentState:
        """
        Weather agent node: Fetches weather data.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with weather data
        """
        query = state["query"]
        print(f"[Weather Agent] Processing query: {query}")
        
        try:
            # Extract city name using LLM
            prompt = ChatPromptTemplate.from_messages([
                ("system", "Extract the city name from the weather query. "
                          "Respond with ONLY the city name, nothing else."),
                ("user", "{query}")
            ])
            
            chain = prompt | self.llm
            response = chain.invoke({"query": query})
            city = response.content.strip()
            
            # Fetch weather
            weather_data = self.weather_agent.fetch_weather(city)
            state["weather_data"] = weather_data
            
            # Format response
            if weather_data.get("success"):
                state["response"] = self.weather_agent.format_weather_response(weather_data)
                
                # Store in Qdrant for history
                self.qdrant_manager.add_documents(
                    collection_name=Config.QDRANT_COLLECTION_WEATHER,
                    texts=[state["response"]],
                    metadatas=[{"city": city, "query": query}]
                )
            else:
                state["response"] = f"Failed to fetch weather: {weather_data.get('error')}"
        
        except Exception as e:
            state["response"] = f"Weather agent error: {str(e)}"
            state["error"] = str(e)
        
        return state
    
    def _rag_node(self, state: AgentState) -> AgentState:
        """
        RAG agent node: Answers questions from documents.
        
        Args:
            state: Current agent state
            
        Returns:
            Updated state with RAG response
        """
        query = state["query"]
        print(f"[RAG Agent] Processing query: {query}")
        
        try:
            # Get answer from RAG
            result = self.rag_agent.answer_question(query)
            state["rag_data"] = result
            
            if result.get("success"):
                state["response"] = result["answer"]
            else:
                state["response"] = result.get("answer", "Could not generate answer")
        
        except Exception as e:
            state["response"] = f"RAG agent error: {str(e)}"
            state["error"] = str(e)
        
        return state
    
    def _finalize_node(self, state: AgentState) -> AgentState:
        """
        Finalize node: Prepares final response.
        
        Args:
            state: Current agent state
            
        Returns:
            Final state
        """
        if state.get("error"):
            state["response"] = f"Error: {state['error']}"
        
        print(f"[Finalize] Response ready")
        return state
    
    def run(self, query: str) -> Dict[str, Any]:
        """
        Run the pipeline with a user query.
        
        Args:
            query: User query
            
        Returns:
            Dictionary with response and metadata
        """
        # Initialize state
        initial_state = {
            "query": query,
            "agent_type": "",
            "response": "",
            "weather_data": {},
            "rag_data": {},
            "error": ""
        }
        
        # Run the graph
        final_state = self.graph.invoke(initial_state)
        
        return {
            "query": query,
            "agent_type": final_state.get("agent_type"),
            "response": final_state.get("response"),
            "metadata": {
                "weather_data": final_state.get("weather_data"),
                "rag_data": final_state.get("rag_data"),
                "error": final_state.get("error")
            }
        }


# Singleton instance
_pipeline = None


def get_pipeline() -> LangGraphPipeline:
    """Get or create LangGraphPipeline singleton."""
    global _pipeline
    if _pipeline is None:
        _pipeline = LangGraphPipeline()
    return _pipeline
