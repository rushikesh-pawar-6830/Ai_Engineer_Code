"""
Streamlit UI for the AI Pipeline Application.
"""
import streamlit as st
import os
from pathlib import Path

from src.graph.langgraph_pipeline import get_pipeline
from src.agents.rag_agent import get_rag_agent
from src.vector_store.qdrant_manager import get_qdrant_manager
from src.config import Config


# Page configuration
st.set_page_config(
    page_title="AI Pipeline - Weather & RAG",
    page_icon="🤖",
    layout="wide"
)

# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "pipeline" not in st.session_state:
    try:
        st.session_state.pipeline = get_pipeline()
        st.session_state.rag_agent = get_rag_agent()
        st.session_state.qdrant_manager = get_qdrant_manager()
    except Exception as e:
        st.error(f"Failed to initialize pipeline: {str(e)}")
        st.stop()


def load_pdfs_from_data_folder():
    """Load PDFs from the data folder."""
    data_folder = Path("data")
    
    if not data_folder.exists():
        return {"success": False, "error": "Data folder not found"}
    
    pdf_files = list(data_folder.glob("*.pdf"))
    
    if not pdf_files:
        return {"success": False, "error": "No PDF files found in data folder"}
    
    try:
        result = st.session_state.rag_agent.load_pdf_directory(str(data_folder))
        return result
    except Exception as e:
        return {"success": False, "error": str(e)}


# Sidebar
with st.sidebar:
    st.title("⚙️ Configuration")
    
    st.subheader("📚 Document Management")
    
    # PDF upload
    uploaded_file = st.file_uploader("Upload PDF", type=["pdf"])
    
    if uploaded_file:
        # Save uploaded file
        save_path = Path("data") / uploaded_file.name
        save_path.parent.mkdir(exist_ok=True)
        
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Load to vector store
        with st.spinner("Processing PDF..."):
            result = st.session_state.rag_agent.load_pdf_to_vectorstore(str(save_path))
        
        if result.get("success"):
            st.success(f"✅ Loaded {result['num_chunks']} chunks")
        else:
            st.error(f"❌ Error: {result.get('error')}")
    
    # Load existing PDFs button
    if st.button("📂 Load PDFs from data/ folder"):
        with st.spinner("Loading PDFs..."):
            result = load_pdfs_from_data_folder()
        
        if result.get("success"):
            st.success(f"✅ Loaded {result['num_chunks']} chunks")
        else:
            st.error(f"❌ {result.get('error')}")
    
    # Collection stats
    st.subheader("📊 Vector Store Stats")
    pdf_stats = st.session_state.qdrant_manager.get_collection_info(Config.QDRANT_COLLECTION_PDF)
    weather_stats = st.session_state.qdrant_manager.get_collection_info(Config.QDRANT_COLLECTION_WEATHER)
    
    st.metric("PDF Documents", pdf_stats.get("points_count", 0))
    st.metric("Weather Queries", weather_stats.get("points_count", 0))
    
    # Clear collections
    if st.button("🗑️ Clear All Data"):
        st.session_state.qdrant_manager.clear_collection(Config.QDRANT_COLLECTION_PDF)
        st.session_state.qdrant_manager.clear_collection(Config.QDRANT_COLLECTION_WEATHER)
        st.success("Cleared all collections")
        st.rerun()
    
    st.divider()
    
    # API Status
    st.subheader("🔑 API Status")
    st.write(f"OpenAI: {'✅' if Config.OPENAI_API_KEY else '❌'}")
    st.write(f"Weather: {'✅' if Config.OPENWEATHERMAP_API_KEY else '❌'}")
    st.write(f"LangSmith: {'✅' if Config.LANGCHAIN_API_KEY else '❌'}")


# Main chat interface
st.title("🤖 AI Pipeline - Weather & Document Q&A")
st.markdown("Ask about weather or questions from your documents!")

# Display chat messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        
        # Show agent type badge
        if message["role"] == "assistant" and "agent_type" in message:
            agent_type = message["agent_type"]
            if agent_type == "weather":
                st.badge("🌤️ Weather Agent", type="info")
            elif agent_type == "rag":
                st.badge("📚 RAG Agent", type="success")

# Chat input
if prompt := st.chat_input("Ask about weather or your documents..."):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Get response from pipeline
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                result = st.session_state.pipeline.run(prompt)
                
                response = result["response"]
                agent_type = result["agent_type"]
                
                st.markdown(response)
                
                # Show agent badge
                if agent_type == "weather":
                    st.badge("🌤️ Weather Agent", type="info")
                elif agent_type == "rag":
                    st.badge("📚 RAG Agent", type="success")
                
                # Show sources for RAG
                if agent_type == "rag" and result.get("metadata", {}).get("rag_data", {}).get("sources"):
                    with st.expander("📄 View Sources"):
                        sources = result["metadata"]["rag_data"]["sources"]
                        for i, source in enumerate(sources):
                            st.markdown(f"**Source {i+1}** (Score: {source['score']:.3f})")
                            st.text(source["text"])
                            st.divider()
                
                # Add assistant message
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": response,
                    "agent_type": agent_type
                })
            
            except Exception as e:
                error_msg = f"Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_msg
                })

# Footer
# st.divider()
# st.markdown("""
# # <div style='text-align: center; color: gray;'>
# #     <small>Powered by LangChain, LangGraph, and Qdrant | Monitored with LangSmith</small>
# # </div>
# """, unsafe_allow_html=True)
