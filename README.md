# AI Engineer Assignment - LangGraph RAG Pipeline

An AI pipeline using LangChain, LangGraph, and LangSmith that demonstrates agentic workflows with weather API integration and PDF-based RAG (Retrieval-Augmented Generation).

## 🎯 Features

- **Agentic Router**: Intelligent query routing using LangGraph
- **Weather Agent**: Real-time weather data from OpenWeatherMap API
- **RAG Agent**: Question-answering from PDF documents
- **Vector Database**: In-memory Qdrant for semantic search
- **LLM Integration**: OpenAI GPT-3.5-turbo via LangChain
- **Monitoring**: LangSmith for LLM evaluation and tracing
- **UI**: Streamlit chat interface
- **Testing**: Comprehensive unit tests

## 📁 Project Structure

```
Assignment/
├── src/
│   ├── agents/
│   │   ├── weather_agent.py      # Weather API integration
│   │   └── rag_agent.py           # PDF RAG implementation
│   ├── graph/
│   │   └── langgraph_pipeline.py  # LangGraph orchestration
│   ├── vector_store/
│   │   └── qdrant_manager.py      # Qdrant in-memory manager
│   ├── utils/
│   │   ├── pdf_processor.py       # PDF loading and chunking
│   │   └── embeddings.py          # Embedding utilities
│   └── config.py                  # Configuration management
├── tests/
│   ├── test_weather.py
│   ├── test_rag.py
│   └── test_graph.py
├── data/
│   └── sample.pdf                 # Sample PDF for testing
├── app.py                         # Streamlit UI
├── requirements.txt
├── .env.example
└── README.md
```

## 🚀 Setup Instructions

### 1. Clone and Navigate

```bash
cd c:\Users\pawar\Desktop\Assignment
```

### 2. Create Virtual Environment

```bash
python -m venv venv
.\venv\Scripts\activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file from the example:

```bash
copy .env.example .env
```

Edit `.env` and add your API keys:

```env
OPENAI_API_KEY=sk-...
OPENWEATHERMAP_API_KEY=...
LANGCHAIN_API_KEY=...
```

**Getting API Keys:**
- **OpenAI**: https://platform.openai.com/api-keys
- **OpenWeatherMap**: https://openweathermap.org/api
- **LangSmith**: https://smith.langchain.com/

### 5. Add Sample PDF

Place a PDF document in the `data/` folder for testing the RAG functionality.

## 🏃 Running the Application

### Streamlit UI

```bash
streamlit run app.py
```

### Run Tests

```bash
pytest tests/ -v
```

## 🔧 Technical Implementation

### Architecture Overview

```
User Query → LangGraph Router
    ├─→ Weather Agent → OpenWeatherMap API → LLM → Qdrant
    └─→ RAG Agent → Vector Search → LLM → Response
```

### Key Components

1. **LangGraph Pipeline**
   - Router node: Classifies query intent
   - Weather node: Fetches and processes weather data
   - RAG node: Retrieves relevant PDF chunks
   - LLM processing: Generates final responses

2. **Qdrant Vector Store (In-Memory)**
   - Collection: `pdf_documents` - Stores PDF embeddings
   - Collection: `weather_data` - Stores weather query history
   - Embedding Model: `sentence-transformers/all-MiniLM-L6-v2`

3. **LangSmith Integration**
   - Automatic tracing of all LLM calls
   - Response evaluation and debugging
   - Project: `ai-engineer-assignment`

## 📊 LangSmith Evaluation

Access your LangSmith dashboard at: https://smith.langchain.com/

View traces for:
- Query routing decisions
- LLM response generation
- RAG retrieval quality
- Weather API calls

## 🧪 Testing

Run specific test suites:

```bash
# Test weather agent
pytest tests/test_weather.py -v

# Test RAG agent
pytest tests/test_rag.py -v

# Test LangGraph pipeline
pytest tests/test_graph.py -v
```

## 📝 Usage Examples

### Weather Query
```
User: "What's the weather in London?"
Agent: Routes to Weather Agent → Fetches data → Generates response
```

### PDF Query
```
User: "What is mentioned about AI in the document?"
Agent: Routes to RAG Agent → Searches PDF → Generates answer
```

## 🛠️ Development Status

- [x] Project structure setup
- [x] Configuration management
- [x] Qdrant in-memory integration
- [ ] PDF processor
- [ ] Weather agent
- [ ] RAG agent
- [ ] LangGraph pipeline
- [ ] Streamlit UI
- [ ] Unit tests
- [ ] Documentation

## 📹 Demo Video

[Loom video link will be added here]

## 🤝 Contributing

This is an assignment project. For questions, please contact the developer.

## 📄 License

MIT License
