# Quick Setup Guide

## ✅ All Files Created!

Your project structure is now complete with all main script files:

### **Core Components:**
- ✅ `src/config.py` - Configuration management
- ✅ `src/vector_store/qdrant_manager.py` - In-memory Qdrant manager
- ✅ `src/utils/pdf_processor.py` - PDF loading and chunking
- ✅ `src/utils/embeddings.py` - Embedding utilities
- ✅ `src/agents/weather_agent.py` - Weather API integration
- ✅ `src/agents/rag_agent.py` - RAG implementation
- ✅ `src/graph/langgraph_pipeline.py` - LangGraph orchestration
- ✅ `app.py` - Streamlit UI
- ✅ All test files in `tests/`

---

## 🚀 Next Steps

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Setup API Keys

Create `.env` file:
```bash
copy .env.example .env
```

Edit `.env` and add your keys:
```env
OPENAI_API_KEY=sk-your-key-here
OPENWEATHERMAP_API_KEY=your-key-here
LANGCHAIN_API_KEY=your-key-here
```

**Get API Keys:**
- **OpenAI**: https://platform.openai.com/api-keys
- **OpenWeatherMap**: https://openweathermap.org/api (Free tier available)
- **LangSmith**: https://smith.langchain.com/ (Sign up for free)

### 3. Add Sample PDF

Place a PDF file in the `data/` folder:
```bash
# Example: Copy any PDF to data folder
copy "C:\path\to\your\document.pdf" data\sample.pdf
```

### 4. Run Tests
```bash
pytest tests/ -v
```

### 5. Start the Application
```bash
streamlit run app.py
```

---

## 📋 How It Works

### **Query Flow:**

1. **User asks a question** in Streamlit UI
2. **Router Node** (LangGraph) classifies the query:
   - Weather-related → Weather Agent
   - Document-related → RAG Agent
3. **Agent processes** the query:
   - **Weather Agent**: Calls OpenWeatherMap API
   - **RAG Agent**: Searches PDF embeddings in Qdrant
4. **LLM generates** final response
5. **Response stored** in Qdrant for history
6. **LangSmith tracks** all LLM calls

### **Example Queries:**

**Weather:**
- "What's the weather in London?"
- "Tell me the temperature in Tokyo"
- "Is it raining in Paris?"

**Document Q&A:**
- "What is mentioned about AI in the document?"
- "Summarize the main points"
- "Explain the concept discussed in the PDF"

---

## 🧪 Testing

Run specific test suites:
```bash
# Test weather agent
pytest tests/test_weather.py -v

# Test RAG agent
pytest tests/test_rag.py -v

# Test LangGraph pipeline
pytest tests/test_graph.py -v

# Test PDF processor
pytest tests/test_pdf_processor.py -v

# Run all tests
pytest tests/ -v
```

---

## 🔍 LangSmith Monitoring

1. Go to https://smith.langchain.com/
2. Navigate to your project: `ai-engineer-assignment`
3. View traces for:
   - Query routing decisions
   - LLM calls
   - RAG retrieval quality
   - Weather API interactions

---

## 📊 Streamlit UI Features

- **Chat Interface**: Ask questions naturally
- **Agent Badges**: See which agent handled your query
- **PDF Upload**: Upload documents directly in the UI
- **Vector Store Stats**: Monitor document count
- **Source Display**: View retrieved context for RAG queries
- **Clear Data**: Reset collections

---

## 🛠️ Troubleshooting

### Issue: Import errors
**Solution**: Make sure you're in the virtual environment
```bash
.\venv\Scripts\activate
```

### Issue: API key errors
**Solution**: Check your `.env` file has all required keys

### Issue: No PDF found
**Solution**: Add a PDF file to the `data/` folder

### Issue: Qdrant errors
**Solution**: The in-memory mode doesn't require any setup, but make sure `qdrant-client` is installed

---

## 📁 Project Structure

```
Assignment/
├── src/
│   ├── agents/
│   │   ├── weather_agent.py      ✅ Weather API
│   │   └── rag_agent.py           ✅ RAG Q&A
│   ├── graph/
│   │   └── langgraph_pipeline.py  ✅ Orchestration
│   ├── vector_store/
│   │   └── qdrant_manager.py      ✅ In-memory DB
│   ├── utils/
│   │   ├── pdf_processor.py       ✅ PDF handling
│   │   └── embeddings.py          ✅ Embeddings
│   └── config.py                  ✅ Config
├── tests/                         ✅ All tests
├── data/                          📁 Add PDFs here
├── app.py                         ✅ Streamlit UI
└── requirements.txt               ✅ Dependencies
```

---

## 🎯 Assignment Checklist

- [x] LangGraph with two agents (Weather + RAG)
- [x] Router node for decision making
- [x] OpenWeatherMap API integration
- [x] PDF RAG with embeddings
- [x] Qdrant vector database (in-memory)
- [x] LangSmith integration
- [x] Streamlit UI
- [x] Unit tests
- [x] Clean, modular code
- [ ] Add sample PDF to data/
- [ ] Setup API keys in .env
- [ ] Run and test application
- [ ] Record Loom video

---

## 📹 Recording Your Demo

For the Loom video, demonstrate:
1. **Code walkthrough** (5 min)
   - Explain LangGraph pipeline
   - Show router logic
   - Explain RAG implementation

2. **Live demo** (5 min)
   - Upload a PDF
   - Ask weather questions
   - Ask document questions
   - Show agent routing

3. **LangSmith results** (3 min)
   - Show traces
   - Explain evaluation metrics
   - Demonstrate debugging

---

## 🎉 You're Ready!

All code is complete. Just:
1. Install dependencies
2. Add API keys
3. Add a PDF
4. Run the app!

Good luck with your assignment! 🚀
