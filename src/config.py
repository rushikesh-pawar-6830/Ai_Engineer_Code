"""
Configuration file for the AI pipeline application.
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class Config:
    """Application configuration."""
    
    # API Keys
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    print(OPENAI_API_KEY)
    OPENWEATHERMAP_API_KEY = os.getenv("OPENWEATHERMAP_API_KEY")
    print(OPENWEATHERMAP_API_KEY)
    
    # LangSmith Configuration
    LANGCHAIN_TRACING_V2 = os.getenv("LANGCHAIN_TRACING_V2", "true")
    LANGCHAIN_ENDPOINT = os.getenv("LANGCHAIN_ENDPOINT", "https://api.smith.langchain.com")
    LANGCHAIN_API_KEY = os.getenv("LANGCHAIN_API_KEY")
    LANGCHAIN_PROJECT = os.getenv("LANGCHAIN_PROJECT", "ai-engineer-assignment")
    
    # LLM Configuration
    LLM_MODEL = "gpt-3.5-turbo"
    LLM_TEMPERATURE = 0.7
    
    # Embedding Configuration
    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    
    # Qdrant Configuration (In-Memory Mode)
    QDRANT_LOCATION = ":memory:"
    QDRANT_COLLECTION_PDF = "pdf_documents"
    QDRANT_COLLECTION_WEATHER = "weather_data"
    VECTOR_SIZE = 384  # For all-MiniLM-L6-v2
    
    # PDF Processing
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    # OpenWeatherMap API
    WEATHER_API_URL = "https://api.openweathermap.org/data/2.5/weather"
    
    @classmethod
    def validate(cls):
        """Validate that required environment variables are set."""
        required_vars = {
            "OPENAI_API_KEY": cls.OPENAI_API_KEY,
            "OPENWEATHERMAP_API_KEY": cls.OPENWEATHERMAP_API_KEY,
            "LANGCHAIN_API_KEY": cls.LANGCHAIN_API_KEY,
        }
        
        missing = [key for key, value in required_vars.items() if not value]
        
        if missing:
            raise ValueError(
                f"Missing required environment variables: {', '.join(missing)}\n"
                f"Please create a .env file based on .env.example"
            )
        
        return True


# Validate configuration on import
if __name__ != "__main__":
    try:
        Config.validate()
    except ValueError as e:
        print(f"Warning: {e}")
