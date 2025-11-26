"""
Simple test script to verify API keys are working correctly.
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

print("=" * 60)
print("API KEY VERIFICATION TEST")
print("=" * 60)

# Test 1: Check if .env file is loaded
openai_key = os.getenv("OPENAI_API_KEY")
weather_key = os.getenv("OPENWEATHERMAP_API_KEY")

print("\n1. Environment Variables Check:")
print(f"   OpenAI Key: {'✓ Found' if openai_key else '✗ Missing'}")
print(f"   Weather Key: {'✓ Found' if weather_key else '✗ Missing'}")

if not openai_key:
    print("\n❌ ERROR: OPENAI_API_KEY not found in .env file")
    exit(1)

if not weather_key:
    print("\n❌ ERROR: OPENWEATHERMAP_API_KEY not found in .env file")
    exit(1)

# Test 2: Test OpenAI API
print("\n2. Testing OpenAI API...")
try:
    from openai import OpenAI
    
    client = OpenAI(api_key=openai_key)
    
    # Make a simple API call
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "user", "content": "Say 'API is working!' in one sentence."}
        ],
        max_tokens=50
    )
    
    print(f"   ✓ OpenAI API Response: {response.choices[0].message.content}")
    print(f"   ✓ Model: {response.model}")
    print(f"   ✓ Tokens Used: {response.usage.total_tokens}")
    
except Exception as e:
    print(f"   ✗ OpenAI API Error: {str(e)}")
    print("\n   Common issues:")
    print("   - Quota exceeded (need to add credits)")
    print("   - Invalid API key")
    print("   - Network connection issue")

# Test 3: Test OpenWeatherMap API
print("\n3. Testing OpenWeatherMap API...")
try:
    import requests
    
    url = "https://api.openweathermap.org/data/2.5/weather"
    params = {
        "q": "London",
        "appid": weather_key,
        "units": "metric"
    }
    
    response = requests.get(url, params=params, timeout=10)
    response.raise_for_status()
    data = response.json()
    
    print(f"   ✓ Weather API Response: {data['name']}, {data['sys']['country']}")
    print(f"   ✓ Temperature: {data['main']['temp']}°C")
    print(f"   ✓ Weather: {data['weather'][0]['description']}")
    
except Exception as e:
    print(f"   ✗ Weather API Error: {str(e)}")
    print("\n   Common issues:")
    print("   - Invalid API key")
    print("   - Network connection issue")

# Test 4: Test Sentence Transformers
print("\n4. Testing Sentence Transformers (Embeddings)...")
try:
    from sentence_transformers import SentenceTransformer
    
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    embedding = model.encode("Test sentence")
    
    print(f"   ✓ Embedding Model Loaded")
    print(f"   ✓ Embedding Dimension: {len(embedding)}")
    
except Exception as e:
    print(f"   ✗ Embedding Error: {str(e)}")

# Test 5: Test Qdrant In-Memory
print("\n5. Testing Qdrant In-Memory Database...")
try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams
    
    client = QdrantClient(location=":memory:")
    
    # Create test collection
    client.create_collection(
        collection_name="test_collection",
        vectors_config=VectorParams(size=384, distance=Distance.COSINE)
    )
    
    print(f"   ✓ Qdrant In-Memory Client Created")
    print(f"   ✓ Test Collection Created")
    
    # Clean up
    client.delete_collection("test_collection")
    print(f"   ✓ Test Collection Deleted")
    
except Exception as e:
    print(f"   ✗ Qdrant Error: {str(e)}")

print("\n" + "=" * 60)
print("TEST COMPLETE")
print("=" * 60)
