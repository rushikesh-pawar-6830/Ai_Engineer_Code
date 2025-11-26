"""
Unit tests for Weather Agent.
"""
import pytest
from unittest.mock import patch, MagicMock
from src.agents.weather_agent import WeatherAgent, get_weather_agent


@pytest.fixture
def weather_agent():
    """Create a WeatherAgent instance for testing."""
    return WeatherAgent()


def test_weather_agent_initialization(weather_agent):
    """Test WeatherAgent initialization."""
    assert weather_agent is not None
    assert weather_agent.api_url is not None


def test_get_weather_agent_singleton():
    """Test singleton pattern for get_weather_agent."""
    agent1 = get_weather_agent()
    agent2 = get_weather_agent()
    assert agent1 is agent2


@patch('src.agents.weather_agent.requests.get')
def test_fetch_weather_success(mock_get, weather_agent):
    """Test successful weather data fetch."""
    # Mock API response
    mock_response = MagicMock()
    mock_response.json.return_value = {
        "name": "London",
        "sys": {"country": "GB"},
        "main": {
            "temp": 15.5,
            "feels_like": 14.2,
            "temp_min": 13.0,
            "temp_max": 17.0,
            "humidity": 72,
            "pressure": 1013
        },
        "weather": [{"main": "Clouds", "description": "overcast clouds"}],
        "wind": {"speed": 5.2},
        "clouds": {"all": 90}
    }
    mock_response.raise_for_status = MagicMock()
    mock_get.return_value = mock_response
    
    # Test fetch
    result = weather_agent.fetch_weather("London")
    
    assert result["success"] is True
    assert result["city"] == "London"
    assert result["country"] == "GB"
    assert result["temperature"] == 15.5
    assert result["weather"] == "Clouds"


@patch('src.agents.weather_agent.requests.get')
def test_fetch_weather_api_error(mock_get, weather_agent):
    """Test weather fetch with API error."""
    mock_get.side_effect = Exception("API Error")
    
    result = weather_agent.fetch_weather("InvalidCity")
    
    assert result["success"] is False
    assert "error" in result


def test_format_weather_response_success(weather_agent):
    """Test formatting successful weather response."""
    weather_data = {
        "success": True,
        "city": "London",
        "country": "GB",
        "temperature": 15.5,
        "feels_like": 14.2,
        "temp_min": 13.0,
        "temp_max": 17.0,
        "humidity": 72,
        "pressure": 1013,
        "weather": "Clouds",
        "description": "overcast clouds",
        "wind_speed": 5.2
    }
    
    response = weather_agent.format_weather_response(weather_data)
    
    assert "London" in response
    assert "15.5°C" in response
    assert "Clouds" in response


def test_format_weather_response_error(weather_agent):
    """Test formatting error weather response."""
    weather_data = {
        "success": False,
        "error": "City not found"
    }
    
    response = weather_agent.format_weather_response(weather_data)
    
    assert "Error" in response
    assert "City not found" in response


def test_parse_weather_data(weather_agent):
    """Test parsing raw weather API data."""
    raw_data = {
        "name": "Paris",
        "sys": {"country": "FR"},
        "main": {"temp": 20.0, "feels_like": 19.0, "temp_min": 18.0, "temp_max": 22.0, "humidity": 65, "pressure": 1015},
        "weather": [{"main": "Clear", "description": "clear sky"}],
        "wind": {"speed": 3.5},
        "clouds": {"all": 10}
    }
    
    parsed = weather_agent._parse_weather_data(raw_data)
    
    assert parsed["success"] is True
    assert parsed["city"] == "Paris"
    assert parsed["temperature"] == 20.0
