"""
Weather Agent for fetching real-time weather data from OpenWeatherMap API.
"""
import requests
from typing import Dict, Any, Optional
from datetime import datetime

from src.config import Config


class WeatherAgent:
    """Handles weather data fetching and processing."""
    
    def __init__(self):
        """Initialize Weather Agent."""
        self.api_key = Config.OPENWEATHERMAP_API_KEY
        self.api_url = Config.WEATHER_API_URL
    
    def fetch_weather(self, city: str) -> Dict[str, Any]:
        """
        Fetch weather data for a given city.
        
        Args:
            city: Name of the city
            
        Returns:
            Dictionary containing weather data
        """
        if not self.api_key:
            raise ValueError("OpenWeatherMap API key not configured")
        
        params = {
            "q": city,
            "appid": self.api_key,
            "units": "metric"  # Use Celsius
        }
        
        try:
            response = requests.get(self.api_url, params=params, timeout=10)
            response.raise_for_status()
            data = response.json()
            
            return self._parse_weather_data(data)
        
        except requests.exceptions.RequestException as e:
            return {
                "error": f"Failed to fetch weather data: {str(e)}",
                "city": city,
                "success": False
            }
    
    def _parse_weather_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parse raw weather API response.
        
        Args:
            data: Raw API response
            
        Returns:
            Parsed weather information
        """
        try:
            weather_info = {
                "success": True,
                "city": data.get("name", "Unknown"),
                "country": data.get("sys", {}).get("country", "Unknown"),
                "temperature": data.get("main", {}).get("temp"),
                "feels_like": data.get("main", {}).get("feels_like"),
                "temp_min": data.get("main", {}).get("temp_min"),
                "temp_max": data.get("main", {}).get("temp_max"),
                "humidity": data.get("main", {}).get("humidity"),
                "pressure": data.get("main", {}).get("pressure"),
                "weather": data.get("weather", [{}])[0].get("main", "Unknown"),
                "description": data.get("weather", [{}])[0].get("description", "Unknown"),
                "wind_speed": data.get("wind", {}).get("speed"),
                "clouds": data.get("clouds", {}).get("all"),
                "timestamp": datetime.now().isoformat()
            }
            return weather_info
        
        except Exception as e:
            return {
                "error": f"Failed to parse weather data: {str(e)}",
                "success": False
            }
    
    def format_weather_response(self, weather_data: Dict[str, Any]) -> str:
        """
        Format weather data into a human-readable string.
        
        Args:
            weather_data: Parsed weather data
            
        Returns:
            Formatted weather string
        """
        if not weather_data.get("success"):
            return f"Error: {weather_data.get('error', 'Unknown error')}"
        
        response = f"""Weather in {weather_data['city']}, {weather_data['country']}:
- Temperature: {weather_data['temperature']}°C (feels like {weather_data['feels_like']}°C)
- Conditions: {weather_data['weather']} - {weather_data['description']}
- Humidity: {weather_data['humidity']}%
- Wind Speed: {weather_data['wind_speed']} m/s
- Pressure: {weather_data['pressure']} hPa
- Min/Max Temp: {weather_data['temp_min']}°C / {weather_data['temp_max']}°C"""
        
        return response
    
    def get_weather_summary(self, city: str) -> str:
        """
        Get formatted weather summary for a city.
        
        Args:
            city: Name of the city
            
        Returns:
            Formatted weather summary
        """
        weather_data = self.fetch_weather(city)
        return self.format_weather_response(weather_data)


def get_weather_agent() -> WeatherAgent:
    """Get WeatherAgent instance."""
    return WeatherAgent()
