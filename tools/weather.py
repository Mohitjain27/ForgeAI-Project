"""Weather tool using Open-Meteo keyless API with graceful failure handling."""
from typing import Any, Dict
import httpx
from tools.base import BaseTool
from utils.logging_setup import logger

# Approximate coordinate presets for major locations
LOCATION_COORDS = {
    "london": (51.5074, -0.1278),
    "new york": (40.7128, -74.0060),
    "san francisco": (37.7749, -122.4194),
    "tokyo": (35.6762, 139.6503),
    "paris": (48.8566, 2.3522),
    "singapore": (1.3521, 103.8198),
    "mumbai": (19.0760, 72.8777),
}

class WeatherTool(BaseTool):
    name = "weather"
    description = "Retrieves current weather conditions using keyless Open-Meteo API."
    input_schema = {
        "type": "object",
        "properties": {
            "location": {"type": "string", "description": "City or location name, e.g. 'London', 'Tokyo'"}
        },
        "required": ["location"],
    }
    output_schema = {
        "type": "object",
        "properties": {
            "location": {"type": "string"},
            "temperature_c": {"type": ["number", "null"]},
            "windspeed_kmh": {"type": ["number", "null"]},
            "weathercode": {"type": ["integer", "null"]},
            "error": {"type": ["string", "null"]}
        }
    }
    use_when = "Check current weather, temperature, forecasts, or meteorological conditions for travel or planning."
    keywords = ["weather", "temperature", "forecast", "climate", "rain", "wind", "snow"]

    def __init__(self, timeout: float = 5.0):
        self.timeout = timeout

    def execute(self, location: str = "London", **kwargs: Any) -> Dict[str, Any]:
        loc_clean = location.strip().lower()
        coords = LOCATION_COORDS.get(loc_clean, (51.5074, -0.1278))

        url = (
            f"https://api.open-meteo.com/v1/forecast"
            f"?latitude={coords[0]}&longitude={coords[1]}&current_weather=true"
        )
        try:
            with httpx.Client(timeout=self.timeout) as client:
                res = client.get(url)
                res.raise_for_status()
                data = res.json()
                current = data.get("current_weather", {})
                return {
                    "location": location,
                    "temperature_c": current.get("temperature"),
                    "windspeed_kmh": current.get("windspeed"),
                    "weathercode": current.get("weathercode"),
                    "error": None,
                }
        except httpx.TimeoutException:
            logger.warning(f"[WARNING] Weather API timed out for '{location}'")
            return {
                "location": location,
                "temperature_c": None,
                "windspeed_kmh": None,
                "weathercode": None,
                "error": f"Weather service timed out for '{location}'",
            }
        except Exception as e:
            logger.warning(f"[WARNING] Weather API failed for '{location}': {e}")
            return {
                "location": location,
                "temperature_c": None,
                "windspeed_kmh": None,
                "weathercode": None,
                "error": f"Weather service unavailable: {str(e)}",
            }

