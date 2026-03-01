# Enter custom tools


def get_temperature(city: str) -> str:
    """Get the current temperature in a given city."""
    if city.lower() == "seoul":
        return "2"
    if city.lower() == "kathmandu":
        return "20"
    return "50"


weather_tool_schema = {
    "type": "function",
    "function": {
        "name": "get_temperature",
        "description": "Get the current temperature in a given city.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "The city to get the temperature for.",
                }
            },
            "required": ["city"],
        },
    },
}
