import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

import os
from dotenv import load_dotenv
import requests

from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun


load_dotenv()

# Tool to give out AI Agent capability to search through the internet
web_search_tool = DuckDuckGoSearchRun()

# Tool to get live weather update
@tool
def get_weather_update(city: str) -> str:
    """
    This tool fetches the current weather data for a given city
    """
    url = f'https://wttr.in/{city}?format=3'
    response = requests.get(url)
    if response.status_code == 200:
        return response.text.strip()
    else:
        return f"Error: Status code {response.status_code}"

if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    print("Program is running")
    response = web_search_tool.invoke("LA Olympics 2028")
    print(response)

    response = get_weather_update.invoke({"city": "Hyderabad"})
    print(response)

    