from langchain.agents import create_agent
from langchain_core.tools import tool
from langsmith import Client

from llm import GroqLLM
from shared_tools import web_search_tool, get_weather_update
from digital_twin import DigitalTwin

# Initialize Digital Twin RAG
digital_twin = DigitalTwin()

@tool
def digital_twin_search_tool(query: str) -> str:
    """
    Useful for answering questions about the Agent's personal information,
    hobbies, interests, education, favorite movies, foods, places,
    temples, personality, career goals, and any information stored
    in their profile database.
    """
    return digital_twin.chat(query)


class AIAgent:

    def __init__(self):
        tools = [
            web_search_tool,
            get_weather_update,
            digital_twin_search_tool
        ]

        client = Client()
        prompt = client.pull_prompt(
            "hwchase17/react",
            dangerously_pull_public_prompt=True
        )

        groq_llm = GroqLLM()
        llm = groq_llm.get_llm()

        self.react_agent = create_agent(
            model=llm,
            tools=tools,
            system_prompt=prompt.template
        )

    def run_agent(self, query: str):
        response = self.react_agent.invoke(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": query
                    }
                ]
            }
        )
        return response["messages"][-1].content
