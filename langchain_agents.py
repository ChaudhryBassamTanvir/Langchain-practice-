from langchain.agents import initialize_agent, AgentType
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.tools import tool

import os
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

@tool
def get_weather_tool(city:str)->str:
    """Get the weather of a city"""
    print("get_weather_tool input_data", city)
    return f"the weather in the {city} is clear and around 25 C"




@tool
def add_num (input_data:str)->str:
    """Addition of two numbers"""
    print("add_number_tool input_data", input_data)
    try:
        # Extract all numbers from the input text
       numbers=input_data.split(",")
    except Exception as e:
        num1, num2 = int(numbers[0]), int(numbers[1])
        result= num1+num2
        return f"The sum of {num1} and {num2} is {result}"


agent= initialize_agent(
    tools=[add_num,get_weather_tool],
    agent= AgentType.ZERO_SHOT_REACT_DESCRIPTION,
    llm=llm,
    verbose=True, #output to show on , as what agent will do
    max_iteration=2,
)


# agent.run("2,3")
agent.run("what is capital of UK")
agent.run("what is the temperature of Faisalabad")
# agent.run("first number is 10 and other number is 5 minus the second number from first")