#it is same as chain but it can do more than one task at a time 
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables import RunnableSequence
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.prompts import PromptTemplate
from langchain_core.tools import tool
from dotenv import load_dotenv
import os
load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)



prompt_template= PromptTemplate(
    input_variables=["input"],
    template="You are a tool caller: {input} \n"
)


@tool
def add_num (input_data:str)->str:
    """Addition of two numbers"""
    try:
        # Extract all numbers from the input text
        import re
        numbers = re.findall(r"\d+", input_data)
        if len(numbers) < 2:
            return f"Could not find two numbers in: {input_data}"
        num1, num2 = int(numbers[0]), int(numbers[1])
        result= num1 + num2
        return f"The sum of {num1} and {num2} is {result}"
    except Exception as e:
        return f"Error: {e}"
    

@tool
def multiply_num (input_data:str)->str:
    """Addition of two numbers"""
    try:
        # Extract all numbers from the input text
        import re
        numbers = re.findall(r"\d+", input_data)
        if len(numbers) < 2:
            return f"Could not find two numbers in: {input_data}"
        num1, num2 = int(numbers[0]), int(numbers[1])
        result= num1 * num2
        return f"The multiplication of {num1} and {num2} is {result}"
    except Exception as e:
        return f"Error: {e}"


chain= RunnableSequence(
    prompt_template,
    llm,
    RunnableLambda(lambda msg: str(msg)),  # <-- convert to string safely

    add_num,
      multiply_num
)

output = chain.invoke("Who is the president of UK and multiply two number are 5 and 6")   # <-- input must be in "5,1" format
output_sum = chain.invoke("Who is the president of UK and add two number are 5 and 6")   # <-- input must be in "5,1" format
print("ouput: " , output)
print("ouput: " , output_sum)
