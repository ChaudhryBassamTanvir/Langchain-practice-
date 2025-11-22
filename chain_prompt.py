from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
from langchain.prompts import PromptTemplate
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",   # or gemini-1.5-pro
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

prompt = PromptTemplate(template="What is the capital of England? Write a story in which two friends are going to London for their living, use these characters {characters} ",inputVariables={"characters"})

#              chain operator
chain = prompt | llm

while True:
    input_text=input("Enter the message: ")

    response = llm.invoke(input_text)
    print(response)
 