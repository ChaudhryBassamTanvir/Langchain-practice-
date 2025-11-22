from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",   # or gemini-1.5-pro
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

prompt = "What is the capital of England?"
response = llm.invoke(prompt)
print(response.content)
