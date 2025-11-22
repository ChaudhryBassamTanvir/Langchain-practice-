#                                   it keeps chat the chat word
from langchain_google_genai import ChatGoogleGenerativeAI

from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.schema import AIMessage, HumanMessage, SystemMessage

from dotenv import load_dotenv
load_dotenv()

import os

llm=ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

prompt_template= ChatPromptTemplate.from_messages(
   [
       SystemMessage(content="You are fruits assistent,you have to act like answer about fruits questions"),
        SystemMessage(content="Please don't reply to anything else just reply to fruits questions"),
        HumanMessage(content="What is the color of apple"),

   ]
)
# prompt = prompt_template.format()
# print("prompt",prompt)
while True:
    user_input=input("You: ")
    if user_input=="exit":
        break
    print(user_input)
    prompt_template.append(HumanMessage(content=user_input))
    prompt=prompt_template.format()
    print("Prompt: ", prompt)
    response = llm.invoke(prompt)
    print("LLM Response: ", response)
    prompt_template.append(AIMessage(content=response.content))