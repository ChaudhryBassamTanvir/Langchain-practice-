from langchain.memory import ConversationBufferMemory,ConversationSummaryMemory, ConversationSummaryMemory
from langchain.chains import ConversationChain
from langchain_google_genai import ChatGoogleGenerativeAI

from dotenv import load_dotenv
import os

load_dotenv()
llm=ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY")
)
#here inside we can give k, which means how much history it stores
# memory = ConversationBufferMemory(k=10)
memory = ConversationSummaryMemory(llm=llm) # there is also one more parameter in it name max_token_limit=1000 its means you'll keep the summary at 1000 tokens to save memort best method 
chain = ConversationChain(llm=llm, memory=memory)

while True:
    user_input= input("You: ")
    if user_input=="exit":
        break
    response= chain.invoke(user_input)
    print("LLM ", response)