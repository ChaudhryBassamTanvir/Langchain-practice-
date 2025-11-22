from langchain_community.document_loaders import WebBaseLoader
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_tavily import TavilySearch
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain import hub
from dotenv import load_dotenv
import os

load_dotenv()

# LLM (chat model)
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",   # ✅ switched from 2.0 to 1.5 flash
    google_api_key=os.getenv("GOOGLE_API_KEY")
)

# Tavily Search
search = TavilySearch(api_key=os.getenv("TAVILY_API_KEY"))

# Load website docs
loader = WebBaseLoader("https://www.techloset.com/")
docs = loader.load()

# Split into chunks
documents = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200
).split_documents(docs)

# Embeddings (Google)
embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")

# Vectorstore
vector = FAISS.from_documents(documents, embeddings)

# Retriever tool
retriever = vector.as_retriever()
retriever_tool = create_retriever_tool(
    retriever,
    "techloset_search",
    "Search for information about Techloset. For any question about Techloset you can use this tool"
)

# Tools list
tools = [search, retriever_tool]

# Agent prompt
prompt = hub.pull("hwchase17/openai-functions-agent")

# Create agent
agent = create_tool_calling_agent(llm, tools, prompt)

# Agent executor
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# Memory
message_history = ChatMessageHistory()
agent_with_chat_history = RunnableWithMessageHistory(
    agent_executor,
    lambda session_id: message_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# Loop
while True:
    agent_with_chat_history.invoke(
        {"input": input("How can I help you today? ")},
        config={"configurable": {"session_id": "test123"}}
    )
