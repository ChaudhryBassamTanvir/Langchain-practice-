from langchain_community.document_loaders import WebBaseLoader
from langchain.agents import initialize_agent, AgentExecutor, create_tool_calling_agent
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.tools.retriever import create_retriever_tool
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain import hub
from dotenv import load_dotenv
from langchain_community.embeddings import HuggingFaceEmbeddings
import os

# Load environment variables
load_dotenv()

# LLM: Gemini 1.5 Flash (still free quota for chat)
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0
)

# Loader: Load website docs
loader = WebBaseLoader("https://www.techloset.com/")
docs = loader.load()

# Split docs into chunks
documents = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
).split_documents(docs)

# Embeddings: HuggingFace (FREE, no billing)
embedding = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

# Vector store: FAISS
vector = FAISS.from_documents(documents, embedding)

# Create retriever
retriever = vector.as_retriever()
retriever_tool = create_retriever_tool(
    retriever,
    "techloset_search",
    "Search for information about Techloset. For any question about Techloset you can use this tool"
)

# Define tools
tools = [retriever_tool]

# Pull default agent prompt
prompt = hub.pull("hwchase17/openai-functions-agent")

# Create agent
agent = create_tool_calling_agent(llm, tools, prompt)

# Agent executor
agent_executor = AgentExecutor(
    agent=agent,
    tools=tools,
    verbose=True
)

# Enable chat history
message_history = ChatMessageHistory()
agent_with_chat_history = RunnableWithMessageHistory(
    agent_executor,
    lambda session_id: message_history,
    input_messages_key="input",
    history_messages_key="chat_history"
)

# Interactive loop
while True:
    query = input("How can I help you today? ")
    if query.lower() in ["exit", "quit"]:
        print("Goodbye 👋")
        break
    response = agent_with_chat_history.invoke(
        {"input": query},
        config={"configurable": {"session_id": "test123"}}
    )
    print("Answer:", response["output"])
