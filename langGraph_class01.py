from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_google_genai import ChatGoogleGenerativeAI
import os 

# Load environment variables
load_dotenv()

# LLM: Gemini 1.5 Flash (still free quota for chat)
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0
)



tavily_search = TavilySearchResults(max_results=3)
search_docs= tavily_search.invoke("What is langGraph")