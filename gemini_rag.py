from langchain_community.document_loaders import TextLoader
from langchain.indexes import VectorstoreIndexCreator
from langchain.text_splitter import CharacterTextSplitter
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
import os

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",   # or gemini-1.5-pro
    google_api_key=os.getenv("GOOGLE_API_KEY")
)


#load

try:
    loader = TextLoader("data.txt")
except Exception as e:
    print("Error while loading file=", e)

#Create Embedding

embedding= GoogleGenerativeAIEmbeddings(model="models/embedding-001")



#chunk size to mangae token limits

text_splitter=CharacterTextSplitter(chunk_size=500,chunk_overlap=100)


#create index with specified embedding model and text splitter


index_creater= VectorstoreIndexCreator(

embedding=embedding,
text_splitter= text_splitter

)



index = index_creater.from_loaders([loader])

#Query 
response=index.query("What is the name of hotel?",llm=llm)



print(response)