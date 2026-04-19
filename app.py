from fastapi import FastAPI, Query, HTTPException
from pydantic import BaseModel
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import AzureOpenAIEmbeddings, AzureChatOpenAI
from langchain.chains import RetrievalQA
from dotenv import load_dotenv
import os

load_dotenv()

AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_KEY = os.getenv("AZURE_OPENAI_KEY")
DEPLOYMENT_NAME = os.getenv("DEPLOYMENT_NAME")

# Load and split documents
loader = TextLoader("data.txt")
documents = loader.load()
splitter = CharacterTextSplitter(chunk_size=500, chunk_overlap=50)
docs = splitter.split_documents(documents)

# Create embeddings and vector store
embeddings = AzureOpenAIEmbeddings(
    azure_deployment="text-embedding-ada-002",
    azure_endpoint=AZURE_ENDPOINT,
    api_key=AZURE_KEY,
    api_version="2024-12-01-preview"
)

vectorstore = FAISS.from_documents(docs, embeddings)

# Create LLM
llm = AzureChatOpenAI(
    azure_deployment=DEPLOYMENT_NAME,
    azure_endpoint=AZURE_ENDPOINT,
    api_key=AZURE_KEY,
    api_version="2024-12-01-preview",
    temperature=0.7
)

# Create RAG chain
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=vectorstore.as_retriever()
)

app = FastAPI(title="AI Chatbot with RAG")

class ChatResponse(BaseModel):
    query: str
    response: str

@app.get("/")
def home():
    return {"message": "AI Chatbot with RAG is running 🚀"}

@app.get("/chat", response_model=ChatResponse)
def chat(query: str = Query(..., min_length=1, max_length=1000)):
    try:
        result = qa_chain.invoke({"query": query})
        return ChatResponse(query=query, response=result["result"])
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


