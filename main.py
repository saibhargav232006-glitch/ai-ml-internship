from fastapi import FastAPI
from pydantic import BaseModel
import os
from groq import Groq
from dotenv import load_dotenv
from chromadb.utils import embedding_functions
import chromadb
import logging
os.environ["HF_HUB_OFFLINE"] = "1"
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

app = FastAPI()

from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)
# Load vector DB
with open("knowledge.txt", "r") as f:
    text = f.read()
chunks = [line.strip() for line in text.split("\n") if line.strip()]

chroma_client = chromadb.Client()
embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
collection = chroma_client.create_collection(name="knowledge_base", embedding_function=embedding_fn)
collection.add(documents=chunks, ids=[f"chunk_{i}" for i in range(len(chunks))])

class Query(BaseModel):
    question: str

@app.get("/")
def home():
    return {"msg": "Movie Recommender API running"}

@app.post("/ask")
def ask(q: Query):
    try:
        if not q.question.strip():
            return {"answer": "Please ask a question!"}
        logger.info(f"Question received: {q.question}")
        results = collection.query(query_texts=[q.question], n_results=3)
        context = "\n".join(results['documents'][0])
        prompt = f"""Use only the following information to answer.
If answer not found, say 'I don't have that information.'

Information:
{context}

Question: {q.question}
Answer:"""
        response = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=200
        )
        return {"answer": response.choices[0].message.content}
    except Exception as e:
        return {"error": str(e)}