import os
from groq import Groq

from dotenv import load_dotenv
import chromadb
from chromadb.utils import embedding_functions

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))

# Step 1 - Load the document
print("Loading document...")
with open("knowledge.txt", "r") as f:
    text = f.read()

# Step 2 - Split into chunks
chunks = [line.strip() for line in text.split("\n") if line.strip()]
print(f"Created {len(chunks)} chunks")

# Step 3 & 4 - Create embeddings and store in ChromaDB
print("Creating vector database...")
chroma_client = chromadb.Client()

embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
    model_name="all-MiniLM-L6-v2"
)

collection = chroma_client.create_collection(
    name="knowledge_base",
    embedding_function=embedding_fn
)

collection.add(
    documents=chunks,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)

print("Vector database ready!")
print()

def ask_rag(question):
    # Step 5 - Retrieve relevant chunks
    results = collection.query(
        query_texts=[question],
        n_results=3
    )

    relevant_chunks = results['documents'][0]
    context = "\n".join(relevant_chunks)

    # Step 6 - Generate answer using AI + context
    prompt = f"""Use only the following information to answer the question.
If the answer is not in the information, say 'I don't have that information.'

Information:
{context}

Question: {question}
Answer:"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=200
    )

    return response.choices[0].message.content

# Chat loop
print("=" * 45)
print("RAG CHATBOT - Answers from your document!")
print("Type quit to exit")
print("=" * 45)
print()

while True:
    question = input("You: ").strip()
    if question.lower() == "quit":
        break
    if not question:
        continue
    print("Bot:", ask_rag(question))
    print()