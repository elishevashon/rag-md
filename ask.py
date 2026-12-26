import os

from dotenv import load_dotenv
from llama_index.core import VectorStoreIndex
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone

load_dotenv()

# The same model as in prepare.py, but now it embeds a question
embed_model = CohereEmbedding(
    api_key=os.environ["COHERE_API_KEY"],
    model_name="embed-multilingual-v3.0",
    input_type="search_query",
)

# Connect to the chunks already saved in Pinecone
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
vector_store = PineconeVectorStore(
    pinecone_index=pc.Index("rag-md"), namespace="agent-docs"
)
index = VectorStoreIndex.from_vector_store(vector_store, embed_model=embed_model)

# Retrieving: find the 3 chunks closest to the question
retriever = index.as_retriever(similarity_top_k=3)

question = input("Ask a question: ")
results = retriever.retrieve(question)

for result in results:
    print("\n--- Score:", round(result.score, 3), "| Tool:", result.metadata["tool"], "| File:", result.metadata["file_name"], "---")
    print(result.text[:300])