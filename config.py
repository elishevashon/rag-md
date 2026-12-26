"""Settings and models shared by all the files."""
import os

from dotenv import load_dotenv
from llama_index.embeddings.cohere import CohereEmbedding
from llama_index.llms.cohere import Cohere

load_dotenv()

# Which folder belongs to which coding tool
FOLDERS = {"kiro": "kiro-steering", "cursor": "cursor-rules"}
INDEX_NAME = "rag-md"
NAMESPACE = "agent-docs"
DATA_FILE = "extracted_data.json"
EMBED_MODEL = "embed-multilingual-v3.0"  # works with Hebrew and English


def get_llm():
    return Cohere(api_key=os.environ["COHERE_API_KEY"], model="command-a-03-2025", temperature=0)


def get_embed_model(input_type):
    """input_type is "search_document" when indexing, "search_query" when asking."""
    return CohereEmbedding(
        api_key=os.environ["COHERE_API_KEY"], model_name=EMBED_MODEL, input_type=input_type
    )