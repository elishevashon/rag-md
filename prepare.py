"""Stage 1: Loading -> Chunking -> Embedding -> VectorStoreIndex -> Pinecone."""
import os

from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.pinecone import PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from config import INDEX_NAME, NAMESPACE, get_embed_model
from loader import load_documents


def main():
    documents = load_documents()
    print("Number of documents:", len(documents))

    nodes = SentenceSplitter(chunk_size=500, chunk_overlap=50).get_nodes_from_documents(documents)
    print("Number of chunks:", len(nodes))
    for i, node in enumerate(nodes):
        node.id_ = f"{node.metadata['tool']}-{node.metadata['file_name']}-{i}"

    pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])
    if not pc.has_index(INDEX_NAME):
        pc.create_index(
            name=INDEX_NAME,
            dimension=1024,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
    index = pc.Index(INDEX_NAME)

    # Start clean, so chunks of deleted or shortened files don't stay behind
    if NAMESPACE in index.describe_index_stats().namespaces:
        index.delete(delete_all=True, namespace=NAMESPACE)

    store = PineconeVectorStore(pinecone_index=index, namespace=NAMESPACE)
    VectorStoreIndex(
        nodes,
        storage_context=StorageContext.from_defaults(vector_store=store),
        embed_model=get_embed_model("search_document"),
        show_progress=True,
    )
    print("Done! The chunks are saved in Pinecone.")


if __name__ == "__main__":
    main()