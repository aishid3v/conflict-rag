from qdrant_client import QdrantClient
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.fastembed import FastEmbedEmbedding

COLLECTION = "ramdocs_hybrid"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def get_retriever(final_k=5, candidates=30):
    """Returns a function: question -> top final_k documents (hybrid search + rerank)."""
    Settings.embed_model = FastEmbedEmbedding(model_name=EMBED_MODEL)
    client = QdrantClient(host="localhost", port=6333)
    vector_store = QdrantVectorStore(
        client=client,
        collection_name=COLLECTION,
        enable_hybrid=True,
        fastembed_sparse_model=SPARSE_MODEL,
    )
    index = VectorStoreIndex.from_vector_store(vector_store)
    base = index.as_retriever(
        vector_store_query_mode="hybrid",
        similarity_top_k=candidates,
        sparse_top_k=candidates,
        hybrid_top_k=candidates,
    )
    reranker = SentenceTransformerRerank(model=RERANK_MODEL, top_n=final_k)

    def retrieve(question):
        return reranker.postprocess_nodes(base.retrieve(question), query_str=question)

    return retrieve