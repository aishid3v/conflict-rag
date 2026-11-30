import json
import os
import time
from datasets import load_dataset
from qdrant_client import QdrantClient
from llama_index.core import VectorStoreIndex, Settings
from llama_index.core.postprocessor import SentenceTransformerRerank
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from eval_retrieval import evaluate

COLLECTION = "ramdocs_hybrid"                       # reuse what hybrid.py built
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL = "Qdrant/bm25"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"  # small + fast; try "BAAI/bge-reranker-base" later
CANDIDATES = 30   # retrieve wide
FINAL_K = 10      # keep the best after reranking


class RerankRetriever:
    """Wraps a retriever: get CANDIDATES docs, rerank, return the top FINAL_K.
    Has a .retrieve() method, so evaluate() can use it like any retriever."""

    def __init__(self, base_retriever, reranker):
        self.base = base_retriever
        self.reranker = reranker
        self.seconds = 0.0  # total time spent, to report speed

    def retrieve(self, question):
        start = time.time()
        candidates = self.base.retrieve(question)
        reranked = self.reranker.postprocess_nodes(candidates, query_str=question)
        self.seconds += time.time() - start
        return reranked


Settings.embed_model = FastEmbedEmbedding(model_name=EMBED_MODEL)

# 1. Reconnect to the existing hybrid collection (no re-embedding)
client = QdrantClient(host="localhost", port=6333)
vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION,
    enable_hybrid=True,
    fastembed_sparse_model=SPARSE_MODEL,
)
index = VectorStoreIndex.from_vector_store(vector_store)

# 2. Hybrid retriever that returns a WIDE shortlist
base = index.as_retriever(
    vector_store_query_mode="hybrid",
    similarity_top_k=CANDIDATES,
    sparse_top_k=CANDIDATES,
    hybrid_top_k=CANDIDATES,
)

# 3. Cross-encoder that rescores (question, document) pairs and keeps the top FINAL_K
reranker = SentenceTransformerRerank(model=RERANK_MODEL, top_n=FINAL_K)
retriever = RerankRetriever(base, reranker)

# 4. Grade with the same evaluate() as before
ds = load_dataset("HanNight/RAMDocs", split="test")
metrics = evaluate(retriever, ds, name=f"hybrid+rerank_{RERANK_MODEL.split('/')[-1]}")
metrics["ms_per_query"] = 1000 * retriever.seconds / len(ds)

for key, value in metrics.items():
    print(f"{key:>24}: {value:.3f}" if isinstance(value, float) else f"{key:>24}: {value}")

os.makedirs("results", exist_ok=True)
with open("results/retrieval_hybrid_rerank.json", "w") as f:
    json.dump(metrics, f, indent=2)