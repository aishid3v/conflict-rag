import json
import os
from datasets import load_dataset
from qdrant_client import QdrantClient
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.core.schema import TextNode
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from eval_retrieval import evaluate

COLLECTION = "ramdocs_hybrid"            #New collection; the dense one stays untouched
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   #Same dense model as before (fair comparison)
SPARSE_MODEL = "Qdrant/bm25"             #BM25 keyword vectors
HIDDEN = ["example_id", "doc_idx", "type", "answer"]
K = 10

ds = load_dataset("HanNight/RAMDocs", split="test")

#Nodes like in ingest.py
nodes = []
for ex_id, ex in enumerate(ds):
    for doc_idx, doc in enumerate(ex["documents"]):
        nodes.append(TextNode(
            text=doc["text"],
            metadata={"example_id": ex_id, "doc_idx": doc_idx,
                      "type": doc["type"], "answer": doc["answer"]},
            excluded_embed_metadata_keys=HIDDEN,
            excluded_llm_metadata_keys=HIDDEN,
        ))

Settings.embed_model = FastEmbedEmbedding(model_name=EMBED_MODEL)

#Fresh hybrid collection (hybrid must be switched on when the collection is created)
client = QdrantClient(host="localhost", port=6333)
if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)

vector_store = QdrantVectorStore(
    client=client,
    collection_name=COLLECTION,
    enable_hybrid=True,                 #Store a dense AND sparse vector per doc
    fastembed_sparse_model=SPARSE_MODEL,
)
storage_context = StorageContext.from_defaults(vector_store=vector_store)
index = VectorStoreIndex(nodes, storage_context=storage_context, show_progress=True)

#Hybrid retriever: get 10 from dense, 10 from BM25, merge, keep the best 10
retriever = index.as_retriever(
    vector_store_query_mode="hybrid",
    similarity_top_k=K,   # dense candidates
    sparse_top_k=K,       # BM25 candidates
    hybrid_top_k=K,       # final results after merging
)

#Grade it like the dense baseline
metrics = evaluate(retriever, ds, name="hybrid_bge-small+bm25")
for key, value in metrics.items():
    print(f"{key:>24}: {value:.3f}" if isinstance(value, float) else f"{key:>24}: {value}")

os.makedirs("results", exist_ok=True)
with open("results/retrieval_hybrid.json", "w") as f:
    json.dump(metrics, f, indent=2)