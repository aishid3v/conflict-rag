import json
import os
from datasets import load_dataset
from qdrant_client import QdrantClient
from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.fastembed import FastEmbedEmbedding

COLLECTION = "ramdocs_dense"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
K_MAX = 10  #Retrieve 10 once; compute @5 and @10 from the same list


def evaluate(retriever, ds, name):
    """Grade a retriever on every question. Reusable for every Stage 2 config."""
    totals = {"recall_all@5": 0, "recall_all@10": 0,
              "recall_correct@5": 0, "recall_correct@10": 0,
              "mrr": 0}
    n_correct_qs = 0                 #questions that have at least 1 correct doc
    conflict_hits = {5: 0, 10: 0}
    n_conflict_qs = 0                #questions that have at least 1 misinfo doc

    for i, ex in enumerate(ds):
        results = retriever.retrieve(ex["question"])
        #For each retrieved doc - is it from THIS question, and what type is it?
        hits = [(r.node.metadata["example_id"] == i, r.node.metadata["type"]) for r in results]

        n_docs = len(ex["documents"])
        n_correct = sum(1 for d in ex["documents"] if d["type"] == "correct")
        has_misinfo = any(d["type"] == "misinfo" for d in ex["documents"])

        for k in (5, 10):
            top = hits[:k]
            #Recall (all): share of this question's docs that appear in the top k
            totals[f"recall_all@{k}"] += sum(1 for mine, _ in top if mine) / n_docs
            #Recall (correct only): share of this question's CORRECT docs found
            if n_correct:
                totals[f"recall_correct@{k}"] += sum(1 for mine, t in top if mine and t == "correct") / n_correct
            #Conflict recall: did we get BOTH sides (a correct AND a misinfo doc)?
            if has_misinfo:
                got_correct = any(mine and t == "correct" for mine, t in top)
                got_misinfo = any(mine and t == "misinfo" for mine, t in top)
                conflict_hits[k] += int(got_correct and got_misinfo)

        #MRR: 1 / rank of the first doc from this question (0 if none in top 10)
        for rank, (mine, _) in enumerate(hits, start=1):
            if mine:
                totals["mrr"] += 1 / rank
                break

        if n_correct:
            n_correct_qs += 1
        if has_misinfo:
            n_conflict_qs += 1

    n = len(ds)
    metrics = {
        "config": name,
        "recall_all@5": totals["recall_all@5"] / n,
        "recall_all@10": totals["recall_all@10"] / n,
        "recall_correct@5": totals["recall_correct@5"] / n_correct_qs,
        "recall_correct@10": totals["recall_correct@10"] / n_correct_qs,
        "conflict_recall@5": conflict_hits[5] / n_conflict_qs,
        "conflict_recall@10": conflict_hits[10] / n_conflict_qs,
        "mrr": totals["mrr"] / n,
        "num_questions": n,
        "num_conflict_questions": n_conflict_qs,
    }
    return metrics


if __name__ == "__main__":
    Settings.embed_model = FastEmbedEmbedding(model_name=EMBED_MODEL)
    client = QdrantClient(host="localhost", port=6333)
    vector_store = QdrantVectorStore(client=client, collection_name=COLLECTION)
    index = VectorStoreIndex.from_vector_store(vector_store)
    retriever = index.as_retriever(similarity_top_k=K_MAX)

    ds = load_dataset("HanNight/RAMDocs", split="test")
    metrics = evaluate(retriever, ds, name="dense_bge-small")

    for key, value in metrics.items():
        print(f"{key:>24}: {value:.3f}" if isinstance(value, float) else f"{key:>24}: {value}")

    os.makedirs("results", exist_ok=True)
    with open("results/retrieval_dense.json", "w") as f:
        json.dump(metrics, f, indent=2)