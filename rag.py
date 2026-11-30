import json
import os
from dotenv import load_dotenv
from datasets import load_dataset
from qdrant_client import QdrantClient
from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.fastembed import FastEmbedEmbedding
from llama_index.llms.openai import OpenAI

load_dotenv()

COLLECTION = "ramdocs_dense"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
LLM_MODEL = "gpt-4o-mini"
TOP_K = 5
NUM_QUESTIONS = 10

#Same embedding model as ingest, so questions land in the same vector space
Settings.embed_model = FastEmbedEmbedding(model_name=EMBED_MODEL)

#LLM with temp 0, so same answer every run (repeatable experiments)
llm = OpenAI(model=LLM_MODEL, temperature=0)

#Reconnect to the EXISTING Qdrant collection (no re-embedding)
client = QdrantClient(host="localhost", port=6333)
vector_store = QdrantVectorStore(client=client, collection_name=COLLECTION)
index = VectorStoreIndex.from_vector_store(vector_store)

#Query engine = retriever + LLM in one object
query_engine = index.as_query_engine(similarity_top_k=TOP_K, llm=llm)

ds = load_dataset("HanNight/RAMDocs", split="test")
os.makedirs("results", exist_ok=True)

results = []
for i in range(NUM_QUESTIONS):
    ex = ds[i]
    response = query_engine.query(ex["question"])
    answer = str(response)

    #What was retrieved (labels for me)
    retrieved = [
        {
            "example_id": s.node.metadata["example_id"],
            "type": s.node.metadata["type"],
            "score": round(s.score, 3),
        }
        for s in response.source_nodes
    ]

    #Rough grading - all gold answers mentioned, no wrong answers mentioned
    a = answer.lower()
    has_all_gold = all(g.lower() in a for g in ex["gold_answers"])
    has_wrong = any(w.lower() in a for w in ex["wrong_answers"])
    correct = has_all_gold and not has_wrong

    # Retrieval check: how many retrieved docs belong to this question?
    from_this_q = sum(1 for r in retrieved if r["example_id"] == i)

    print(f"\n[{i}] {ex['question']}")
    print("  Answer:", answer)
    print("  Gold:", ex["gold_answers"], "| Wrong:", ex["wrong_answers"])
    print(f"  Retrieved from this question: {from_this_q}/{len(ex['documents'])} | Correct: {correct}")

    results.append({
        "id": i,
        "question": ex["question"],
        "answer": answer,
        "gold_answers": ex["gold_answers"],
        "wrong_answers": ex["wrong_answers"],
        "retrieved": retrieved,
        "correct": correct,
    })

#Save everything so later stages can compare against this baseline
with open("results/stage1.jsonl", "w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")

score = sum(r["correct"] for r in results)
print(f"\nRough accuracy: {score}/{NUM_QUESTIONS}")