from datasets import load_dataset
from qdrant_client import QdrantClient
from llama_index.core import VectorStoreIndex, StorageContext, Settings
from llama_index.core.schema import TextNode
from llama_index.vector_stores.qdrant import QdrantVectorStore
from llama_index.embeddings.fastembed import FastEmbedEmbedding

COLLECTION = "ramdocs_dense" #Qdrant table name
EMBED_MODEL = "BAAI/bge-small-en-v1.5"

#Labels the system shouldn't see (we use for grading)
HIDDEN = ["example_id", "doc_idx", "type", "answer"]

#Load dataset
ds = load_dataset("HanNight/RAMDocs", split="test")

#Turn every doc for each question/example into one node
#and puts into list of nodes

nodes = []
for example_id, example in enumerate(ds):
    for doc_index, doc in enumerate(example["documents"]):
        nodes.append(TextNode(
            text=doc["text"],
            metadata={
                "example_id": example_id,
                "doc_index": doc_index,
                "type": doc["type"],
                "answer": doc["answer"],
            },
            excluded_embed_metadata_keys=HIDDEN,
            excluded_llm_metadata_keys=HIDDEN,
        ))
print("Nodes: ", len(nodes))

#Checks length of each doc
word_counts = [len(node.text.split()) for node in nodes]
print("Avg words: ", sum(word_counts) / len(word_counts))
print("Max words: ", max(word_counts))

#Set embedding model
Settings.embed_model = FastEmbedEmbedding(model_name=EMBED_MODEL)

#Connect to Qdrant ; each run is a fresh start
client = QdrantClient(host="localhost", port=6333)
if client.collection_exists(COLLECTION):
    client.delete_collection(COLLECTION)

vector_store = QdrantVectorStore(client=client, collection_name=COLLECTION)
storage_context = StorageContext.from_defaults(vector_store=vector_store)

#Embed every node (doc) & store it (and metadata) in Qdrant
index = VectorStoreIndex(nodes, storage_context=storage_context, show_progress=True)
print("Stored in Qdrant collection: ", COLLECTION)

#Test retriever with question 0
retriever = index.as_retriever(similarity_top_k=5)
question = ds[0]["question"]
print("\nQuestion: ", question)

#(Turns question into vector, asks Qdrant for 5 most related doc vectors)
for r in retriever.retrieve(question):
    metadata = r.node.metadata
    print(f"score={r.score:.3f} | from question {metadata['example_id']} | type={metadata['type']}")
    print(" ", r.node.text[:100], "...")