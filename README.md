# conflict-rag

I built a RAG agent that tries to determine when its sources disagree. Most RAG systems just pass whatever they retrieve to the LLM and hope for the best, so if one of the documents has the wrong fact, the model often repeats it. I wanted to see if an agent could pull out each document's claims, catch contradictions, and decide which source to trust.

I tested it on RAMDocs, a dataset of 500 questions where each question comes with a mix of correct documents, documents with a fact deliberately swapped out, and irrelevant ones.

Retrieval improvements worked well, but the conflict-detection agent ended up less accurate than plain RAG. I dug into why, and most of it comes down to the agent confusing "two things with the same name" with "two sources disagreeing." More on that below.

## Made with:

- Qdrant (running in Docker) as the vector database
- `bge-small-en-v1.5` embeddings through FastEmbed
- LlamaIndex for indexing and retrieval, with hybrid search (dense + BM25) and a cross-encoder reranker
- LangGraph for the agent, with Pydantic structured outputs for each step
- `gpt-4o-mini` for generation and for grading

## How it works

I put all 2,766 documents from every question into one Qdrant collection so the system actually has to search for the right ones. Each document keeps its label (correct / misinfo / noise) as metadata, but I excluded those fields from the embeddings and the prompts so the model can't see them. I only use them for scoring.

The agent is a LangGraph graph:

```
retrieve -> extract_claims -> detect_conflicts -> (resolve if there's a conflict) -> answer
```

- **retrieve** gets 30 candidates with hybrid search and reranks down to 5.
- **extract_claims** reads each document separately and fills in a small form: is it relevant, who/what is it about, what answer does it give, and any qualifier like a census year. These run in parallel.
- **detect_conflicts** groups the claims by entity. I let the LLM do the grouping since entity names are messy ("General Bryan" vs. "Blackshear M. Bryan"), but the actual conflict decision is plain Python: same entity + same qualifier + different answers = conflict.
- **resolve** only runs when there's a conflict (a conditional edge). The answer backed by more documents wins. If it's a tie, the LLM checks which document is more internally consistent, and if it can't tell, the answer gets marked as disputed.
- **answer** writes the final response from the grouped claims and cites document ids.

## Results

### Retrieval

Measured on all 500 questions, no LLM involved.

| Setup | recall@5 | recall@10 | correct-doc recall@5 | conflict recall@5 | MRR |
| --- | --- | --- | --- | --- | --- |
| Dense | 0.653 | 0.744 | 0.749 | 0.770 | 0.973 |
| Hybrid | 0.676 | 0.768 | 0.770 | 0.757 | 0.979 |
| Hybrid + rerank | 0.694 | 0.770 | 0.796 | 0.815 | 0.992 |

"Conflict recall" is a metric I added: out of the 243 questions that have misinformation, how often do the top 5 results include both a correct and a misinfo document? If the retriever only finds one side, there's no way for the agent to notice a conflict, so this felt like the number that mattered most for this project.

Hybrid search only helped by about 2 points, which surprised me. When I checked, only 63% of documents actually contain the name from their question (they're ~100-word chunks cut from web pages, often starting mid-sentence), so BM25 often has nothing to match on. The reranker made a bigger difference, especially on conflict recall (0.757 to 0.815), at about 100 ms per query on my laptop.

## Limitations

- The end-to-end eval is 100 questions with one model and one run.
- I haven't checked the LLM judge against my own grading yet.
- RAMDocs doesn't include page titles or source info, so credibility can only use corroboration and internal consistency.

## Next Steps

- Make entity grouping more cautious. If it's not clear two claims are about the same thing, keep them separate instead of calling it a conflict.
- Give the answer step the raw documents too, not just the claims.
- When a conflict can't be resolved, retrieve again with a better query instead of giving up.
- Add a final check that every sentence in the answer is supported by a document.
- Grade ~30 answers by hand to see how much I can trust the judge, then run all 500 questions.
- Compare against MADAM-RAG, the method from the RAMDocs paper.


| Script | What it does |
| --- | --- |
| `explore.py` | Look at the dataset |
| `ingest.py` | Build the dense Qdrant collection and run a test search |
| `eval_retrieval.py` | Retrieval metrics (also imported by the next two) |
| `hybrid.py` | Build the hybrid collection and evaluate it |
| `rerank.py` | Evaluate hybrid + reranker |
| `name_check.py` | Check how many documents contain their question's name |
| `rag.py` | My first naive RAG baseline |
| `retrieval.py` | The hybrid + rerank retriever the agent uses |
| `agent.py` | The LangGraph agent, run on a few example questions |
| `evaluate.py` | Compare plain / detect / full (`python evaluate.py 100`) |
| `analyze.py` | Show where the full agent lost to plain |
