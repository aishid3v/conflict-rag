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

### End to end

100 random questions (seed 0), graded by an LLM judge. An answer only counts as correct if it includes every right answer and doesn't present a wrong one as true. All three versions use the same retriever, so the only difference is the agent logic.

| Version | Accuracy | Accuracy when misinfo was retrieved (37 q) | Accuracy otherwise (63 q) | Conflicts caught | False alarms |
| --- | --- | --- | --- | --- | --- |
| plain (retrieve + answer) | 0.28 | 0.27 | 0.29 | - | - |
| detect (+ claims and conflict detection) | 0.21 | 0.05 | 0.30 | 0.54 | 0.30 |
| full (+ resolution) | 0.17 | 0.11 | 0.21 | 0.57 | 0.35 |

For context, the RAMDocs paper reports 32.6 for Llama-3.3-70B, so plain RAG at 28% is about where I'd expect.

## Why the agent did worse

I looked at the questions where plain RAG was right and the full agent was wrong (18 of them, vs. 7 the other way around). Most of the failures were the same problem: **the agent treated ambiguous questions as conflicts.** For "When was the Kansas City Southern Depot built?" there are actually three different depots, built in 1914, 1923 and 1929. The agent grouped them as one building, decided the dates conflicted, kept 1929 and threw out the other two correct answers. The same thing happened with two towns called Pinehurst in Texas, three movies called *The Girl on the Train*, and two albums called *Big Fun*.

A couple of other things showed up:

- Since the final answer only sees the extracted claims, a mistake early on can't be fixed later. On one question the extraction step lost everything and the agent answered "insufficient evidence," while plain RAG answered correctly from the raw documents.
- The judge isn't perfect. It marked one correct answer wrong, and one of the dataset's "wrong" answers is arguably true. So the real gap is probably a bit smaller than the table shows.

Resolution did help when there was real misinformation (0.05 to 0.11 compared to detect), but the false alarms on normal questions cost more than that gained.

Some smaller things I noticed along the way:

- At first the agent flagged different census years as conflicts. Adding a `qualifier` field to the claims fixed that.
- I wondered if the model just trusts whichever document comes first, so I reversed the order on one question. The answer didn't change, but one question isn't really enough to say either way.
- Claim extraction isn't fully consistent between runs, even at temperature 0.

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
