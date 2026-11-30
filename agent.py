import copy
import operator
from collections import defaultdict
from typing import Annotated, TypedDict
from dotenv import load_dotenv
from datasets import load_dataset
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from retrieval import get_retriever

load_dotenv()
search = get_retriever(final_k=5)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


class Claim(BaseModel):
    relevant: bool = Field(description="True if this document answers the question at all")
    entity: str = Field(description="Exactly who or what the document is about, specific enough to tell apart "
                                    "things with the same name (e.g. 'Broken Bow, Oklahoma', "
                                    "'Ryan Davis, Australian rules footballer'). 'unknown' if unclear.")
    answer: str = Field(description="The answer this document gives to the question, or 'none'")
    qualifier: str = Field(description="Context that limits when or where the answer holds, e.g. "
                                       "'2010 census', 'as of 2000', 'women's team'. '' if none.")
    quote: str = Field(description="A short exact quote from the document supporting the answer, or ''")


class Position(BaseModel):
    answer: str = Field(description="One distinct answer (answers that mean the same thing are merged)")
    qualifier: str = Field(description="The qualifier of these claims (e.g. '2010 census'), or ''")
    doc_ids: list[str] = Field(description="Ids of every document that gives this answer")


class EntityGroup(BaseModel):
    entity: str = Field(description="The real-world entity these claims are about")
    matches_question: bool = Field(description="True if this entity is a plausible subject of the question")
    positions: list[Position] = Field(description="The distinct answers given about this entity")


class Grouping(BaseModel):
    groups: list[EntityGroup]


class TieBreak(BaseModel):
    winner_doc: str = Field(description="Id of the more credible document, e.g. 'D2', or 'unsure'")
    reason: str = Field(description="One sentence explaining the choice")


claim_llm = llm.with_structured_output(Claim)
group_llm = llm.with_structured_output(Grouping)
tie_llm = llm.with_structured_output(TieBreak)


class State(TypedDict):
    question: str
    docs: Annotated[list[dict], operator.add]
    labels: Annotated[list[dict], operator.add]   # hidden, never in prompts
    claims: Annotated[list[dict], operator.add]
    groups: list[dict]
    answer: str


def initial_state(question):
    return {"question": question, "docs": [], "labels": [], "claims": [], "groups": [], "answer": ""}


def conflicting_buckets(positions):
    """Split positions by qualifier. A bucket with 2+ different answers is a real conflict.
    (Different qualifiers, e.g. different census years, are NOT a conflict.)"""
    buckets = defaultdict(list)
    for p in positions:
        buckets[p["qualifier"].strip().lower()].append(p)
    return [b for b in buckets.values() if len({p["answer"].strip().lower() for p in b}) > 1]


#Nodes
def retrieve(state: State):
    results = search(state["question"])
    start = len(state["docs"])
    docs, labels = [], []
    for j, r in enumerate(results):
        doc_id = f"D{start + j + 1}"
        docs.append({"id": doc_id, "text": r.node.text})
        m = r.node.metadata
        labels.append({"id": doc_id, "example_id": m["example_id"],
                       "type": m["type"], "answer": m["answer"]})
    return {"docs": docs, "labels": labels}


def extract_claims(state: State):
    done = {c["id"] for c in state["claims"]}
    new_docs = [d for d in state["docs"] if d["id"] not in done]
    prompts = [
        "Read this document and report what it says about the question.\n\n"
        f"Question: {state['question']}\n\n"
        f"Document:\n{d['text']}"
        for d in new_docs
    ]
    results = claim_llm.batch(prompts)
    return {"claims": [{"id": d["id"], **c.model_dump()} for d, c in zip(new_docs, results)]}


def detect_conflicts(state: State):
    usable = [c for c in state["claims"]
              if c["relevant"] and c["answer"].strip().lower() != "none"]
    if not usable:
        return {"groups": []}

    claim_lines = "\n".join(
        f"{c['id']}: entity='{c['entity']}', answer='{c['answer']}', qualifier='{c['qualifier']}'"
        for c in usable)
    prompt = (
        f"Question: {state['question']}\n\n"
        f"Claims extracted from documents:\n{claim_lines}\n\n"
        "Group these claims by the real-world entity they describe.\n"
        "- Merge entity names that clearly refer to the same thing "
        "(e.g. a short name and a full name for the same person).\n"
        "- Keep entities with the same name but different identities SEPARATE "
        "(e.g. two different people called Ryan Davis).\n"
        "- Within each group, merge answers that mean the same thing "
        "(e.g. '3,559' and '3,559 people') into one position, listing all their document ids.\n"
        "- Answers with different qualifiers (e.g. different years) are separate positions; "
        "keep each one's qualifier.\n"
        "- Do NOT decide which answer is true.\n"
        "- Set matches_question=False for entities that are not a plausible subject of the question."
    )
    result = group_llm.invoke(prompt)

    groups = []
    for g in result.groups:
        group = g.model_dump()
        for p in group["positions"]:
            p["status"] = "supported"
        group["conflict"] = len(conflicting_buckets(group["positions"])) > 0
        group["resolved_by"] = []
        groups.append(group)
    return {"groups": groups}


def route_after_detect(state: State):
    """Conditional edge: only spend effort on resolution if there's a real conflict."""
    if any(g["conflict"] and g["matches_question"] for g in state["groups"]):
        return "resolve"
    return "answer"


def resolve(state: State):
    """Credibility: 1) more independent documents wins (corroboration);
    2) on a tie, an LLM checks which document is more internally consistent;
    3) if still unsure, mark the answers as disputed."""
    texts = {d["id"]: d["text"] for d in state["docs"]}
    groups = copy.deepcopy(state["groups"])

    for g in groups:
        if not (g["matches_question"] and g["conflict"]):
            continue
        for bucket in conflicting_buckets(g["positions"]):
            ranked = sorted(bucket, key=lambda p: len(p["doc_ids"]), reverse=True)
            top = len(ranked[0]["doc_ids"])
            tied = [p for p in ranked if len(p["doc_ids"]) == top]

            if len(tied) == 1:
                winner, method = tied[0], "corroboration"
            else:
                listing = "\n\n".join(
                    f"[{d}] claims '{p['answer']}':\n{texts.get(d, '')}"
                    for p in tied for d in p["doc_ids"])
                tb = tie_llm.invoke(
                    f"Question: {state['question']}\n"
                    f"These documents make conflicting claims about {g['entity']}. "
                    "Some may contain errors or altered facts.\n\n"
                    f"{listing}\n\n"
                    "Which document is more credible? Check internal consistency: do its other details "
                    "(dates, ages, related events) fit its claim? Answer with its id, or 'unsure' "
                    "if you cannot tell.")
                winner = next((p for p in tied if tb.winner_doc.strip() in p["doc_ids"]), None)
                method = "consistency_check" if winner else "unresolved"

            for p in bucket:
                if winner is None:
                    p["status"] = "disputed"
                else:
                    p["status"] = "supported" if p is winner else "rejected"
            g["resolved_by"].append(method)

    return {"groups": groups}


def answer(state: State):
    matching = [g for g in state["groups"] if g["matches_question"]]
    if not matching:
        return {"answer": "Insufficient evidence: no retrieved document answers this question."}

    tags = {"supported": "SUPPORTED",
            "rejected": "REJECTED (outweighed by other evidence)",
            "disputed": "DISPUTED (sources disagree, unresolved)"}
    lines = []
    for g in matching:
        lines.append(f"- {g['entity']}:")
        for p in g["positions"]:
            qual = f" ({p['qualifier']})" if p["qualifier"] else ""
            lines.append(f"    '{p['answer']}'{qual} {p['doc_ids']} -> {tags[p['status']]}")
    summary = "\n".join(lines)

    prompt = (
        f"Question: {state['question']}\n\n"
        f"Evidence summary (grouped by entity):\n{summary}\n\n"
        "Write the answer using only this evidence. Rules:\n"
        "- State SUPPORTED answers as the answer.\n"
        "- You may briefly mention REJECTED claims, clearly marked as rejected.\n"
        "- If answers are DISPUTED, say the sources disagree and give each with its ids; do not pick.\n"
        "- If several different entities match, answer for each one and say which is which.\n"
        "- Cite document ids like [D1]."
    )
    return {"answer": llm.invoke(prompt).content}


def plain_answer(state: State):
    """Baseline: answer straight from the raw documents, no claims or conflict logic."""
    evidence = "\n\n".join(f"[{d['id']}] {d['text']}" for d in state["docs"])
    prompt = (
        "Answer the question using only the documents below. "
        "Cite the document ids you used, like [D1].\n\n"
        f"Documents:\n{evidence}\n\n"
        f"Question: {state['question']}\nAnswer:"
    )
    return {"answer": llm.invoke(prompt).content}


#Graph (3 versions, for comparison)
def build_graph(mode="full"):
    """plain  = retrieve -> answer from raw docs (baseline)
       detect = + claims + conflict detection (reports conflicts, never picks)
       full   = + credibility resolution when there's a conflict"""
    b = StateGraph(State)
    b.add_node("retrieve", retrieve)
    b.add_edge(START, "retrieve")

    if mode == "plain":
        b.add_node("plain_answer", plain_answer)
        b.add_edge("retrieve", "plain_answer")
        b.add_edge("plain_answer", END)
        return b.compile()

    b.add_node("extract_claims", extract_claims)
    b.add_node("detect_conflicts", detect_conflicts)
    b.add_node("answer", answer)
    b.add_edge("retrieve", "extract_claims")
    b.add_edge("extract_claims", "detect_conflicts")

    if mode == "full":
        b.add_node("resolve", resolve)
        b.add_conditional_edges("detect_conflicts", route_after_detect,
                                {"resolve": "resolve", "answer": "answer"})
        b.add_edge("resolve", "answer")
    else:
        b.add_edge("detect_conflicts", "answer")

    b.add_edge("answer", END)
    return b.compile()


if __name__ == "__main__":
    graph = build_graph("full")
    ds = load_dataset("HanNight/RAMDocs", split="test")
    for i in [0, 3, 8]:
        ex = ds[i]
        out = graph.invoke(initial_state(ex["question"]))
        print(f"\n[{i}] {ex['question']}")
        print("  Gold:", ex["gold_answers"], "| Wrong:", ex["wrong_answers"])
        for g in out["groups"]:
            flag = "CONFLICT" if g["conflict"] else "ok"
            match = "" if g["matches_question"] else "  (off-topic)"
            how = f"  resolved by: {g['resolved_by']}" if g["resolved_by"] else ""
            print(f"    [{flag}] {g['entity']}{match}{how}")
            for p in g["positions"]:
                qual = f" ({p['qualifier']})" if p["qualifier"] else ""
                print(f"        '{p['answer']}'{qual} <- {p['doc_ids']}  [{p['status']}]")
        print("  Answer:", out["answer"])