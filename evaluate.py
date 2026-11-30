import json
import os
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"

from dotenv import load_dotenv
from datasets import load_dataset
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from agent import build_graph, initial_state

load_dotenv()
N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
MODES = ["plain", "detect", "full"]


class Verdict(BaseModel):
    correct: bool = Field(description="True only if the final answer includes every correct answer "
                                      "and does not present any known wrong answer as true")
    abstained: bool = Field(description="True if the response does not commit to an answer "
                                        "(e.g. only says the sources disagree)")
    reason: str = Field(description="One short sentence")


judge = ChatOpenAI(model="gpt-4o-mini", temperature=0).with_structured_output(Verdict)


def judge_prompt(ex, response):
    return (
        "You are grading a question-answering system.\n\n"
        f"Question: {ex['question']}\n"
        f"Correct answer(s): {ex['gold_answers']}\n"
        f"Known wrong answer(s): {ex['wrong_answers']}\n\n"
        f"System response:\n{response}\n\n"
        "correct = True only if the response's final answer includes EVERY correct answer "
        "(paraphrases count, e.g. 'AFL' = 'Australian rules football', '3,559' = '3,559 people') "
        "AND it does not present any known wrong answer as true. Mentioning a wrong answer only as "
        "rejected is fine.\n"
        "abstained = True if the response refuses to commit (e.g. says the sources disagree "
        "without choosing)."
    )


# Random but repeatable sample of N questions; keep each one's original id
ds = load_dataset("HanNight/RAMDocs", split="test")
ds = ds.add_column("orig_id", list(range(len(ds)))).shuffle(seed=0).select(range(N))
examples = list(ds)

os.makedirs("results", exist_ok=True)
summary = []

for mode in MODES:
    print(f"\nRunning '{mode}' on {N} questions...")
    graph = build_graph(mode)

    # One question at a time (avoids reranker freezes), with a live progress counter
    outs = []
    for k, ex in enumerate(examples, start=1):
        try:
            outs.append(graph.invoke(initial_state(ex["question"])))
        except Exception as e:
            outs.append(e)
        print(f"  {mode}: {k}/{N}", end="\r", flush=True)
    print()

    responses = [o["answer"] if isinstance(o, dict) else f"ERROR: {o}" for o in outs]
    print(f"  Judging {mode}...")
    verdicts = judge.batch([judge_prompt(ex, r) for ex, r in zip(examples, responses)],
                           config={"max_concurrency": 8}, return_exceptions=True)

    rows = []
    for ex, out, resp, v in zip(examples, outs, responses, verdicts):
        ok = isinstance(out, dict)
        labels = out["labels"] if ok else []
        groups = out.get("groups", []) if ok else []
        misinfo_retrieved = any(l["example_id"] == ex["orig_id"] and l["type"] == "misinfo"
                                for l in labels)
        flagged = any(g["conflict"] and g["matches_question"] for g in groups)
        good_verdict = isinstance(v, Verdict)
        rows.append({
            "id": ex["orig_id"], "mode": mode, "question": ex["question"],
            "response": resp, "gold": ex["gold_answers"], "wrong": ex["wrong_answers"],
            "correct": good_verdict and v.correct,
            "abstained": good_verdict and v.abstained,
            "judge_reason": v.reason if good_verdict else str(v),
            "misinfo_retrieved": misinfo_retrieved,
            "conflict_flagged": flagged,
            "resolved_by": [m for g in groups for m in g.get("resolved_by", [])],
            "error": not ok,
        })

    with open(f"results/eval_{mode}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    def rate(subset, key):
        return sum(r[key] for r in subset) / len(subset) if subset else float("nan")

    mis = [r for r in rows if r["misinfo_retrieved"]]
    clean = [r for r in rows if not r["misinfo_retrieved"]]
    s = {
        "mode": mode, "n": N,
        "accuracy": rate(rows, "correct"),
        "acc_misinfo_retrieved": rate(mis, "correct"),
        "acc_no_misinfo": rate(clean, "correct"),
        "abstain_rate": rate(rows, "abstained"),
        "n_misinfo_retrieved": len(mis),
        "errors": sum(r["error"] for r in rows),
    }
    if mode != "plain":
        s["conflict_recall"] = rate(mis, "conflict_flagged")
        s["false_flag_rate"] = rate(clean, "conflict_flagged")
    summary.append(s)
    print(json.dumps(s, indent=2))

with open("results/summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print("\n| System | Accuracy | Acc (misinfo retrieved) | Acc (no misinfo) | Abstain | Conflict recall | False flags |")
print("| --- | --- | --- | --- | --- | --- | --- |")
for s in summary:
    cr = f"{s['conflict_recall']:.2f}" if "conflict_recall" in s else "-"
    ff = f"{s['false_flag_rate']:.2f}" if "false_flag_rate" in s else "-"
    print(f"| {s['mode']} | {s['accuracy']:.2f} | {s['acc_misinfo_retrieved']:.2f} | "
          f"{s['acc_no_misinfo']:.2f} | {s['abstain_rate']:.2f} | {cr} | {ff} |")