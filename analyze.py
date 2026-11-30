import json

def load(mode):
    with open(f"results/eval_{mode}.jsonl") as f:
        return {r["id"]: r for r in map(json.loads, f)}

plain, full = load("plain"), load("full")

#Questions where the baseline was right but the full agent was wrong
lost = [i for i in plain if plain[i]["correct"] and not full[i]["correct"]]
gained = [i for i in plain if not plain[i]["correct"] and full[i]["correct"]]
print(f"Plain right, full wrong: {len(lost)} | Full right, plain wrong: {len(gained)}\n")

for i in lost[:8]:
    p, f = plain[i], full[i]
    print(f"[{i}] {p['question']}")
    print(f"  Gold: {p['gold']} | Wrong: {p['wrong']}")
    print(f"  Conflict flagged: {f['conflict_flagged']} | Misinfo retrieved: {f['misinfo_retrieved']} | Resolved by: {f['resolved_by']}")
    print(f"  PLAIN: {p['response'][:200]}")
    print(f"  FULL:  {f['response'][:200]}")
    print(f"  Judge on full: {f['judge_reason']}\n")