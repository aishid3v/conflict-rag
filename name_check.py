import re
from datasets import load_dataset

ds = load_dataset("HanNight/RAMDocs", split="test")

#Words that are capitalized in questions but aren't part of a name
SKIP = {"What", "Who", "When", "Where", "Which", "How", "Why",
        "Is", "Are", "Was", "Were", "The", "A", "An", "In", "Of"}


def name_words(question):
    """Rough name extraction: capitalized words in the question, minus question words."""
    words = re.findall(r"[A-Z][\w'\-\.]*", question)
    return [w for w in words if w not in SKIP]


#Make sure extraction looks right
print("--- Extracted names (first 10 questions) ---")
for i in range(10):
    print(f"{i}: {ds[i]['question']}  ->  {name_words(ds[i]['question'])}")

#For each doc, check if it contains the full name or any part of it
stats = {}  # type -> [total, full_name, any_part]
for ex in ds:
    words = [w.lower() for w in name_words(ex["question"])]
    if not words:
        continue
    for doc in ex["documents"]:
        text = doc["text"].lower()
        full = all(w in text for w in words)
        part = any(w in text for w in words)
        s = stats.setdefault(doc["type"], [0, 0, 0])
        s[0] += 1
        s[1] += int(full)
        s[2] += int(part)

#Report, overall and by type
print("\n--- Do documents contain their question's name? ---")
grand = [0, 0, 0]
for t, (total, full, part) in stats.items():
    print(f"{t:>8}: full name {full/total:.0%} | any part {part/total:.0%} | ({total} docs)")
    grand = [g + x for g, x in zip(grand, (total, full, part))]
print(f"{'ALL':>8}: full name {grand[1]/grand[0]:.0%} | any part {grand[2]/grand[0]:.0%} | ({grand[0]} docs)")