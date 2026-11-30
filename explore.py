from datasets import load_dataset

#Load whole dataset & choose first split
all_splits = load_dataset("HanNight/RAMDocs")
print("Splits:", list(all_splits.keys()))
split_name = list(all_splits.keys())[0]

#Gets fields of test split
ds = all_splits[split_name]
print("Using split: ", split_name)
print("Num of examples: ", len(ds))
print("Fields: ", ds[0].keys())


print("First 5 questions")
for i in range(5):
    print(f"{i}: {ds[i]['question']}")


print("Docs for example 0")
exampleZero = ds[0]
print("Question: ", exampleZero["question"])
print("Gold answers: ", exampleZero["gold_answers"])
print("Wrong answers: ", exampleZero["wrong_answers"])
for j, doc in enumerate(exampleZero["documents"]):
    print(f"\nDoc {j} | type = {doc['type']} | answer = {doc['answer']}")
    print(doc["text"][:100] + "...")


print("Document counts")
total = 0
typeCounts = {}
for example in ds:
    for doc in example["documents"]:
        total += 1
        typeCounts[doc["type"]] = typeCounts.get(doc["type"], 0) + 1
print("Total documents: ", total)
print("By type: ", typeCounts)