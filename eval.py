# Run with the server running and sample_policy.pdf uploaded.
import json
import time
import requests

tests = json.load(open("eval_set.json"))
retrieved = correct = 0

for t in tests:
    res = requests.post("http://localhost:8000/ask", json={"question": t["question"]}).json()
    kw = t["keyword"].lower()
    hit = any(kw in s["text"].lower() for s in res["sources"])
    ok = kw in res["answer"].lower().replace("\u2019", "'")
    retrieved += hit
    correct += ok
    print("PASS" if ok else "FAIL", "|", "retrieved" if hit else "missed   ", "|", t["question"])
    time.sleep(6)  # stay under free-tier rate limits

n = len(tests)
print(f"\nRetrieval hit rate: {retrieved / n:.0%}   Answer accuracy: {correct / n:.0%}")
