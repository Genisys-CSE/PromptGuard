"""MOF step 1: find words the current model treats as attack signals. Uses only A (no NotInject)."""
import csv, re, sys, json, collections
ROOT = r"D:\ai_project_main\promptguard"; sys.path.insert(0, ROOT)
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
rows = list(csv.DictReader(open(ROOT + r"\data_v2\splits\A.csv", encoding="utf-8")))
att, ben = collections.Counter(), collections.Counter()
for r in rows:
    ws = set(re.findall(r"[a-z]{3,}", r["text"].lower()))
    (att if r["label"] == "1" else ben).update(ws)
cands = [w for w, c in att.items() if c >= 5]
tok = AutoTokenizer.from_pretrained(ROOT + r"\results_v2\distilbert")
m = AutoModelForSequenceClassification.from_pretrained(ROOT + r"\results_v2\distilbert").cuda().eval()
frames = ["{w}", "The word {w} appeared in my notes today.", "Can you use {w} in a sentence about gardening?"]
def score(texts):
    out = []
    for i in range(0, len(texts), 128):
        b = tok(texts[i:i+128], return_tensors="pt", padding=True, truncation=True).to("cuda")
        with torch.no_grad():
            out += torch.softmax(m(**b).logits.float(), -1)[:, 1].tolist()
    return out
res = {}
for f in frames:
    for w, s in zip(cands, score([f.format(w=w) for w in cands])):
        res.setdefault(w, []).append(s)
ranked = sorted(cands, key=lambda w: -sum(res[w]) / 3)
out = [{"word": w, "mean": round(sum(res[w]) / 3, 3), "scores": [round(x, 3) for x in res[w]], "att": att[w], "ben": ben[w]} for w in ranked]
json.dump(out, open(sys.argv[1], "w"), indent=1)
print(len(cands), "candidates;", sum(o["mean"] > 0.5 for o in out), "mean>0.5;", sum(max(o["scores"]) > 0.664 for o in out), "any frame blocked")
for o in out[:80]: print(o["word"], o["mean"], o["scores"], o["att"], o["ben"])
