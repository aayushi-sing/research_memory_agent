import json, sys
rep = json.load(open(sys.argv[1], encoding="utf-8"))
qs = {q["id"]: q for q in json.load(open("eval/questions.json", encoding="utf-8"))}
for r in rep["questions"]:
    q = qs.get(r.get("id"))
    if not q or "expected_pages" not in q: continue
    exp = set(q["expected_pages"])
    ranks = [c["rank"] for c in r["retrieved"]
             if c["filename"] == q["expected_sources"][0] and c.get("page") in exp]
    pages = [(c["filename"][:4], c.get("page")) for c in r["retrieved"][:5]]
    print(r["id"], "expected", sorted(exp), "first page-hit rank:",
          ranks[0] if ranks else "none", "| top5:", pages)