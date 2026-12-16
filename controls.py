"""Select a repeated-title baseline on train, then evaluate frozen controls on test."""
import argparse
import hashlib
import json
from statistics import mean
from retrieval import ROOT, BM25, load_data, metrics, top10, write_csv, HEAD

COPIES = [2, 3, 4]

def run(stage):
    cfg = ROOT / "results" / "tune" / "control.json"
    policy = {"copies": COPIES, "script": hashlib.sha256(
        (ROOT / "controls.py").read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    if stage == "test":
        choice = json.loads(cfg.read_text())
        if policy != choice["policy"] or choice["best"] not in COPIES:
            raise SystemExit("Selection policy has changed since tuning.")
        copies = [choice["best"]]
    else:
        copies = COPIES
    docs, queries, gold = load_data("train" if stage == "tune" else "test")
    details, summary = [], {}
    def measure(name, search):
        rows = []
        for qid, q in queries.items():
            rank = top10(search(q))
            scores = metrics(rank, gold[qid])
            details.append([qid, name, *scores, " ".join(sorted(gold[qid])), " ".join(rank)])
            rows.append(scores)
        summary[name] = [mean(col) for col in zip(*rows)]
        print(name, *summary[name], flush=True)

    for n in copies:
        index = BM25({d: (t + " ") * n + a for d, (t, a) in docs.items()})
        measure(f"repeat_{n}", index.search)
        del index
    if stage == "test":
        it = BM25({d: t for d, (t, a) in docs.items()})
        ia = BM25({d: a for d, (t, a) in docs.items()})
        def half(q):
            st, sa = it.search(q), ia.search(q)
            return {d: (st.get(d, 0) + sa.get(d, 0)) / 2 for d in st.keys() | sa.keys()}
        measure("fixed_half", half)
    out = ROOT / "results" / stage
    out.mkdir(exist_ok=True, parents=True)
    if stage == "tune":
        best = max(COPIES, key=lambda n: summary[f"repeat_{n}"][0])
        cfg.write_text(json.dumps({"policy":policy,"best":best}, indent=2))
        print("Selected title copies:", best, flush=True)
    else:
        (out / "control.json").write_text(cfg.read_text())
    write_csv(out / "controls.csv", ["method", "n_queries", *HEAD],
              ([name,len(queries),*v] for name,v in summary.items()))
    write_csv(out / "control_queries.csv", ["qid","method",*HEAD,"relevant_ids","top10_ids"],details)

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("tune", "test"))
    run(p.parse_args().stage)
