"""Re-evaluate the same NFCorpus rankings with the original linear gains."""
import csv
import hashlib
import io
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results" / "transfer"
MD5 = "a89dba18a62ef92f7d323ec890a0d38d"
METRICS = ["nDCG@10", "Recall@10", "MRR@10"]
SEED, DRAWS = 20261214, 10000


def ground_truth():
    data = (ROOT / "nfcorpus.zip").read_bytes()
    if hashlib.md5(data).hexdigest() != MD5:
        raise ValueError("Unexpected nfcorpus.zip checksum.")
    gold = defaultdict(dict)
    with ZipFile(io.BytesIO(data)) as z:
        with z.open("nfcorpus/corpus.jsonl") as f:
            docs = {json.loads(line)["_id"] for line in f if line.strip()}
        with z.open("nfcorpus/qrels/test.tsv") as f:
            rows = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"), delimiter="\t")
            next(rows)
            for qid, docid, grade in rows:
                if docid in gold[qid] or docid not in docs:
                    raise ValueError(f"Repeated or unknown document in qrels: {qid}, {docid}")
                gold[qid][docid] = int(grade)
    return docs, gold


def dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains[:10]))


def read_table(name):
    with (OUT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def check_binary(row, values):
    for k, v in zip(METRICS, values):
        if not math.isclose(float(row[k]), v, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"Binary {k} mismatch: {row['method']}, {row.get('qid', 'mean')}")


def rescore(docs, gold):
    scores = defaultdict(dict)
    for row in read_table("per_query.csv"):
        q, m = row["qid"], row["method"]
        ids = row["top10_ids"].split()
        if q not in gold or q in scores[m] or len(ids) > 10 or len(set(ids)) != len(ids):
            raise ValueError(f"Invalid ranking or repeated query: {m}, {q}")
        labels = {d for d, g in gold[q].items() if g > 0}
        if not set(ids) <= docs or not labels or labels != set(row["relevant_ids"].split()):
            raise ValueError(f"Document IDs or binary labels disagree with the archive: {m}, {q}")
        grades = [gold[q].get(d, 0) for d in ids]
        hits = [int(g > 0) for g in grades]
        binary = (dcg(hits) / dcg([1] * len(labels)), sum(hits) / len(labels),
                  1 / (1 + hits.index(1)) if 1 in hits else 0.0)
        check_binary(row, binary)
        ideal = dcg(sorted(gold[q].values(), reverse=True))
        scores[m][q] = (*binary, dcg(grades) / ideal)
    summary = read_table("summary.csv")
    if len(summary) != 5 or len(scores) != 5 or {r["method"] for r in summary} != scores.keys():
        raise ValueError("Expected five NFCorpus methods in both files.")
    graded = {}
    for row in summary:
        m = row["method"]
        if scores[m].keys() != gold.keys() or int(row["n_queries"]) != len(gold):
            raise ValueError(f"Missing NFCorpus queries: {m}")
        columns = list(zip(*(scores[m][q] for q in sorted(gold))))
        check_binary(row, [mean(col) for col in columns[:3]])
        graded[m] = np.asarray(columns[3])
    return graded


def main():
    scores = rescore(*ground_truth())
    base = scores["concat"]
    n = len(base)
    # Reuse the same query draws across all paired differences.
    draws = np.random.default_rng(SEED).integers(n, size=(DRAWS, n))
    print(f"Verified {n * len(scores)} binary records and {len(scores)} summaries.")
    with (OUT / "graded.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "n_queries", "graded_nDCG@10", "reference", "delta",
                         "query_lo", "query_hi"])
        for method, values in scores.items():
            delta = values - base
            lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            row = [method, n, values.mean(), "concat", delta.mean(), lo, hi]
            writer.writerow(row)
            print(*row)


if __name__ == "__main__":
    main()
