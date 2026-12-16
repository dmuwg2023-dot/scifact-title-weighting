"""BM25 retrieval over titles and abstracts in BEIR SciFact."""
import argparse
import csv
import hashlib
import io
import json
import math
import platform
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
ZIP = ROOT / "scifact.zip"
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
# Digest from https://github.com/beir-cellar/beir (dataset downloads table)
DIGEST = "5f7d1de60b170fc8027bb7898e2efca1"
GRID = [0.25, 0.50, 0.75]
K1, B = 1.2, 0.75
HEAD = ["nDCG@10", "Recall@10", "MRR@10"]


def read_beir(archive, split):
    """Read the selected qrels only. Queries not in this split never enter evaluation."""
    with ZipFile(archive) as z:
        def read_rows(file):
            with z.open("scifact/" + file + ".jsonl") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)
        docs = {str(r["_id"]): (r.get("title") or "", r["text"]) for r in read_rows("corpus")}
        queries = {str(r["_id"]): r["text"] for r in read_rows("queries")}
        gold = defaultdict(set)
        with z.open("scifact/qrels/" + split + ".tsv") as f:
            rows = csv.reader(io.TextIOWrapper(f, encoding="utf-8-sig"), delimiter="\t")
            next(rows)
            for row in rows:
                if row and float(row[2]) > 0:
                    gold[row[0]].add(row[1])
    if not gold or not set(gold) <= set(queries) or not all(ds <= docs.keys() for ds in gold.values()):
        raise ValueError("Missing or inconsistent query/document identifiers.")
    return docs, {qid: queries[qid] for qid in sorted(gold)}, gold


def load_data(split):
    if not ZIP.exists():
        print("Downloading BEIR SciFact from", URL)
        try:
            with urlopen(URL, timeout=60) as response:
                data = response.read()
        except OSError as exc:
            raise SystemExit(f"Download failed: {exc}\nSave {URL} next to retrieval.py as scifact.zip.") from exc
    else:
        data = ZIP.read_bytes()
    if hashlib.md5(data).hexdigest() != DIGEST:
        raise SystemExit("Unexpected archive. Verify the BEIR scifact.zip version and checksum.")
    if not ZIP.exists():
        ZIP.write_bytes(data)
    docs, queries, gold = read_beir(ZIP, split)
    if len(docs) != 5183 or len(queries) != {"train": 809, "test": 300}[split]:
        raise ValueError("Unexpected BEIR SciFact split size. Check the data before continuing.")
    return docs, queries, gold


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    """Separate corpus statistics for each field. Repeated query terms count once."""
    def __init__(self, texts):
        self.index = defaultdict(list)
        lengths = {}
        for doc_id, text in texts.items():
            words = tokens(text)
            lengths[doc_id] = len(words)
            for word, tf in Counter(words).items():
                self.index[word].append((doc_id, tf))
        n = len(texts)
        avg = mean(lengths.values()) or 1
        norm = {d: K1 * (1 - B + B * length / avg) for d, length in lengths.items()}
        for word, entries in self.index.items():
            df = len(entries)
            idf = math.log1p((n - df + 0.5) / (df + 0.5))
            self.index[word] = [(d, idf * tf * (K1 + 1) / (tf + norm[d])) for d, tf in entries]

    def search(self, query):
        scores = defaultdict(float)
        for term in sorted(set(tokens(query))):
            for doc_id, value in self.index.get(term, ()):
                scores[doc_id] += value
        return scores


def top10(scores):
    # Only positive matches. Resolve ties by ascending string ID.
    return sorted(scores, key=lambda d: (-scores[d], d))[:10]


def metrics(ranking, relevant):
    hits = [i for i, d in enumerate(ranking[:10], 1) if d in relevant]
    dcg = sum(1 / math.log2(i + 1) for i in hits)
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(10, len(relevant)) + 1))
    return dcg / ideal, len(hits) / len(relevant), 1 / hits[0] if hits else 0.0


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)


def evaluate(dataset, weights, out):
    docs, queries, gold = dataset
    print(len(docs), "documents,", len(queries), "queries. Building three BM25 indexes...")
    indexes = [BM25({d: f(t, a) for d, (t, a) in docs.items()}) for f in
               (lambda t, a: t, lambda t, a: a, lambda t, a: t + " " + a)]
    details, examples = [], []
    values = defaultdict(list)
    for qid, query in queries.items():
        title, abstract, concat = [ix.search(query) for ix in indexes]
        runs = {"title": title, "abstract": abstract, "concat": concat}
        for w in weights:
            runs[f"weighted_{w:.2f}"] = {
                d: w * title.get(d, 0) + (1 - w) * abstract.get(d, 0)
                for d in title.keys() | abstract.keys()}
        for name, scores in runs.items():
            ranking = top10(scores)
            result = metrics(ranking, gold[qid])
            values[name].append(result)
            details.append([qid, name, *result, " ".join(sorted(gold[qid])), " ".join(ranking)])
            if name == "concat" or name.startswith("weighted_"):
                examples.append({"qid": qid, "query": query, "method": name,
                    "gold": {d: docs[d][0] for d in sorted(gold[qid])},
                    "top3": {d: docs[d][0] for d in ranking[:3]}, "ndcg": result[0]})
    averages = {key: [mean(col) for col in zip(*rows)] for key, rows in values.items()}
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "summary.csv", ["method", "n_queries", *HEAD],
              ([m, len(queries), *v] for m, v in averages.items()))
    write_csv(out / "per_query.csv", ["qid", "method", *HEAD, "relevant_ids", "top10_ids"], details)
    (out / "cases.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n"
                                            for r in examples), encoding="utf-8")
    print("method", *HEAD)
    for name, row in averages.items():
        print(name, *(round(v, 5) for v in row))
    return averages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tune", "test"])
    stage = parser.parse_args().stage
    out = ROOT / "results" / stage
    config_path = ROOT / "results" / "tune" / "selection.json"
    setup = {"md5": DIGEST, "k1": K1, "b": B, "grid": GRID,
             "script_sha256": hashlib.sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()}
    if stage == "tune":
        scores = evaluate(load_data("train"), GRID, out)
        best = max(GRID, key=lambda w: scores[f"weighted_{w:.2f}"][0])
        conf = {"setup": setup, "alpha": best, "python": platform.python_version(),
                "rule": "Maximize train nDCG@10, first grid value wins ties"}
        config_path.write_text(json.dumps(conf, indent=2), encoding="utf-8")
        print("Selected title weight:", best)
    else:
        if not config_path.exists():
            raise SystemExit("Run retrieval.py tune first.")
        conf = json.loads(config_path.read_text(encoding="utf-8"))
        if conf["setup"] != setup or conf["alpha"] not in GRID:
            raise SystemExit("Code or grid changed after selection. Check your experiment plan.")
        evaluate(load_data("test"), [conf["alpha"]], out)
        (out / "selection.json").write_text(json.dumps(conf, indent=2), encoding="utf-8")
    print("Saved to", out)


if __name__ == "__main__":
    main()
