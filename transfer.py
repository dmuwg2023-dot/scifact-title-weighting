"""Transfer frozen SciFact settings to the BEIR NFCorpus test split."""
import csv
from collections import Counter, defaultdict
import hashlib
import io
import json
from statistics import mean
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

from analyze import REPS, SEED, bootstrap, clusters
from extend import BM25F, fuse, rank10, selected
from retrieval import BM25, HEAD, ROOT, metrics, tokens, top10, write_csv

OUT = ROOT / "results" / "transfer"
ARCHIVE = ROOT / "nfcorpus.zip"
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip"
SOURCE = "https://github.com/beir-cellar/beir#beir-available-datasets"
MD5 = "a89dba18a62ef92f7d323ec890a0d38d"


def load_archive():
    """An original archive beside this script supports an entirely offline run."""
    if ARCHIVE.is_file():
        data = ARCHIVE.read_bytes()
    else:
        print(f"Downloading {URL}", flush=True)
        try:
            with urlopen(URL, timeout=120) as response:
                data = response.read()
        except OSError as e:
            raise SystemExit(f"Download failed: {e}\nSave {URL} as {ARCHIVE} and retry.") from e
    if hashlib.md5(data).hexdigest() != MD5:
        raise SystemExit(f"Unexpected nfcorpus.zip checksum. Verify the file against {SOURCE}.")
    if not ARCHIVE.exists():
        ARCHIVE.write_bytes(data)
    return read_test(io.BytesIO(data))


def read_test(archive):
    """Read only the test qrels. Grades 1 and 2 both indicate a relevant document."""
    with ZipFile(archive) as z:
        def objects(name):
            with z.open(f"nfcorpus/{name}.jsonl") as stream:
                for line in stream:
                    if line.strip():
                        yield json.loads(line)

        docs = {r["_id"]: (r["title"], r["text"]) for r in objects("corpus")}
        queries = {r["_id"]: r["text"] for r in objects("queries")}
        gold, grades = defaultdict(set), Counter()
        with z.open("nfcorpus/qrels/test.tsv") as fp:
            rows = csv.DictReader(io.TextIOWrapper(fp, encoding="utf-8-sig"), delimiter="\t")
            for row in rows:
                qid, doc, grade = row["query-id"], row["corpus-id"], int(row["score"])
                grades[grade] += 1
                if grade > 0:
                    if doc in gold[qid]:
                        raise ValueError(f"Duplicate positive pair: {qid}, {doc}")
                    gold[qid].add(doc)
    if not gold or not gold.keys() <= queries.keys() or not all(g <= docs.keys() for g in gold.values()):
        raise ValueError("Inconsistent NFCorpus query/document IDs.")
    if any(not t.strip() or not a.strip() for t, a in docs.values()):
        raise ValueError("NFCorpus needs nonempty titles and texts.")
    return docs, {q: queries[q] for q in sorted(gold)}, gold, grades


def evaluate(docs, queries, gold, choices):
    """Build corpus-specific indices, keeping every scoring hyperparameter fixed."""
    alpha, weight = choices["fusion"], choices["bm25f"]
    field = BM25F(docs)
    title, abstract, concat, repeat = [
        BM25({doc: f(t, a) for doc, (t, a) in docs.items()})
        for f in (lambda t, a: t, lambda t, a: a, lambda t, a: t + " " + a,
                  lambda t, a: (t + " ") * 2 + a)
    ]
    details, results = [], defaultdict(list)
    for qid, query in queries.items():
        ids, scores = fuse(title.search(query), abstract.search(query), [0.25, alpha])
        runs = {
            "concat": top10(concat.search(query)),
            "weighted_0.25": rank10(ids, scores[0]),
            f"weighted_{alpha:.2f}": rank10(ids, scores[1]),
            "repeat_2": top10(repeat.search(query)),
            f"bm25f_{weight:g}": rank10(field.ids, field.search(query, [weight])[0]),
        }
        labels = " ".join(sorted(gold[qid]))
        for name, rank in runs.items():
            scores_at_ten = metrics(rank, gold[qid])
            results[name].append(scores_at_ten)
            details.append([qid, name, *scores_at_ten, labels, " ".join(rank)])
    return details, results


def summarize(results):
    summary, comparisons = [], []
    baseline = np.array(results["concat"])
    groups = np.arange(len(baseline))
    for name, rows in results.items():
        summary.append([name, len(rows), *(mean(col) for col in zip(*rows))])
        if name == "concat":
            continue
        delta = np.array(rows) - baseline
        lower, upper = bootstrap(delta, groups)
        for j, metric in enumerate(HEAD):
            wins = int((delta[:, j] > 1e-12).sum())
            losses = int((delta[:, j] < -1e-12).sum())
            comparisons.append([name, "concat", metric, delta[:, j].mean(), lower[j],
                                upper[j], wins, len(rows) - wins - losses, losses])
    return summary, comparisons


def main():
    # Validate SciFact selections before opening the target collection.
    choices = selected()
    docs, queries, gold, grades = load_archive()
    if (len(docs), len(queries), sum(map(len, gold.values()))) != (3633, 323, 12334):
        raise ValueError("Unexpected BEIR NFCorpus release.")
    groups = clusters(list(queries), gold)
    components = sorted(map(int, np.bincount(groups)), reverse=True)
    audit = dict(
        dataset="BEIR NFCorpus", source=SOURCE, url=URL, md5=MD5,
        original_paper="https://doi.org/10.1007/978-3-319-30671-1_58",
        split="test", n_docs=len(docs), n_queries=len(queries), grades=dict(sorted(grades.items())),
        binary_rule="grade > 0", positive_pairs=sum(map(len, gold.values())),
        distinct_positive_documents=len(set.union(*gold.values())),
        mean_title_tokens=mean(len(tokens(t)) for t, _ in docs.values()),
        mean_text_tokens=mean(len(tokens(a)) for _, a in docs.values()),
        mean_query_tokens=mean(len(tokens(q)) for q in queries.values()),
        selection="SciFact train only", original_alpha=0.25, title_copies=2,
        fine_alpha=choices["fusion"], bm25f_title_weight=choices["bm25f"],
        bootstrap="Descriptive paired query resampling. Shared positives may induce dependence.",
        seed=SEED, draws=REPS, shared_positive_component_sizes=components,
    )
    details, results = evaluate(docs, queries, gold, choices)
    summary, contrasts = summarize(results)
    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "per_query.csv", ["qid", "method", *HEAD, "relevant_ids", "top10_ids"], details)
    write_csv(OUT / "summary.csv", ["method", "n_queries", *HEAD], summary)
    write_csv(OUT / "contrasts.csv", ["method", "reference", "metric", "delta", "query_lo",
              "query_hi", "wins", "ties", "losses"], contrasts)
    (OUT / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    for row in summary:
        print(*row)


if __name__ == "__main__":
    main()
