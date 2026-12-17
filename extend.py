"""Exploratory SciFact sensitivity study. Tune only on train, then test frozen settings."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import numpy as np

from analyze import bootstrap, clusters, read, REPS, SEED
from retrieval import B, BM25, DIGEST, HEAD, K1, ROOT, load_data, metrics, tokens, top10, write_csv

OUT = ROOT / "results" / "extended"
ALPHAS = [i / 100 for i in range(1, 100)]
WEIGHTS = [0.25, 0.5, 1, 1.5, 2, 3, 4]


def rank10(ids, scores):
    """Return positive hits only. Input IDs must be sorted as strings."""
    if not len(ids):
        return []
    if len(ids) > 10:
        # Include all ties with the tenth score before stable sorting.
        cutoff = np.partition(scores, len(ids) - 10)[-10]
        indices = np.flatnonzero(scores >= cutoff if cutoff > 0 else scores > 0)
    else:
        indices = np.flatnonzero(scores > 0)
    order = np.argsort(-scores[indices], kind="stable")[:10]
    return [ids[i] for i in indices[order]]


def fuse(title_scores, abstract_scores, alphas):
    """Combine separate BM25 outputs over the full union of matching documents."""
    ids = sorted(title_scores.keys() | abstract_scores.keys())
    t = np.array([title_scores.get(d, 0.0) for d in ids])
    a = np.array([abstract_scores.get(d, 0.0) for d in ids])
    alpha = np.asarray(alphas)[:, None]
    return ids, alpha * t + (1.0 - alpha) * a


class BM25F:
    """Apply one saturation to the sum of length-normalized field frequencies."""
    def __init__(self, docs):
        self.ids = sorted(docs)
        lengths = np.array([[len(tokens(field)) for field in docs[d]] for d in self.ids])
        avg = lengths.mean(axis=0)
        norms = 1 - B + B * lengths / np.where(avg > 0, avg, 1)
        postings = defaultdict(list)
        for i, doc_id in enumerate(self.ids):
            title, abstract = (Counter(tokens(x)) for x in docs[doc_id])
            for term in title.keys() | abstract.keys():
                postings[term].append((i, title[term] / norms[i, 0], abstract[term] / norms[i, 1]))
        self.index = {}
        for term, entries in postings.items():
            df = len(entries)  # A document matching in both fields counts once.
            idf = math.log1p((len(docs) - df + 0.5) / (df + 0.5))
            indices, t, a = np.asarray(entries).T
            self.index[term] = (idf, indices.astype(np.intp), t, a)

    def search(self, query, weights):
        """One row per title weight and one column per document in self.ids."""
        w = np.asarray(weights, dtype=float)[:, None]
        scores = np.zeros((len(w), len(self.ids)))
        for term in sorted(set(tokens(query))):
            if term in self.index:
                idf, indices, t, a = self.index[term]
                tf = w * t + a
                scores[:, indices] += idf * (K1 + 1) * tf / (K1 + tf)
        return scores


def policy():
    sources = [Path(__file__), ROOT / "retrieval.py", ROOT / "analyze.py"]
    hashes = {p.name: hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
              for p in sources}
    return dict(md5=DIGEST, k1=K1, b=B, alphas=ALPHAS, bm25f_title_weights=WEIGHTS,
                bm25f_abstract_weight=1, bootstrap_seed=SEED, draws=REPS,
                rule="Maximize training nDCG@10, prefer smaller coefficient on ties",
                script_sha256=hashes)


def train(docs, queries, gold):
    title, abstract = [BM25({d: x[j] for d, x in docs.items()}) for j in (0, 1)]
    field = BM25F(docs)
    rows, chosen = [], {}
    for family, grid in [("fusion", ALPHAS), ("bm25f", WEIGHTS)]:
        by_weight = [[] for _ in grid]
        for qid, text in queries.items():
            if family == "fusion":
                ids, matrix = fuse(title.search(text), abstract.search(text), grid)
            else:
                ids, matrix = field.ids, field.search(text, grid)
            for values, scores in zip(by_weight, matrix):
                values.append(metrics(rank10(ids, scores), gold[qid]))
        averages = [[mean(col) for col in zip(*values)] for values in by_weight]
        best = max(range(len(grid)), key=lambda i: averages[i][0])
        chosen[family] = grid[best]
        print(f"{family}: selected {grid[best]}, train nDCG@10={averages[best][0]:.8f}", flush=True)
        rows.extend([family, w, len(queries), *scores] for w, scores in zip(grid, averages))
    write_csv(OUT / "train_grid.csv", ["family", "weight", "n_queries", *HEAD], rows)
    record = {"policy": policy(), "selected": chosen}
    (OUT / "selection.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")


def selected():
    record = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))
    if record["policy"] != policy():
        raise ValueError("Code or experiment design changed. Run extend.py tune again.")
    rows = read(OUT / "train_grid.csv")
    for family, grid in [("fusion", ALPHAS), ("bm25f", WEIGHTS)]:
        family_rows = [r for r in rows if r["family"] == family]
        weights = [float(r["weight"]) for r in family_rows]
        best = max(family_rows, key=lambda r: float(r[HEAD[0]]))
        if weights != grid or float(best["weight"]) != record["selected"][family]:
            raise ValueError("Training grid and selected coefficients disagree.")
    return record["selected"]


def evaluate(docs, queries, gold, params):
    alpha, weight = params["fusion"], params["bm25f"]
    field = BM25F(docs)
    title, abstract, concat, repeat = [
        BM25({d: build(t, a) for d, (t, a) in docs.items()})
        for build in (lambda t, a: t, lambda t, a: a, lambda t, a: t + " " + a,
                      lambda t, a: t + " " + t + " " + a)]
    rows, values = [], defaultdict(list)
    qids = sorted(queries, key=int)
    for qid in qids:
        text = queries[qid]
        ids, mixed = fuse(title.search(text), abstract.search(text), [0.25, alpha])
        ranks = {
            "concat": top10(concat.search(text)),
            "weighted_0.25": rank10(ids, mixed[0]),
            f"weighted_{alpha:.2f}": rank10(ids, mixed[1]),
            "repeat_2": top10(repeat.search(text)),
            f"bm25f_{weight:g}": rank10(field.ids, field.search(text, [weight])[0])
        }
        for method, rank in ranks.items():
            result = metrics(rank, gold[qid])
            values[method].append(result)
            rows.append([qid, method, *result, " ".join(sorted(gold[qid])), " ".join(rank)])
    write_csv(OUT / "per_query.csv", ["qid", "method", *HEAD, "relevant_ids", "top10_ids"], rows)
    summary = [[m, len(qids), *(mean(col) for col in zip(*v))] for m, v in values.items()]
    write_csv(OUT / "summary.csv", ["method", "n_queries", *HEAD], summary)
    for row in summary:
        print(*row, flush=True)
    analyze(qids, gold, {m: np.array(v) for m, v in values.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["tune", "test", "all"], default="all", nargs="?")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if args.stage in ("tune", "all"):
        train(*load_data("train"))
    if args.stage in ("test", "all"):
        choices = selected()
        evaluate(*load_data("test"), choices)


def analyze(qids, gold, values):
    base = values["concat"]
    groups = clusters(qids, gold)
    comparisons, parts, pairs = [], [], []
    for method, scores in values.items():
        if method == "concat":
            continue
        delta = scores - base
        iq = bootstrap(delta, np.arange(len(qids)))
        ic = bootstrap(delta, groups)
        for j, metric in enumerate(HEAD):
            win, loss = (delta[:, j] > 1e-12).sum(), (delta[:, j] < -1e-12).sum()
            comparisons.append([method, "concat", metric, delta[:, j].mean(), *iq[:, j],
                                *ic[:, j], win, len(qids) - win - loss, loss])
        old, new = base[:, 0] > 0, scores[:, 0] > 0
        for group, mask in [("both_hit", old & new), ("left", old & ~new),
                            ("entered", ~old & new), ("both_miss", ~old & ~new)]:
            differences = delta[mask, 0]
            parts.append([method, group, mask.sum(), differences.sum() / len(qids),
                          np.abs(differences).sum() / len(qids), (differences > 1e-12).sum(),
                          (differences < -1e-12).sum()])
            for i in np.flatnonzero(mask):
                pairs.append([qids[i], method, group, base[i, 0], scores[i, 0], delta[i, 0]])
    write_csv(OUT / "contrasts.csv", ["method", "reference", "metric", "delta", "query_lo",
              "query_hi", "cluster_lo", "cluster_hi", "wins", "ties", "losses"], comparisons)
    write_csv(OUT / "decomposition.csv", ["method", "category", "n", "contribution",
              "absolute_contribution", "wins", "losses"], parts)
    write_csv(OUT / "paired.csv", ["qid", "method", "category", "concat_ndcg", "ndcg",
              "delta_ndcg"], pairs)


if __name__ == "__main__":
    main()
