"""Verify exploratory rankings, compare selected models, and partition test queries."""
import numpy as np

from analyze import bootstrap, clusters, read
from extend import OUT, selected
from retrieval import HEAD, load_data, write_csv


def main():
    params = selected()
    docs, train, train_gold = load_data("train")
    _, test, gold = load_data("test")
    qids = sorted(test, key=int)
    values = {}
    discount = 1 / np.log2(np.arange(2, 12))
    for row in read(OUT / "per_query.csv"):
        q = row["qid"]
        method = row["method"]
        ranking = row["top10_ids"].split()
        assert len(ranking) == len(set(ranking)) <= 10 and set(ranking) <= docs.keys()
        assert set(row["relevant_ids"].split()) == gold[q]
        hits = np.array([doc in gold[q] for doc in ranking], dtype=float)
        ndcg = np.dot(hits, discount[:len(ranking)]) / discount[:len(gold[q])].sum()
        scores = [ndcg, hits.sum() / len(gold[q]), 1 / (1 + hits.argmax()) if hits.any() else 0.]
        np.testing.assert_allclose(scores, [float(row[k]) for k in HEAD], rtol=0, atol=1e-12)
        assert q not in values.setdefault(method, {})
        values[method][q] = scores
    matrices = {m: np.array([v[q] for q in qids]) for m, v in values.items()}
    for row in read(OUT / "summary.csv"):
        assert int(row["n_queries"]) == len(qids)
        np.testing.assert_allclose(matrices[row["method"]].mean(axis=0),
                                   [float(row[k]) for k in HEAD], rtol=0, atol=1e-12)

    seen = set.union(*train_gold.values())
    train_text = set(train.values())
    shared = np.array([bool(seen & gold[q]) for q in qids])
    subsets = {
        "all": np.ones(len(qids), dtype=bool),
        "excluding_matching_text": np.array([test[q] not in train_text for q in qids]),
        "single_positive": np.array([len(gold[q]) == 1 for q in qids]),
        "any_shared_positive": shared, "no_shared_positive": ~shared
    }
    write_csv(OUT / "subsets.csv", ["subset", "n_queries", "method", *HEAD],
              ([subset, mask.sum(), m, *x[mask].mean(axis=0)] for subset, mask in subsets.items()
               for m, x in matrices.items()))

    field, fine = f"bm25f_{params['bm25f']:g}", f"weighted_{params['fusion']:.2f}"
    groups = clusters(qids, gold)
    rows = []
    for method, base in [(field, "repeat_2"), (field, fine), (fine, "weighted_0.25")]:
        delta = matrices[method] - matrices[base]
        iq = bootstrap(delta, np.arange(len(qids)))
        ic = bootstrap(delta, groups)
        for j, name in enumerate(HEAD):
            wins, losses = (delta[:, j] > 1e-12).sum(), (delta[:, j] < -1e-12).sum()
            rows.append([method, base, name, delta[:, j].mean(), *iq[:, j],
                         *ic[:, j], wins, len(qids) - wins - losses, losses])
    write_csv(OUT / "additional_contrasts.csv", ["method", "reference", "metric", "delta",
              "query_lo", "query_hi", "cluster_lo", "cluster_hi", "wins", "ties", "losses"], rows)
    print(f"Verified {len(matrices)} methods on {len(qids)} test queries.")


if __name__ == "__main__":
    main()
