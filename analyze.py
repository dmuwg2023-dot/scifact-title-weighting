"""Validate headline results and estimate paired intervals from fixed ranked lists."""
import csv
import json
from collections import Counter, defaultdict
import numpy as np
from retrieval import ROOT, HEAD, load_data, write_csv, tokens

DIR = ROOT / "results"
OUT = DIR / "audit"
SEED = 20261214
REPS = 10000


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def validate(stage, gold, docs):
    """Derive the three metrics from membership vectors, independently of retrieval.metrics."""
    rows = defaultdict(dict)
    discount = 1 / np.log2(np.arange(2, 12))
    for fn in ("per_query.csv", "control_queries.csv"):
        for row in read(DIR / stage / fn):
            q = row["qid"]
            rank = row["top10_ids"].split()
            system = row["method"]
            assert q not in rows[system] and set(row["relevant_ids"].split()) == gold[q]
            assert len(rank) == len(set(rank)) <= 10 and set(rank) <= docs.keys()
            success = np.array([doc in gold[q] for doc in rank], dtype=float)
            dcg = float(np.dot(discount[:len(rank)], success))
            ndcg = dcg / discount[:len(gold[q])].sum()
            mrr = 1 / (np.argmax(success) + 1) if success.any() else 0.0
            vals = np.array([ndcg, success.sum() / len(gold[q]), mrr])
            np.testing.assert_allclose(vals, [float(row[key]) for key in HEAD], rtol=0, atol=1e-12)
            rows[system][q] = (vals, rank)
    for fn in ("summary.csv", "controls.csv"):
        for line in read(DIR / stage / fn):
            run = rows[line["method"]]
            assert run.keys() == gold.keys() and len(run) == int(line["n_queries"])
            np.testing.assert_allclose(np.mean([x[0] for x in run.values()], axis=0),
                                       [float(line[k]) for k in HEAD], rtol=0, atol=1e-12)
    return rows


def clusters(qids, gold):
    parent = list(range(len(qids)))
    def root(i):
        while i != parent[i]:
            i = parent[i]
        return i
    prev = {}
    for i, q in enumerate(qids):
        for d in sorted(gold[q]):
            j = prev.setdefault(d, i)
            parent[root(j)] = root(i)
    return np.unique([root(i) for i in range(len(qids))], return_inverse=True)[1]


def bootstrap(delta, groups):
    rng = np.random.default_rng(SEED)
    sizes = np.bincount(groups)
    sums = np.zeros((len(sizes), delta.shape[1]))
    np.add.at(sums, groups, delta)
    result = []
    for _ in range(REPS // 200):
        idx = rng.integers(len(sizes), size=(200, len(sizes)))
        result.append(sums[idx].sum(axis=1) / sizes[idx].sum(axis=1)[:, None])
    return np.quantile(np.vstack(result), [0.025, 0.975], axis=0)


def main():
    OUT.mkdir(exist_ok=True)
    docs, train, gtrain = load_data("train")
    _, test, gold = load_data("test")
    assert not (train.keys() & test.keys())
    tune = validate("tune", gtrain, docs)
    runs = validate("test", gold, docs)
    weighted = next(k for k in runs if k.startswith("weighted"))
    repeated = next(k for k in runs if k.startswith("repeat"))
    def train_score(method):
        return np.mean([x[0][0] for x in tune[method].values()])
    for method, prefix in [(weighted,"weighted"), (repeated,"repeat")]:
        assert method == max(sorted(k for k in tune if k.startswith(prefix)), key=train_score)
    ids = sorted(test, key=int)
    grp = clusters(ids, gold)
    seen = set.union(*gtrain.values())
    same = [q for q in ids if test[q] in set(train.values())]
    no_overlap = [q for q in ids if not gold[q].intersection(seen)]
    info = dict(n_docs=len(docs), train=len(train), test=len(test), test_pairs=sum(map(len,gold.values())),
                test_singleton=sum(len(x)==1 for x in gold.values()),
                train_unique_texts=len(set(train.values())), test_unique_texts=len(set(test.values())),
                shared_test_query_ids_by_text=same, train_positive_docs=len(seen),
                test_positive_docs=len(set.union(*gold.values())),
                shared_positive_docs=len(seen.intersection(set.union(*gold.values()))),
                queries_with_unseen_evidence_only=len(no_overlap),
                cluster_sizes=dict(Counter(map(int, np.bincount(grp)))), clusters=len(set(grp)),
                mean_title_tokens=np.mean([len(tokens(t)) for t,a in docs.values()]),
                mean_abstract_tokens=np.mean([len(tokens(a)) for t,a in docs.values()]),
                seed=SEED, resamples=REPS)
    print(info)
    (OUT / "audit.json").write_text(json.dumps(info, indent=2) + "\n")
    mats = {name: np.stack([row[q][0] for q in ids]) for name,row in runs.items()}
    tables = []
    comparison = [(weighted,"concat"),(repeated,"concat"),(weighted,repeated),
                  (weighted,"fixed_half"),("concat","abstract"),("fixed_half","concat")]
    for new, base in comparison:
        delta = mats[new] - mats[base]
        iq = bootstrap(delta, np.arange(len(ids)))
        ic = bootstrap(delta, grp)
        for j,m in enumerate(HEAD):
            win, loss = int(sum(delta[:,j] > 1e-12)), int(sum(delta[:,j] < -1e-12))
            tables.append([new,base,m,delta[:,j].mean(),*iq[:,j],*ic[:,j],win,len(ids)-win-loss,loss])
    write_csv(OUT / "contrasts.csv", ["method","reference","metric","delta","query_lo","query_hi",
              "cluster_lo","cluster_hi","wins","ties","losses"], tables)

    masks = {"all":ids,"excluding_matching_text":[i for i in ids if i not in same],
             "no_shared_positive":no_overlap, "any_shared_positive":[i for i in ids if i not in no_overlap],
             "single_positive":[i for i in ids if len(gold[i]) == 1]}
    subs = []
    for subset, qids in masks.items():
        for name in runs:
            scores = np.stack([runs[name][i][0] for i in qids])
            subs.append([subset, len(qids), name, *scores.mean(axis=0)])
    write_csv(OUT / "subsets.csv", ["subset","n_queries","method",*HEAD], subs)
    def rank(name, q):
        return next((i for i,d in enumerate(runs[name][q][1],1) if d in gold[q]), 11)
    pairs, decomposed = [], []
    for new in [weighted, repeated]:
        bytype = defaultdict(list)
        for i,q in enumerate(ids):
            x,y = rank("concat",q), rank(new,q)
            gain = float(mats[new][i,0] - mats["concat"][i,0])
            bucket = ("entered" if x==11 and y<=10 else "left" if y==11 and x<=10
                      else "both_miss" if y==x==11 else "both_hit")
            bytype[bucket].append(gain)
            pairs.append([q,new,int(grp[i]),int(len(gold[q])),x,y,bucket,gain])
        for k,v in sorted(bytype.items()):
            decomposed.append([new,k,len(v),sum(v)/len(ids),sum(abs(x) for x in v)/len(ids),sum(d>1e-12 for d in v),sum(d<-1e-12 for d in v)])
    write_csv(OUT / "paired.csv",["qid","method","cluster","positives","concat_first_or_11","new_first_or_11","category","delta_ndcg"],pairs)
    write_csv(OUT / "decomposition.csv",["method","category","n","contribution","absolute_contribution","wins","losses"],decomposed)
    print("All per-query and aggregate checks passed.")


if __name__ == "__main__":
    main()
