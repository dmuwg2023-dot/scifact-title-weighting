"""Exploratory checks at additional depths. Frozen choices only."""
from collections import defaultdict
import math
from statistics import mean
from analyze import DIR, OUT, read
from retrieval import BM25, load_data, write_csv
import json


def main():
    out = OUT
    out.mkdir(exist_ok=True)
    docs, queries, gold = load_data("test")
    weight = json.loads((DIR / "tune/selection.json").read_text())["alpha"]
    count = json.loads((DIR / "tune/control.json").read_text())["best"]
    names = ["concat", f"weighted_{weight:.2f}", f"repeat_{count}"]
    tag = {n: {} for n in names}
    for file in ["per_query.csv", "control_queries.csv"]:
        for row in read(DIR / "test" / file):
            if row["method"] in tag:
                tag[row["method"]][row["qid"]] = row["top10_ids"].split()
    it, ia, ic, ir = [BM25({d: build(t,a) for d,(t,a) in docs.items()}) for build in (
        lambda t,a:t, lambda t,a:a, lambda t,a:t+" "+a, lambda t,a:(t+" ")*count+a)]
    depth_values = defaultdict(list)
    ranks = []
    cutoffs = [1,3,5,10,20,50,100]
    for q in sorted(queries, key=int):
        query = queries[q]
        st, sa, sc, sr = [index.search(query) for index in (it,ia,ic,ir)]
        sf = {d: weight*st.get(d,0)+(1-weight)*sa.get(d,0) for d in st.keys()|sa.keys()}
        rankmaps = []
        for name,s in zip(names,[sc,sf,sr]):
            ids = sorted(s, key=lambda d:(-s[d],d))
            assert ids[:10] == tag[name][q]
            pos = {d:i for i,d in enumerate(ids,1) if d in gold[q]}
            rankmaps.append(pos)
            for k in cutoffs:
                discounts = [1/math.log2(r+1) for r in pos.values() if r<=k]
                ideal = sum(1/math.log2(i+1) for i in range(1,min(k,len(gold[q]))+1))
                depth_values[(name,k)].append((int(bool(discounts)), len(discounts)/len(gold[q]),sum(discounts)/ideal))
        for d in sorted(gold[q]):
            ranks.append([q,d,*[x.get(d,"") for x in rankmaps],*[s.get(d,0) for s in (st,sa,sc,sf,sr)]])
    write_csv(out / "positive_ranks.csv",["qid","docid","concat_rank","fusion_rank","repeat_rank",
              "title_score","abstract_score","concat_score","fusion_score","repeat_score"],ranks)
    write_csv(out / "depth.csv", ["method","k","queries_with_hit","recall","ndcg"],
              ([n,k,sum(a),mean(b),mean(c)] for (n,k),rows in depth_values.items()
               for a,b,c in [zip(*rows)]))
    print("Full ranking agrees with recorded top ten for all three methods and all queries.")


if __name__ == "__main__":
    main()
