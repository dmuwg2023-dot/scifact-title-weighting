"""Export component scores for three SciFact retrieval examples."""
from analyze import OUT, DIR
from retrieval import BM25, write_csv, load_data
import json

def main():
    docs,queries,gold=load_data("test")
    w=json.loads((DIR / "test/selection.json").read_text())["alpha"]
    title,abstract,concat=[BM25({d:f(t,a) for d,(t,a) in docs.items()}) for f in
                            (lambda t,a:t,lambda t,a:a,lambda t,a:t+" "+a)]
    out=[]
    for qid in ("644","72","619"):
        q=queries[qid]
        t,a,c=[ix.search(q) for ix in [title,abstract,concat]]
        s={d:w*t.get(d,0)+(1-w)*a.get(d,0) for d in t.keys()|a.keys()}
        rank_c=sorted(c,key=lambda d:(-c[d],d))
        rank_s=sorted(s,key=lambda d:(-s[d],d))
        for d in sorted(set(rank_c[:10]+rank_s[:10])|gold[qid]):
            out.append([qid, d, int(d in gold[qid]),rank_c.index(d)+1,rank_s.index(d)+1,
                        c[d],t.get(d,0),a.get(d,0),s[d]])
    write_csv(OUT/"examples.csv",["qid","docid","labeled","concat_rank","fusion_rank",
             "concat","title","abstract","fusion"],out)
    print("Example scores saved for three fixed queries.")

if __name__=="__main__":
    main()
