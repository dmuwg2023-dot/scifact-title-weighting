# Title weighting for BM25 retrieval on SciFact

This repository compares six ways to rank scientific documents using titles and abstracts. It includes the Python implementation, test rankings, statistical analysis and figures. The full experiment runs on a CPU.

## Quick start

Use Python 3.12. From the repository root, run the following commands.

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The first run downloads [BEIR SciFact](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) and verifies the archive checksum. For an offline run, put the original `scifact.zip` beside `retrieval.py` and install the dependencies in advance. The script regenerates the contents of `results/` and `figures/`.

Run the seven unit tests separately with `python -m unittest -v`.

## Results

All scores are averages over the 300 test queries. The retrieval collection contains 5,183 documents.

| Method | nDCG@10 | Recall@10 | MRR@10 |
|---|---:|---:|---:|
| Title only | 0.4102 | 0.5208 | 0.3826 |
| Abstract only | 0.6468 | 0.7715 | 0.6147 |
| Concatenated title and abstract | 0.6605 | 0.7876 | 0.6270 |
| Equal score weights | 0.6409 | 0.7623 | 0.6092 |
| Selected title weight of 0.25 | 0.6556 | 0.7705 | 0.6241 |
| Two copies of the title, one abstract | **0.6690** | **0.7908** | **0.6356** |

The selected weighted sum scored 0.00491 below concatenation on nDCG@10. The paired 95% bootstrap interval for the difference was [−0.01746, 0.00773]. Across the 300 queries, 27 scores rose, 32 fell and 241 were unchanged. Repeating the title gave the highest observed mean, although its interval against concatenation also included zero.

[Main results](results/test/summary.csv) · [Additional comparisons](results/test/controls.csv) · [Paired confidence intervals](results/audit/contrasts.csv)

## Experiment design

BM25 uses k1 = 1.2 and b = 0.75. Tokens are lowercase runs of ASCII letters or digits. Each distinct query token contributes once. Documents with positive scores are sorted by descending score and then by ascending document ID as a string.

The training split has 809 queries. The weighted system combines separate title and abstract scores as `alpha * title + (1 - alpha) * abstract`. It searches title weights of 0.25, 0.50 and 0.75. A separate system indexes two, three or four title copies followed by one abstract. Each family selects the setting with the highest training nDCG@10, breaking ties in favor of the smaller parameter. The test runs use the selected settings unchanged.

## Code and outputs

| File | Purpose |
|---|---|
| [reproduce.py](reproduce.py) | Run all stages in sequence |
| [retrieval.py](retrieval.py) | Load the dataset, build BM25 indexes and evaluate field weights |
| [controls.py](controls.py) | Evaluate repetition and equal weighting |
| [analyze.py](analyze.py) | Verify metrics and compute 10,000 paired bootstrap draws with seed 20261214 |
| [depth.py](depth.py) | Trace positive documents and evaluate seven retrieval depths |
| [examples.py](examples.py) | Export component scores for three queries |
| [plot.py](plot.py) | Regenerate the three vector figures |
| [test_retrieval.py](test_retrieval.py) | Check the implementation on small offline examples |

The [training outputs](results/tune/) and [test outputs](results/test/) include selected parameters, per-query metrics and ranked document IDs. [Additional analyses](results/audit/) cover paired changes, evidence overlap, rank transitions and sensitivity to retrieval depth. In `paired.csv`, 11 denotes a miss in the first ten results. The actual ranks appear in [positive_ranks.csv](results/audit/positive_ranks.csv), with blank cells for unmatched documents.

[Per-query score changes](figures/paired.pdf) · [Training sweep](figures/selection.pdf) · [Retrieval depth](figures/depth.pdf)

## References

- [Wadden et al. (2020). Fact or Fiction: Verifying Scientific Claims.](https://aclanthology.org/2020.emnlp-main.609/)
- [Thakur et al. (2021). BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.](https://datasets-benchmarks-proceedings.neurips.cc/paper_files/paper/2021/hash/65b9eea6e1cc6bb9f0cd2a47751a186f-Abstract-round2.html)
- [Robertson, Zaragoza and Taylor (2004). Simple BM25 extension to multiple weighted fields.](https://doi.org/10.1145/1031171.1031181)
- [BEIR data sources and checksums](https://github.com/beir-cellar/beir)
