# Title weighting in BM25 retrieval

This repository reproduces a study of title weighting on [SciFact](https://aclanthology.org/2020.emnlp-main.609/) and [NFCorpus](https://doi.org/10.1007/978-3-319-30671-1_58) using the [BEIR distributions](https://github.com/beir-cellar/beir#beir-available-datasets). All retrieval runs use a CPU.

**What changed when the title weight changed?** Two fusion settings each reduced the number of SciFact queries with a hit by five. At 0.25 there were five exits and no entries. At 0.32 there were seven exits and two entries. The latter setting nearly matched the baseline mean because it also improved the ordering of evidence on other queries.

## Reproduce the study

Use Python 3.12 in an isolated environment. From the repository root run

```bash
python -m pip install -r requirements.txt
python reproduce.py
```

The runner performs 12 unit tests, verifies two archives, selects parameters using SciFact train only, evaluates the fixed settings, checks per-query metrics and regenerates the figures. It overwrites the generated results and figures. Run it in a fresh checkout to preserve an earlier run. To run the tests alone use `python -m unittest -v`.

For an offline run, place both original ZIPs next to `reproduce.py` and install the dependencies in advance. The automatic fetcher first uses Python, then the system curl client if necessary. Both paths verify TLS. The MD5s identify the BEIR releases.

| Archive | MD5 | Documents | Selection queries | Test queries |
|---|---|---:|---:|---:|
| [scifact.zip](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip) | `5f7d1de60b170fc8027bb7898e2efca1` | 5,183 | 809 | 300 |
| [nfcorpus.zip](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/nfcorpus.zip) | `a89dba18a62ef92f7d323ec890a0d38d` | 3,633 | None | 323 |

## Test results

Scores use the first ten ranks, binary relevance and uniform averaging over query IDs. Dashes indicate controls evaluated only on SciFact. Each dataset has its own index statistics. All transfer settings were held fixed.

| Method | SciFact nDCG | Recall | MRR | NFCorpus nDCG | Recall | MRR |
|---|---:|---:|---:|---:|---:|---:|
| Title only | .4102 | .5208 | .3826 | — | — | — |
| Abstract only | .6468 | .7715 | .6147 | — | — | — |
| Concatenation | .6605 | .7876 | .6270 | .3065 | .1491 | .5151 |
| Equal fusion | .6409 | .7623 | .6092 | — | — | — |
| Fusion 0.25 | .6556 | .7705 | .6241 | **.3111** | **.1532** | **.5186** |
| Two title copies | .6690 | **.7908** | .6356 | .3057 | .1479 | .5110 |
| Fusion 0.32 | .6602 | .7707 | .6311 | .3109 | .1527 | .5167 |
| BM25F, title weight 3 | **.6723** | .7901 | **.6410** | .3066 | .1483 | .5123 |

BM25F gained 0.01187 over concatenation on SciFact, with an unadjusted 95% paired interval of [0.00087, 0.02336]. Its difference from two title copies was 0.00338 with interval [−0.00269, 0.00990]. The BM25F gain over concatenation on NFCorpus was 0.00013, with interval [−0.00427, 0.00443]. All NFCorpus differences against concatenation include zero under both binary and linear graded gains.

## Selection and evaluation

- Tokenize as lowercase runs of ASCII letters or digits. Score each distinct query token once, sort positive scores in descending order and break ties by ascending string document ID. BM25 uses k1 = 1.2 and b = 0.75.
- The [original comparison](results/tune/) selects a fusion coefficient from 0.25, 0.50 and 0.75, and a title copy count from 2, 3 and 4. Fusion combines the complete field score lists before truncation.
- The [extended search](results/extended/train_grid.csv) tests 99 coefficients from 0.01 to 0.99 and BM25F title weights of 0.25, 0.5, 1, 1.5, 2, 3 and 4. BM25F normalizes the frequency in each field by its own length, applies the title weight, sums with the body contribution and saturates once. Document frequency is computed on the union. The body weight is one.
- Each family maximizes training nDCG@10, preferring the smaller setting in a tie. We added the extended grid and BM25F after examining the original results. They reuse the test queries and are exploratory.
- All intervals use 10,000 paired draws with seed 20261214. SciFact additionally uses 247 shared-evidence components. On NFCorpus 318 queries belong to one connected component, so the query intervals there are descriptive. We apply no multiplicity adjustment.
- NFCorpus binary gains combine grades one and two. The graded check uses the original grades as linear gains and recomputes the ideal ranking. These scores are specific to the documented implementation.

## Where to check each result

| Evidence | Files |
|---|---|
| SciFact controls and metrics | [Original runs](results/test/), [expanded results](results/extended/summary.csv), [per-query rankings](results/extended/per_query.csv) |
| Confidence intervals | [Against concatenation](results/extended/contrasts.csv), [between alternatives](results/extended/additional_contrasts.csv) |
| Hit changes and cancellation | [Decomposition](results/extended/decomposition.csv), [per-query changes](results/extended/paired.csv) |
| Deeper rankings and examples | [Cutoffs](results/audit/depth.csv), [positive ranks](results/audit/positive_ranks.csv), [example scores](results/audit/examples.csv) |
| Query and evidence overlap | [Subset scores](results/extended/subsets.csv), [split audit](results/audit/audit.json) |
| NFCorpus transfer | [Binary](results/transfer/summary.csv), [graded](results/transfer/graded.csv), [intervals](results/transfer/contrasts.csv), [rankings](results/transfer/per_query.csv) |
| Figures | [Paired intervals](figures/comparison.pdf), [training curves](figures/grid.pdf), [query changes](figures/paired.pdf), [retrieval depth](figures/depth.pdf) |
| ARIS revision and checks | [Workflow record](workflow/README.md) |

The ordered commands are in [reproduce.py](reproduce.py). [analyze.py](analyze.py), [extended_checks.py](extended_checks.py) and [graded_check.py](graded_check.py) check the saved rankings against the judgments. The two additional training/test stages are implemented in [extend.py](extend.py) and [transfer.py](transfer.py). In the original paired export, rank 11 is a miss sentinel. The full positive ranks file gives actual ranks or a blank for no lexical match.

The original model-selection metadata records Python 3.12.16. A clean rerun on 3.12.10 reproduced the rankings and reported metrics. Line endings, interpreter metadata, floating-point tails and PDF encodings can differ across systems.
