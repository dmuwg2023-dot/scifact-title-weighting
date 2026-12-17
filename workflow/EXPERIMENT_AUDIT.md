# Experiment integrity review

**WARN** · 2026-12-17 · Fresh Codex reviewer · Same-family, provisional judgment

The reported metrics reproduce from dataset judgments. Scope and shared evidence limit the claims. No test-set parameter search was found in the supplied code.

Paths below are relative to the repository root. Archive line numbers refer to the named member.

## A. Ground truth provenance · PASS

Both ZIPs pass CRC and match the pinned MD5s. SciFact has 919 train and 339 test positive pairs, all grade 1. NFCorpus test has 11,758 grade-1 and 576 grade-2 pairs. Every recorded relevance set agrees with the archive. Scoring uses local implementations. Official BEIR evaluator equivalence and remote provenance were outside this offline check.

Evidence · `retrieval.py:17-20`, `retrieval.py:26-45`, `retrieval.py:57-65`, `transfer.py:17-21`, `transfer.py:35-67`, `graded_check.py:21-36`, `scifact.zip!scifact/qrels/train.tsv:2-920`, `scifact.zip!scifact/qrels/test.tsv:2-340`, `nfcorpus.zip!nfcorpus/qrels/test.tsv:2-12335`

## B. Score normalization · PASS

Binary nDCG divides by the discounted ideal count from qrels. Recall divides by the full positive count and reciprocal rank uses the first hit. The graded NFCorpus check uses linear gain and the descending qrel ideal. Unjudged items receive zero. Field length normalization belongs to retrieval. No metric rescales by prediction statistics. Exported rankings and labels permit independent scoring. Raw component scores are available for selected examples and SciFact positives.

Evidence · `retrieval.py:82-94`, `retrieval.py:103-107`, `retrieval.py:132-144`, `extend.py:45-70`, `depth.py:35-47`, `graded_check.py:39-40`, `graded_check.py:61-70`, `results/audit/examples.csv:1-40`, `results/audit/positive_ranks.csv:1-340`

## C. Files and numerical consistency · PASS

All 34 supplied results replayed offline from the two raw archives. All 12 unit tests passed. A separate implementation checked 12,196 query-method records, their aggregates, all 51 binary contrast rows including available 95% intervals, and all five graded rows to 1e-12. Three shared SciFact methods have identical rankings in both stages. The 106-row training grid replayed exactly. Manuscript matching was reserved for a separate review with a fresh context.

Evidence · `reproduce.py:6-13`, `results/tune/per_query.csv:2-4855`, `results/tune/control_queries.csv:2-2428`, `results/test/per_query.csv:2-1201`, `results/test/control_queries.csv:2-601`, `results/extended/per_query.csv:2-1501`, `results/transfer/per_query.csv:2-1616`, `results/extended/train_grid.csv:2-107`, `results/audit/contrasts.csv:2-19`, `results/extended/contrasts.csv:2-13`, `results/extended/additional_contrasts.csv:2-10`, `results/transfer/contrasts.csv:2-13`, `results/transfer/graded.csv:2-6`

## D. Metric execution · PASS

Every evaluation metric has a caller and a matching export. Main and control retrieval, depth sweeps, extended retrieval, transfer, graded rescoring, resampling, and subset and decomposition exports all ran in the isolated replay. Handwritten fixtures are confined to tests. The optional cases.jsonl exports are absent from the supplied results and have no downstream metric dependency.

Evidence · `retrieval.py:131-146`, `controls.py:23-43`, `analyze.py:74-84`, `analyze.py:105-141`, `depth.py:26-47`, `extend.py:90-104`, `extend.py:140-149`, `extend.py:164-192`, `extended_checks.py:16-59`, `transfer.py:89-112`, `transfer.py:137-144`, `graded_check.py:85-101`, `test_retrieval.py:12-22`, `test_retrieval.py:67-73`, `test_extend.py:9-44`, `results/audit/depth.csv:2-22`, `results/extended/decomposition.csv:2-17`

## E. Scope and dependence · WARN

Two collections and one deterministic retrieval run per setting. SciFact has 5,183 documents, 809 training queries and 300 test queries. Six original and five extended test configurations overlap in three, giving eight distinct methods. Two test queries (870 and 1292) duplicate training texts and labels under different IDs. There are 181 shared positive documents affecting 196 test queries. Removing the duplicate texts leaves the same signs for all four extended nDCG differences versus concatenation. NFCorpus tests five frozen configurations on 3,633 documents and 323 queries. Shared positives connect 318 queries into one component. Its query intervals are descriptive. The 10,000 resamples at seed 20261214 quantify fixed-ranking variation. They do not cover tuning, multiple comparisons or repeated model runs.

Evidence · `results/audit/audit.json:2-27`, `scifact.zip!scifact/queries.jsonl:501`, `scifact.zip!scifact/queries.jsonl:1000`, `scifact.zip!scifact/queries.jsonl:737`, `scifact.zip!scifact/queries.jsonl:1087`, `scifact.zip!scifact/qrels/train.tsv:552`, `scifact.zip!scifact/qrels/train.tsv:834`, `scifact.zip!scifact/qrels/test.tsv:214`, `scifact.zip!scifact/qrels/test.tsv:315`, `results/extended/subsets.csv:2-11`, `results/extended/subsets.csv:17-26`, `results/transfer/audit.json:7-35`, `analyze.py:46-69`, `transfer.py:97-112`

## F. Evaluation type · PASS

All reported experiments use real_gt. SciFact measures retrieval against binary document judgments. NFCorpus first collapses both positive grades to a hit, then reuses the rankings to measure linear graded nDCG. Neither protocol assesses factual correctness of generated answers or new human judgments.

Evidence · `retrieval.py:36-45`, `transfer.py:54-67`, `graded_check.py:54-82`, `results/transfer/summary.csv:1-6`, `results/transfer/graded.csv:1-6`

## Selection. Test-set separation · PASS

No test-driven parameter selection was found in the audited code. The original three coefficients and three repetition counts select 0.25 and 2 on SciFact train. The exploratory 99-coefficient and seven-weight grids select 0.32 and 3 on the same train split. The test and transfer paths validate the extended selection before evaluation. They hard-code 0.25 and two copies, which agree with the original train choices. NFCorpus reads test judgments only. Code and saved files cannot establish prospective design or exclude past manual adaptation. Keep extensions exploratory.

Evidence · `retrieval.py:157-175`, `controls.py:10-21`, `controls.py:46-51`, `extend.py:15-17`, `extend.py:84-118`, `extend.py:121-143`, `extend.py:152-161`, `transfer.py:51-67`, `transfer.py:70-93`, `transfer.py:115-118`, `results/tune/summary.csv:5-7`, `results/tune/controls.csv:2-4`, `results/extended/train_grid.csv:33`, `results/extended/train_grid.csv:106`, `results/extended/selection.json:119-129`

## Limits on claims

- On SciFact, fusion 0.25 changes mean nDCG@10 by -0.004910. Five queries lose their last hit and none gains a first hit. Their net contribution is -0.004862. The nDCG interval spans zero (results/extended/decomposition.csv:2-5, results/extended/contrasts.csv:2).
- BM25F improves the SciFact point estimate over concatenation by 0.011867. Its unadjusted cluster interval is [0.000151, 0.024292]. The comparison with two title copies includes zero (results/extended/contrasts.csv:11, results/extended/additional_contrasts.csv:2). All NFCorpus nDCG difference intervals include zero under both gain rules (results/transfer/contrasts.csv:2-13, results/transfer/graded.csv:3-6). A general advantage is unsupported.
- Avoid claiming document-disjoint transfer. Two body texts match after trimming and case folding, even though neither is a SciFact positive (scifact.zip!scifact/corpus.jsonl:1171 and :1971, nfcorpus.zip!nfcorpus/corpus.jsonl:2907 and :2544).

## Replay details

The offline replay used Python 3.12.10 and NumPy 2.3.5. Of 34 result files, 27 matched byte for byte, three differed in line endings, two recorded Python 3.12.16 instead of 3.12.10, and two had floating-point differences only in raw BM25 scores (largest absolute difference 2.85e-14 or less). Rankings, selections and reported metric tables agreed. See results/tune/selection.json:14, results/test/selection.json:14, results/audit/examples.csv:6 and results/audit/positive_ranks.csv:273. Fetch and plotting scripts were read, excluded from replay.
