# Paper claim audit

**PASS · Same-family review · Provisional**

79 claim groups checked. 30 match exactly and 49 match at the printed precision. No numerical or scope discrepancies detected. The review covered the abstract, six tables, four figure captions, narrative comparisons and scope statements. Each table row counts as one group. Detailed checks with manuscript excerpts remain in the private source bundle.

| Claim IDs | Manuscript location | Evidence check | Result |
|---|---|---|---|
| 1–3 | Abstract | SciFact fusion changes of −0.00490958 and −0.00031202. BM25F gains of 0.01186665 on SciFact and 0.00012744 on NFCorpus. | Match |
| 4–8 | Introduction and Figure 1 | Four alternatives on each collection. The two fusion settings each reduce the hit count by five on SciFact. | Match |
| 9–16 | Settings, data and Figure 2 | SciFact has 809 training and 300 test IDs with no ID overlap. The grids contain 3, 3, 99 and 7 candidates. NFCorpus has 323 test queries and 12,334 positive judgments. | Match |
| 17–19 | Metrics and uncertainty | Recomputed 12,196 stored query-method rows from ranked IDs, including repeated exports. Reproduced 45 query and 33 component intervals with 10,000 draws each. | Match |
| 20–30 | Table 1 and training results | All 24 test means agree. BM25F leads nDCG and MRR. Repetition leads recall. Training maxima select 0.25, 2 copies, 0.32 and weight 3. | Match |
| 31–39 | Table 2 and paired contrasts | Coarse fusion loses recall on eight queries and gains on two. BM25F versus repetition yields +0.00338 with a query interval of [−0.00269, 0.00990]. | Match |
| 40–49 | Table 3 and Figure 3 | Five exits account for 99.0371% of the net decline and 12.3306% of absolute change. Fine fusion has seven exits and two entries. BM25F gains mostly on retained hits. | Match |
| 50–58 | Figure 4 and Table 4 | The five positives return at ranks 11, 12, 19, 30 and 44. Seven cutoffs, four scored documents and the weighted margins agree. | Match |
| 59–66 | Table 5 and overlap | Shared and disjoint counts are 196 and 104. Both fusion comparisons reverse sign. Excluding the two duplicate texts reproduces the reported means. | Match |
| 67–76 | Table 6 and transfer | Coarse fusion leads all four columns. Binary and graded nDCG have the same method order. All eight NFCorpus nDCG intervals against concatenation include zero. | Match |
| 77–79 | Conclusion and limits | The manuscript distinguishes the exploratory comparison, reuse of the test set and the uncertain advantage over repetition. | Match |

## What the evidence supports

Independent binary checks used positive IDs and ranked document IDs. Shared-document components were rebuilt by transitive closure. Recalculation used unrounded query differences, NumPy's default random generator seeded with 20261214, numeric SciFact ID order and lexical NFCorpus ID order.

- The review compared four figure captions with their numerical source series. Rendered plots were outside the input set.
- Graded NFCorpus means, ordering and intervals match results/transfer/graded.csv. Document-level grades were unavailable for independent recomputation.
- Collection lengths, text duplicates and grade counts rely on the supplied JSON metadata. The transfer record names the selected settings but omits k1 and b. The audit covers the reported data and documented settings. It does not inspect tokenizer code, publication links or execution history.
