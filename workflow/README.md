# ARIS record for the expanded retrieval study

This record covers the revision on 17 December 2026. It does not reconstruct missing logs from the original draft. The experimental scripts are executable independently of ARIS.

## Workflow source

The revision used the Codex versions of two [ARIS workflows at commit 8f3110718259d9b804e2a71e8edc0e7887ddeac4](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/tree/8f3110718259d9b804e2a71e8edc0e7887ddeac4). The local Markdown files were checked against the upstream Git blobs.

| Stage | Upstream Git blob | Output |
|---|---|---|
| [Experiment audit](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/blob/8f3110718259d9b804e2a71e8edc0e7887ddeac4/skills/skills-codex/experiment-audit/SKILL.md) | `4780ca0f8efaf529794b0feab7585966f86333d2` | [Integrity review](EXPERIMENT_AUDIT.md) |
| [Paper claim audit](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep/blob/8f3110718259d9b804e2a71e8edc0e7887ddeac4/skills/skills-codex/paper-claim-audit/SKILL.md) | `a2c2fd989d4f229596baab7cc1e84af4dc4053a9` | [Numerical review](PAPER_CLAIM_AUDIT.md) |

Codex assisted with implementation, analysis and manuscript drafting. The workflow used the ARIS reviewer resolver in Codex mode and two fresh native reviewers with separate contexts. The first received scripts, raw judgments and experiment outputs. The second received the manuscript source and raw result tables without the first review. The reviewers share the executor's model family. Their judgments are provisional. No external peer review or instructor approval is implied.

## Decisions and checks

1. Retain the original three-point comparison, including the observed negative result. Mark the expanded grid and BM25F as exploratory because the original SciFact test results had already been examined.
2. Freeze the selected settings before evaluating NFCorpus. Preserve the original graded judgments for a sensitivity check.
3. Reproduce from an empty results directory using Python 3.12.10, NumPy 2.3.5 and Matplotlib 3.10.8. The [run log](run.txt) omits local paths. A separate offline replay checked rankings and aggregates. The row count includes methods repeated across stages.
4. Retain the scope warning in the integrity report. Show the overlap subsets, mention shared evidence and report uncertainty without treating the two datasets as proof of a universal gain. Distinguish the small increase in recall from equality at the two fusion settings.
5. Check the final numerical statements against the result exports. The [evidence manifest](evidence.json) records the input fingerprints. The manuscript and personal identifiers stay outside this public repository.

## Recheck the numbers

From the repository root run `python reproduce.py`. The query and relevance IDs in each export allow the metrics to be recomputed independently. The checked-in files preserve the original environment metadata for the first experiment. Hashes identify a particular export, while numerical checks allow for platform-dependent rounding of raw scores. A shortened horizontal-axis label in the comparison figure is a presentation-only change after the integrity replay.
