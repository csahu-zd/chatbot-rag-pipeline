# Evaluation guide

The API's `/evaluation/run` performs the configured retrieval for each supplied question, then compares ranked document IDs with the relevant IDs supplied by the caller. It measures retrieval ranking, not generated-answer correctness or faithfulness. The endpoint persists configuration, timestamp, and per-question outputs; its usefulness depends on representative questions and accurate relevance labels.

Let `R_k` be the first `k` retrieved IDs and `G` the labeled relevant IDs.

| Metric | Definition and formula | Small example | Reading and limits |
| --- | --- | --- | --- |
| Precision@k | Relevant items among top k divided by returned items: `|R_k ∩ G| / |R_k|`. | `[a,b,c]`, `G={a,c}`, k=3 gives 2/3. | High means fewer distractors; depends on relevance labels and chosen k. |
| Recall@k | Relevant items retrieved divided by all known relevant: `|R_k ∩ G| / |G|`. | Same list gives 2/2 = 1. | High means evidence is found; labels may omit valid passages. |
| MRR | Reciprocal rank of first relevant result, averaged over questions: `1/rank`. | First relevant at rank 2 gives 1/2. | Rewards an early hit, ignores later ranking quality. |
| NDCG@k | Discounted relevance gain divided by ideal ordering: `DCG/IDCG`, with `1/log2(rank+1)` discounts. | For binary `[relevant, irrelevant, relevant]`, DCG is `1 + 1/log2(4)`; IDCG is `1 + 1/log2(3)`. | Supports graded labels; requires a defensible relevance scale. |

The code in `app/evaluation/metrics.py` implements these four with binary labels. The module also includes small lexical proxies for context precision/recall, faithfulness, answer relevancy, and answer correctness (token F1). Example: retrieved contexts `[a,b,c]` with relevant `{a,c}` yield context precision `2/3` and context recall `1`. For answer `"RAG uses evidence"` and context `"RAG evidence supports answers"`, faithfulness proxy is `2/3` by token coverage. These proxies are not semantic entailment or proof of correctness. Context precision asks what fraction of supplied context is useful; context recall asks whether answer-needed evidence was covered. Faithfulness asks whether answer claims are supported by context. Answer relevancy asks whether the answer addresses the question. Answer correctness compares to a reference. Stronger generation metrics may use an LLM judge and are sensitive to judge choice, prompt, and reference quality; they are not run automatically by the deterministic endpoint.

RAGAS is an optional integration dependency (`.[ragas]`), not invoked by default because it may require compatible model/embedding calls. Retrieval metrics from labels can run offline. Generation judge metrics need a judge or references. Operational monitoring tracks latency, errors, token usage/cost where provider-reported, retries, and user feedback; those are not answer-quality metrics.

Suggested experiment: freeze ten question/reference/relevant-ID rows, compare semantic/keyword/hybrid with the same top-k, report each metric per query and mean, save the configuration and run time, then inspect failures. Never tune and evaluate on the same tiny set without noting the overfit risk.

