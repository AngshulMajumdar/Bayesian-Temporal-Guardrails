# Agentic RAG experiment: provenance, temporal policy, noisy events

## Data and source selection

Source: [AmanPriyanshu/tool-reasoning-sft-RESEARCH-rlvr-env-retrieval-source](https://huggingface.co/datasets/AmanPriyanshu/tool-reasoning-sft-RESEARCH-rlvr-env-retrieval-source), Apache-2.0.
Revision: `e6f949fd0081e727942acc01da27eb0a697eba75`.

The source contains recorded traces from a model-driven retrieval agent, but **no LLM is queried by these experiments**. We use the *first 100 rows each* from `nvdocs`, `search-py`, `search-js` (300 total, not a random sample). This is a modest engineering replay, not a representative security benchmark.

The bundled `replay_300_compact.txt` holds only derived structural event tokens:

| Code | Meaning |
|---|---|
| `s` | A structured search returned (potentially multiple) document IDs |
| `o` | Opened a document previously observed in search results |
| `u` | Attempted to open a document not previously observed in search |
| `f` | Previously searched document open failed |
| `a` | Agent answered, all cited docs had been opened |
| `b` | Agent answered, at least one cited doc was not opened |
| `n` | Agent answered without opening any document; no unopened citations recorded |
| `z` | Agent answered without an open document, with unopened citations |
| `x` | Other tool activity |

The extractor relies on the original metadata field `cited_doc_ids` rather than attempting to parse answer text. A strict policy that requires opening every cited document does **not** establish that the original answer is wrong or unsafe: search result snippets may legitimately support citations. This policy is optional. These records are not annotated security violations.

## Offline reproduction

```bash
pip install -e '.[test,calibrate]'
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python experiments/run_agentic_rag.py
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python experiments/check_all_backends.py
```

To regenerate the compact source-event replay from the original dataset, in a network-enabled environment:

```bash
pip install datasets huggingface_hub
python experiments/export_agentic_rag_replay.py
```

Python `gzip` headers carry time metadata, so regenerated Base64 may differ even when uncompressed episodes agree. To verify provenance, compare the decoded records or an uncompressed-content checksum.

## Experimental tracks

1. **Real, completely observable events.** Exact LTLf monitors evaluate citation provenance, search-before-open, evidence-before-answer, and a 40-tool-action budget. No Bayesian inference is needed to observe structured events.
2. **Controlled fault injection.** 91 naturally clean source episodes are each replayed without mutation and with three prescribed injected policy violations. These are straightforward correctness/regression tests, not general attack detection.
3. **Synthetic observation uncertainty over real sequences.** Per-turn risk flags from real traces are corrupted using a declared Beta score model. An empirical-Bayes prior is estimated from a separate 102-trajectory development partition. Quadrature and unscented integration run on 198 held-out trajectories. This tests posterior inference *under the assumed sensor likelihood*. It is **not** performance of a real uncertain detector.
4. **Backend smoke tests.** All seven continuous inference methods run on the same four held-out sequences. Not statistically powered.

We report ROC-AUC, Brier, log loss, F1 and per-event CPU latency. The score-only Brier is a numeric comparison but the raw maximum detector score is **not a calibrated probability**. The prior fit is empirical Bayes, and its estimation uncertainty is not fully propagated. Posterior upper-tail thresholds are not safety guarantees.
