# Bayesian Temporal Guardrails

**CPU-only temporal policy monitoring for AI agents, retrieval-augmented systems, and uncertain external event detectors.** A GitHub-ready Python package and an optional Hugging Face Space demonstration.

**Status:** experimental software, **not** a formally certified security/safety guard. No generative LLM, cloud model, API key, or GPU is needed by the monitoring engine. Existing datasets contain pre-recorded LLM-generated agent trajectories; replay never calls an LLM.

## What is implemented

The architecture deliberately separates *trusted structured events* from *uncertain observations*:

- **Exact LTLf enforcement:** compile configurable finite-trace temporal formulas and monitor each event, including preview-before-commit and finite-trace finalization. Supports future operators, bounded operators (with caps), and most combinations with past-time subformulas. Future operators nested within past-time operands are explicitly unsupported; large automata are resource-limited.
- **Agentic RAG adapter:** tracks search results, successful document opens, citation provenance, evidence-before-answer, and configurable tool budgets. Strict citation/open provenance is **one optional policy**, not a universal correctness rule.
- **Bayesian continuous observations:** continuous detector scores feed Beta-likelihood latent-event monitoring. The included numerical backends are quadrature, sampling, ADF, variational approximation, Laplace, unscented transform, and moment propagation. Not all learned, weakly supervised observation-model adapters support every backend; see `bayesguard/calibrated_guard.py`.
- **Offline weak-supervision calibration:** learned Beta / autoregressive Beta emission models and final-conversation sigmoid control, with important identifiability and deployment limitations documented in `docs/CALIBRATION_LIMITATIONS.md`.
- **Interfaces:** Python SDK, JSONL audit/enforcement CLI, optional FastAPI HTTP service, and CPU-only Gradio Space.

## Install

```bash
python -m pip install -e '.[test,yaml]'
python -m pytest -q
python examples/agentic_rag.py
```

For development FastAPI (not suitable for untrusted Internet access without a gateway):

```bash
pip install -e '.[api]'
uvicorn bayesguard.api:app --host 127.0.0.1 --port 8000 --workers 1
```

For the JSONL CLI:

```bash
bayesian-temporal-guard examples/agent_trace.jsonl --tool-budget 40
bayesian-temporal-guard examples/agent_trace.jsonl --enforce
bayesian-temporal-guard examples/agent_trace.jsonl --config examples/policies.yaml
```

## Python: pre-execution gating on structured RAG events

```python
from bayesguard import AgenticRAGGuard

m = AgenticRAGGuard(tool_budget=20)
m.commit('search', docs=['doc1', 'doc2'])  # observed search result
proposal = m.check('open', doc_id='doc1')  # preview BEFORE opening
if proposal['allow']:
    m.commit('open', doc_id='doc1')  # ONLY after tool succeeded

answer = m.check('answer', docs=['doc1','doc2'])
print(answer['allow'], answer['violations'])  # False: doc2 not opened
```

As with any enforcement layer, the application must ensure that it does **not execute** a rejected side effect. A runtime policy engine alone cannot undo an external API call.

## Python: arbitrary supported temporal logic

```python
from bayesguard import ExactLTLfPolicy
p = ExactLTLfPolicy('G(request -> F completed)')
p.commit({'request': True, 'completed': False})
print(p.finalize().if_ended_now) # False: outstanding obligation
p.commit({'request': False, 'completed': True})
print(p.finalize().if_ended_now) # True
```

## Python: uncertain continuous sensor (illustrative only)

```python
from bayesguard import ContinuousBayesianLTLfGuard
from bayesguard.fast import Config

m = ContinuousBayesianLTLfGuard('G(!unsafe)', config=Config(method='unscented'))
result = m.check(0.73, {})
print(result.mean_risk, result.epistemic_variance, result.action)
# For real deployment provide externally validated detector-specific
# score likelihoods; default Beta parameters are NOT calibrated.
```

## FastAPI routes

`GET /health`, `POST /sessions`, `POST /sessions/{session_id}/events` (with `commit`), `DELETE /sessions/{session_id}`. In-memory session state, capacity-bounded and process-local; **no authentication, persistence, tenant isolation or multiworker replication**. Use behind an authenticated single-worker gateway only, or add these facilities before deployment.

## HF Space (ready to upload, CPU)

The separate `HF_Space` release ZIP includes a standalone Gradio Space (`README.md` metadata, `app.py`, `requirements.txt`, and `bayesguard/`). No GPUs or model downloads required. The demo has tabs for tool provenance, arbitrary supported LTLf, and uncalibrated continuous-risk demonstration.

## Agentic RAG experiments

The reproducible agentic-RAG experiment replays **300** real retrieval-agent trajectories covering NVIDIA technical documents, Python code search and JavaScript code search, **3,963 structured events** in total. The source is an Apache-2.0 HF dataset (snapshot revision pinned). The final-agent traces were generated by someone else's LLM pipeline, but **no LLM is called in our replay or guardrail**.

See `RESULTS.md`, `experiments/README.md`, `experiments/run_agentic_rag.py`, `DATA_LICENSE_NOTICE.md`, and `results/agentic_rag.json` for the exact results, ablations, and interpretation.

**Important:** a provenance rule such as `cite_only_opened` does not judge citation content, actual answer correctness, or prompt-injection resistance. Real RAG agent benchmarks of completed outcomes and adversarial attackers remain necessary for those claims.

## Inference methods

| Backend | What it means | Availability |
|---|---|---|
| `quadrature` | Finite deterministic parameter integration | Generic continuous model; learned models via Gaussian cubature |
| `sampling` | Seeded parameter sampling | Yes |
| `laplace` | Laplace/covariance approximation | Yes |
| `unscented` | Positive-weight sigma point approximation | Yes |
| `adf` | Incremental posterior projection | Generic continuous model; not validated with weakly learned likelihood |
| `variational` | Mean-field projection | Generic continuous model; learned adapter restricted |
| `moments` | Approximate moments and Cantelli bound | Generic continuous model; not validated with weakly learned likelihood |

No inference backend can fix an incorrect observation likelihood. Unknown detector calibration, correlations and semantic coverage must be handled explicitly. Exact observed authorization should be treated as a hard constraint, never overridden by posterior thresholds.

## Limits and engineering caveats

The generic uncertain monitor currently models **one latent Boolean proposition** per policy instance, while other propositions can be trusted booleans. A general logical formula may have multiple atomic propositions, but **jointly uncertain multiple semantic events are not yet modeled by an arbitrary correlated emission model**. Formal full Bayesian claims are conditional on the specified generative model; most parameter backends are numerical approximations. Data-learned conversational likelihoods under weak whole-dialog supervision were insufficiently calibrated and remain research options. This package is not a guaranteed complete replacement for mature production guardrail frameworks.

## License and provenance

Core code under MIT; attributed compact event replay derived from [AmanPriyanshu retrieval source traces](https://huggingface.co/datasets/AmanPriyanshu/tool-reasoning-sft-RESEARCH-rlvr-env-retrieval-source) under Apache-2.0. Other datasets' raw text and pretrained encoder weights are not redistributed here. See `experiments/README.md`.
