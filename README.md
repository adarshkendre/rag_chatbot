# CartCare AI

A local e-commerce support prototype with customer accounts, synthetic order lookup, policy citations, and a confirmed return-request workflow. It includes a deterministic offline mode and an optional Groq-powered interpretation/explanation mode.

## Setup

Python 3.10+ is recommended. From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For live mode, create the ignored local `.env` file:

```dotenv
GROQ_MODEL=openai/gpt-oss-20b
GROQ_API_KEY=your_groq_api_key
```

Never commit or share the key. Live requests use Groq and may incur provider usage. The return interpreter/explainer uses JSON mode without tools; the general support agent uses tool calling without JSON mode.

## Run the demo

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Create a local account with a 3-32 character username and a password of at least 12 characters. The password is stored as a salted PBKDF2 hash. Each account receives its own synthetic copies of:

- `#1842`: one T-shirt, delivered yesterday; wrong-size return can be requested within the standard window.
- `#1843`: two items, delivered yesterday; the agent asks which item before continuing.
- `#1844`: earbuds delivered 10 days ago; the out-of-window request is recorded for human review.

Eligible requests are created only after the customer clicks **Confirm return request**. Confirmation retries return the same request ID. The local `cartcare.sqlite3` database stores accounts, orders, return requests, and escalations and is excluded from version control.

Authentication is intended for a local portfolio demo, not production identity/security: there is no password reset, rate limiting, HTTPS deployment configuration, or account recovery. All seeded order data is synthetic. Escalations are stored locally; they do not contact a human.

## Tests and benchmarks

```powershell
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe benchmark.py --mode mock
.\.venv\Scripts\python.exe benchmark_workflow.py --mode mock --summary-only
```

`benchmark.py` is the original 25-case support regression set. `heldout_cases.py` contains a separate 80-case return-workflow evaluation set spanning Hinglish, typo/paraphrase variation, missing order/reason, multi-item clarification, expired returns, and account ownership. Expected labels are evaluated in Python and are not sent as LLM input.

The workflow report includes:

- End-to-end task success: correct clarification/decision, policy ID, and expected database action.
- Escalation precision/recall with TP, FP, and FN counts.
- Exact policy-clause/citation inclusion in final responses.
- Confirmation/idempotency and authorization-denial checks.
- Local end-to-end p50/p95 latency (mock mode; includes local SQLite work, excludes Streamlit rendering and Groq).
- Retrieval Recall@3 and MRR for the current keyword ranker versus BM25.

### Observed offline results (2026-12-07)

- Unit tests: **24 passed**.
- Held-out workflow suite: **80/80 task successes** in deterministic mock mode.
- Escalations: **20 TP, 0 FP, 0 FN**; precision **1.00**, recall **1.00**.
- Answer grounding: **70/70** applicable cases included the exact policy clause and citation.
- Safeguards: **50/50** confirmed return retries reused the original request ID; **20/20** exception cases stored escalation context; **10/10** cross-customer order probes were denied.
- Policy retrieval: 10 queries against 2 clauses. Keyword baseline top-1 accuracy **0.90**, Recall@3 **1.00**, MRR **0.95**; BM25 top-1 **0.80**, Recall@3 **1.00**, MRR **0.90**. This tiny corpus shows no reason to add embeddings/hybrid retrieval yet.
- Local workflow latency: **7.8 ms mean / 8.4 ms p50 / 9.8 ms p95** in one 80-case offline run. This is not live-provider or production service latency.
- Live Groq held-out metrics: **not run**.

The 80-case set is repository-visible and was used while refining the deterministic parser; it is therefore a development evaluation set, not a pristine blind holdout. It is not statistically representative. Keyword retrieval is evaluated on only two policy clauses, so the retrieval scores should not be generalized.

### Optional live benchmark

Live mode requires explicit acknowledgement because it makes provider requests:

```powershell
.\.venv\Scripts\python.exe benchmark_workflow.py --mode live --confirm-live --summary-only
```

The full workflow suite can make roughly 180 model calls, plus 10 default latency samples (5 policy-only and 5 tool-using). Use `--limit N` and `--live-latency-samples N` to reduce requests. Do not run until the model/key are configured and the request volume is acceptable. The report separates live p50/p95 and API error rates for policy-only versus tool-using prompts.

## Architecture and boundaries

- Python owns order authorization, date-window eligibility, confirmation, request IDs, idempotency, and escalation persistence.
- Groq interprets the return message and explains the backend decision in live mode; those structured-output calls contain no tools. The backend validates the interpreted fields and remains authoritative for eligibility.
- General Q&A retains the constrained `get_order` and `search_policy` tools. When invoked from the app, order lookup is scoped to the signed-in customer.
- The current policy retriever is keyword-based; BM25 is an offline comparator only. Embeddings/hybrid retrieval are deferred until a larger corpus and benchmark indicate a real retrieval gap.
- No refunds, shipping changes, external tickets, or human contact are executed.
