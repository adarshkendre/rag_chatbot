# CartCare AI MVP

A local e-commerce support demo using synthetic data from `fixtures.py`. Live mode uses Groq's OpenAI-compatible API with native tool calling; offline mock mode is a deterministic rules-based demo, **not an LLM**. The app never places orders, issues refunds, contacts a human, or creates tickets. A review badge only flags a case locally.

## Setup

Python 3.10+ is recommended. From this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For live mode, create or update the ignored local `.env` file with:

```dotenv
GROQ_MODEL=openai/gpt-oss-20b
GROQ_API_KEY=your_groq_api_key
```

The app loads these values with `python-dotenv`; the model defaults to `openai/gpt-oss-20b`. The previous `llama-3.1-8b-instant` model was shut down for free/developer accounts on August 16, 2026. Alternatively, set the variables in the process environment. Never commit `.env` or print the key; `.gitignore` excludes it. A live call uses Groq and may incur provider usage; it is not needed for tests or demos. Missing credentials/dependencies produce an explicit unavailable result, never a silent mock response.

## Run

```powershell
.\.venv\Scripts\python.exe main.py --mode mock --demo order
.\.venv\Scripts\python.exe main.py --mode mock --demo policy
.\.venv\Scripts\python.exe main.py --mode mock --demo damage
.\.venv\Scripts\python.exe main.py --mode live --question "Where is order #1043?"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The UI lets you select offline mock versus live LLM, presents the answer and policy citations, flags human review, and expands the tool calls and returned evidence. It includes the three smoke prompts.
If live mode reports that it cannot import `openai`, invoke the command with the project `.venv` Python as shown above, or install `requirements.txt` into the same interpreter used to run `main.py`.
If Groq returns HTTP 404, verify that `GROQ_MODEL` is an active model available to your account using [Groq's model catalog](https://console.groq.com/docs/models). HTTP 401/403 indicates a credential or account-access problem; never paste the API key into chat or logs.

## Tests and benchmark

```powershell
python -m unittest -v
python benchmark.py --mode mock
```

Live benchmark execution is opt-in and can incur provider charges: `python benchmark.py --mode live`. No live result is claimed unless that command was actually run with a configured provider.

The benchmark has three smoke cases and 22 other cases. Expected facts, citations, escalation labels, and tool paths are held in `benchmark.py` and are never included in the agent prompt. Factual correctness is the fraction of cases containing every expected factual phrase in the final answer; citation correctness is the fraction whose returned citation-ID set exactly matches expectations. Escalation precision is TP/(TP+FP) and recall is TP/(TP+FN), with `None` when the denominator is zero. Tool-selection accuracy is reported separately. These are small, phrase-based checks, not human-judged semantic scores. Mock and live runs are reported separately.

### Observed local results (2026-12-06)

- Baseline `python -m pytest -q`: no tests existed (`no tests ran`, exit code 5).
- `python -m unittest -v`: passed, 11 tests.
- `python -m py_compile agent.py main.py app.py benchmark.py test_agent.py`: passed.
- All three `python main.py --mode mock --demo ...` commands: passed; returned the requested order-only, RET-01 policy-only, and order-plus-policy/review traces.
- Streamlit `/_stcore/health`: HTTP 200, body `ok`.
- Offline mock benchmark: smoke (3 cases): factual 1.00, citation 1.00, escalation precision 1.00, recall 1.00, tool selection 1.00. Other cases (22): the same 1.00 scores.
- These are development/mock phrase-check results, not held-out or live-model performance. Live model: **not run**; no paid provider call was made.

## Agent flow and boundaries

1. The selected mode is explicit (`mock` or `live`).
2. The live provider may request only `get_order(order_id)` and `search_policy(query)`. Python validates names, argument shape, content and length, dispatches against local fixtures, and limits tool rounds.
3. Tool outputs are returned as data. The answer can cite only policy IDs returned by successful policy calls; unsupported IDs are removed.
4. Code-level guardrails keep missing ETAs unknown, disallow refund/ticket execution, and flag explicit human requests and unclear damage exceptions.
5. The structured result contains the answer, citations, review state/reason, and tool trace (calls and evidence only, no private model reasoning).

## 90-second demo walkthrough

- **0:00–0:15** Start `streamlit run app.py`; point out the mode selector and choose **Offline mock (deterministic demo)**. Explain that this mode is not a live model.
- **0:15–0:35** Click “Order #1043 kab aayega?” Show the order lookup, “in transit,” and that no ETA is available rather than guessed.
- **0:35–0:55** Click “Return window kitni hai?” Show the exact 7-day policy text and `RET-01` citation; expand the trace to show the returned evidence.
- **0:55–1:20** Click “Order #1042 damaged aaya. Refund milega?” Show delivery eight days before the fixed demo date (2026-12-05), the standard window having passed, the explicit human-review flag, and that no refund or ticket was created.
- **1:20–1:30** Point to the live-mode option and explain that it requires a configured Groq key; do not claim a live run unless one was performed.

## Limitations

Small keyword-based policy lookup; synthetic orders only; deterministic mock is not an LLM; no account or Shopify integration; no persistence; no human-contact or ticket system; phrase-based benchmark; live provider behavior was not verified unless explicitly reported by an actual live run.
