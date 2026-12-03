# 04 · Evaluation & Reporting: Tasks

- [x] 4.1 Eval set builder (stratified, seeded) → `eval_set.jsonl` · _R4.1_
- [x] 4.2 `eval/metrics.py` pure functions + unit tests · _R4.2_
- [x] 4.3 Runner with caching, bounded concurrency, auto-analyst stub · _R4.4_
- [x] 4.4 Record/replay LLM wrapper + CI replay job · _R4.4_
- [x] 4.5 Paired injection runs · _R4.2_
- [x] 4.6 Model configs (Gemini Flash-Lite vs Flash) + ablations (no-skills, no-reviewer) · _R4.3_
- [x] 4.6b Push eval scores to Langfuse when configured (tagged by config) · _R4.4_
- [x] 4.7 `reports/eval_report.md` generator · _R4.2, R4.3_
- [x] 4.8 Weekly ops report + 2 charts + SIMULATED labeling · _R4.5_
- [x] 4.9 `docs/architecture.mmd` → `docs/architecture.pdf` · _R4.6_
- [x] 4.10 README with results and limitations · _R4.6_
- [x] 4.11 (Bonus) Demo sample export + Streamlit Cloud deploy · _R4.6_
- [x] 4.12 Pattern metrics normalise recorded typology labels and ignore `other`; offline re-score of `eval/results/*.jsonl` · _R4.2_
- [x] 4.13 `harness-v3` eval config (v2 + counterparty screening + typology signals and gate; `harness-v2` keeps both off to stay close to its recorded results); CI cassette re-recorded live with the typology gate on · _R4.3, R4.4_
- [x] 4.14 Runner resilience: transient infra errors (disconnects, timeouts, 5xx) are retried and resumed like rate limits, never scored as agent errors; a case still rate-limited after three attempts stops the run (daily quota spent) · _R4.3, R4.4_
- [x] 4.15 Full `harness-v3` run on the 76 alerts; report section comparing it with `main` on the same alerts; README reports v3 as the current harness, with its measured gaps · _R4.2, R4.3, R4.6_
