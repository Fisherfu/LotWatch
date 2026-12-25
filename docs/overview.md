# LotWatch in one page

[繁體中文](overview.zh-TW.md) · [Full README](../README.md)

**The problem.** On a production line, drawing control charts is easy. Knowing which alarm to
trust, and what caused it, is hard. LotWatch is a process monitoring system for manufacturing
lots that is scored, part by part, against faults whose causes are known. All data is synthetic
or public.

## What it does

| Part | What it does |
|---|---|
| Monitoring engine | Robust SPC limits per part (median/MAD), Nelson rules, yield limits, alert merging and mail |
| Rule gates | A rule like "mould temperature drives part weight" goes live only after three checks: false discovery rate, stability by month, effect size within each part |
| Evaluation harness | Injects faults with known causes and scores detection, delay, false alarms and triage |
| Tennessee Eastman | Shewhart, EWMA and PCA (T², SPE) compared at the same false alarm rate on a public benchmark |
| Investigation agent | A local LLM calls tools, fills a check form and names a cause; its readings and reasoning are checked by code |

## Results, as measured

| Question | Answer |
|---|---|
| Do per-part limits matter? | 100% of injected faults caught, against 23% with limits pooled across parts |
| Do the rule gates work? | Precision 91.2% and recall 100%, against 2.5% and 48.7% for a naive p < 0.05 |
| Which detector on Tennessee Eastman? | EWMA, 80.7% mean detection at a 1% false alarm rate (Shewhart 76.6%), excluding faults 3, 9 and 15, which no method detects |
| Does the LLM agent help? | 91.3% right on 46 held-out cases, against 67.4% for rule-based triage; code applying the same tools and rules scores 89.1% |

## Decisions worth asking about

- **No look-ahead, enforced by tests.** A result at time t uses only data up to t; the
  investigation tools only ever see data up to the lot the question is asked at.
- **A held-out set, used once.** The agent went through four versions on 26 build cases. The
  46 held-out cases were run once, after the design was frozen.
- **A baseline that undercuts my own result.** The agent beat triage, so I added a no-model
  baseline with the same tools and rules. It came within one case of the agent, which shows that
  the tool design, not the model, did most of the work. Both are reported.
- **Bad results stay in.** The first agent version scored 53.8%, below triage; Nelson rules flag
  99.3% of normal samples on Tennessee Eastman. Each is reported with its cause.
- **Checks instead of trust.** The agent must fill a check form before it names a cause. Code
  compares each value with what the tools showed, and sends back answers whose own numbers rule
  out the chosen cause.

## Limits

The investigation cases are synthetic, and the timing rule was set knowing how they are built.
The injected faults are large. The scores show what the methods can do, not plant performance.

## Check it yourself

```bash
pip install -e ".[dev]" && pytest          # 75 tests, no model or network needed
lotwatch evaluate --line DEMO-A --seeds 30 # monitoring results
lotwatch cases-evaluate                    # triage and the rules baseline on all 72 cases
lotwatch investigate parameter_with_decoy-00   # the agent on one case (needs Ollama)
```

Python, pandas, NumPy, SciPy, FastAPI, SQLite, matplotlib, Ollama (qwen3:4b-instruct). MIT licence.
