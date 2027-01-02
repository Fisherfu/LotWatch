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
| Causal triage | Each candidate cause's effect estimated with the others held fixed, so decoys are explained away |

## Results, as measured

| Question | Answer |
|---|---|
| Do per-part limits matter? | 100% of injected faults caught, against 23% with limits pooled across parts |
| Do the rule gates work? | Precision 91.2% and recall 100%, against 2.5% and 48.7% for a naive p < 0.05 |
| Which detector on Tennessee Eastman? | EWMA, 80.7% mean detection at a 1% false alarm rate (Shewhart 76.6%), excluding faults 3, 9 and 15, which no method detects |
| Does the LLM agent help? | 91.3% right on 46 held-out cases, against 67.4% for rule-based triage; code applying the same tools and rules scores 89.1% |
| Does causal triage help? | Alone it rarely names a wrong cause but often says "none" at the first flagged lot. Used first, with the rules as fallback: 90.3% on 72 new cases against 87.5%, and 100% from the third flagged lot on |
| And with smaller or simultaneous faults? | Every investigator misses causes whose trace is below 3σ: 36% to 49% right on 80 harder cases. When two causes start together, the rules and causal triage now answer "can't tell", and name a wrong cause for 2% to 5% of faults instead of 14% to 22% |
| And the LLM agent on those? | 48.8%, the top score, but by leaning towards material when two causes start together; on the other 56 cases it is last (42.9%), and it names a wrong cause for 20% of faults |
| Can the agent say "can't tell"? | Version 5 can: on 80 new hard cases it never named a wrong cause for a fault (v4: 12.5%), but its accuracy fell from 47.5% to 30.0%, because v4's wins on simultaneous causes were guesses |
| Can it name machine wear? | Version 6 answers as the code rules do: 31.2% for both on 80 more new hard cases, 78 answers the same. It finds 1 of 8 machine wear cases, as the rules do; the other 7 gaps are under the 1σ rule, and causal triage finds 4 |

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
- **A new case set for a design chosen late.** The two-stage investigator was picked after
  seeing answers on two case sets, so it was scored on a third set built for it, once. Two weak
  spots found there are reported, not fixed, since a fix would need yet another set.
- **Checks instead of trust.** The agent must fill a check form before it names a cause. Code
  compares each value with what the tools showed, and sends back answers whose own numbers rule
  out the chosen cause.

## Limits

The investigation cases are synthetic, and the timing rule was set knowing how they are built.
The injected faults are large; on smaller ones every method degrades (README, Harder faults). The scores show what the methods can do, not plant performance.

## Check it yourself

```bash
pip install -e ".[dev]" && pytest          # 102 tests, no model or network needed
lotwatch evaluate --line DEMO-A --seeds 30 # monitoring results
lotwatch cases-evaluate                    # triage, rules and causal triage on all 72 cases
lotwatch cases-evaluate --set final        # the third set, where the two-stage score comes from
lotwatch investigate parameter_with_decoy-00   # the agent on one case (needs Ollama)
```

Python, pandas, NumPy, SciPy, FastAPI, SQLite, matplotlib, Ollama (qwen3:4b-instruct). MIT licence.
