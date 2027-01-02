# LotWatch

[繁體中文](README.zh-TW.md)

Config-driven process monitoring for manufacturing lots: robust SPC limits, yield limits, alert
triage, after-the-fact verification, and an evaluation harness that scores all of it against
faults with known causes.

**Why.** On a production line, drawing control charts is the easy part. The hard part is
knowing which alarm to trust and what caused it. LotWatch is built for process and quality
engineers who need alerts they can act on: limits set per part, alerts ranked by likely cause
(parameter, material or machine), and every rule scored against known faults before it goes live.

**At a glance** (30 seeds on the simulated line `DEMO-A`): per-part limits catch 100% of injected
faults, versus 23% when all parts share one set of limits; bad material lots and parameter steps
are flagged at the first lot with the correct cause. See [Results](#results) for caveats.

**Investigating alerts with a local LLM.** An agent running on a 4 GB laptop GPU calls tools,
fills a check form and answers with evidence that is checked against the tools. On 46 held-out
cases it finds the right cause 91.3% of the time, against 67.4% for rule-based triage. Code
applying the same tools and rules scores 89.1%, so most of the gain comes from the tool design,
not the model ([details](#llm-investigation-agent)).

![One alert investigated by the agent: tools called, check form, answer sent back, answer](docs/agent_trace.png)

**Causal triage.** Estimating each candidate cause with the others held fixed explains decoys
away and almost never names a wrong cause, but needs two or three flagged lots of evidence. Used
first, with the rules as fallback, it scores 90.3% on 72 new cases and 100% from the third
flagged lot on ([details](#causal-triage)).

**Every investigator, on the same cases.** 46 held-out cases of the standard scenarios, and 80
harder ones (`hard2`): faults at a half and a third of their size, and decoys that start on the
same lot as the real cause. No method was tuned on either set.

| Investigator | Standard: correct | Standard: wrong cause on a fault | Hard: correct | Hard: wrong cause on a fault | Hard: "can't tell" on a fault |
|---|---|---|---|---|---|
| Rule-based triage | 67.4% | 22.2% | 48.8% | 20.3% | 0% |
| Rules on the agent's tools (code, no model) | 89.1% | 5.6% | 32.5% | 4.7% | 32.8% |
| Causal triage v2 | 65.2% | 0% | 36.2% | 1.6% | 18.8% |
| Causal v2, else rules (two-stage) | 89.1% | 2.8% | 42.5% | 3.1% | 31.2% |
| LLM agent v4 | 91.3% | 0% | 47.5% | 12.5% | 0% |
| LLM agent v5 | not scored | | 30.0% | 0% | 32.8% |

- **On the standard cases the agent and the code rules are close;** the tools do most of the work.
- **On hard cases accuracy rewards guessing.** When two causes start on the same lot, nothing in
  the data tells them apart. Triage and agent v4 pick one, and are often wrong; the others answer
  "can't tell", with the right cause among the two every time. Read accuracy with wrong causes.
- **Causes whose trace is below 3σ go unseen by every method,** as do most machine wear faults at
  half size ([Harder faults](#harder-faults), [agent v5](#agent-version-5-saying-cant-tell)).
- **Agent v6, scored once on a third hard set (`hard3`), answers as the code rules do:** 31.2% for
  both, with 78 of 80 answers the same ([agent v6](#agent-version-6-machine-wear)).

A one-page summary for reviewers: [docs/overview.md](docs/overview.md).

**All data is simulated.** The demo production lines, parts and stations are fictional; the
Tennessee Eastman Process data is a public simulated benchmark ([source and terms](docs/data/TEP.md)).

![Dashboard](docs/dashboard.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -e ".[dev]"
pytest
lotwatch run        # one monitoring cycle for every line (dry run)
lotwatch evaluate   # score the engine against injected faults
lotwatch serve      # dashboard at http://127.0.0.1:8000
lotwatch tep-evaluate   # downloads ~0.9 GB of TEP data on first use, then scores it
```

## Results

30 random seeds on `DEMO-A`, reproducible with `lotwatch evaluate`:

| Limits | Faults detected | False alarms per measurement (fault-free line) |
|---|---|---|
| Per part | 100% | 1.67% |
| Pooled across parts (naive) | 23% | 0.55% |

| Fault (per-part limits) | Median delay | Cause correct at first lot | Cause correct over whole alert |
|---|---|---|---|
| Bad material lot | 0 lots | 100% | 100% |
| Parameter step change | 0 lots | 100% | 100% |
| Gradual wear on one machine | 32.5 lots | 3% | 100% |

- Differences between parts hide real shifts when all parts share one set of limits (figure
  below; redraw with `python scripts/demo_figures.py`).
- Slow wear is detected before its cause is visible, so triage runs again as an alert grows.

![All parts on one set of limits catch none of a parameter step's 45 lots; each part on its own limits catches 44](docs/parts_hide_shift.png)

**Read these numbers with care.** The faults are large (3.5 to 5 sigma) and cleanly separated, so
100% reflects an easy benchmark, not expected factory performance. A fault counts as detected when
any lot inside it is flagged, so a few detections may be chance; [Harder faults](#harder-faults)
shrinks the faults and measures that chance. On the two
demo lines, 22 of 42 process alerts are false alarms; reducing them is the main open problem.

## Three alert kinds that send mail

Only conditions a stable process rarely meets should reach an inbox. The `DEMO-C` line (200 days,
so a 90-day look-back fits) opens alerts of three kinds; Nelson rule hits stay on the dashboard
and feed the drift check. Every threshold lives in `configs/demo_line_c.toml`.

| Kind | Fires when | Meant to trigger |
|---|---|---|
| High-risk lot | A lot's measurement falls in the outer 1% (both tails) of the same part's lots finished in the last 90 days | Extra sampling, not a verdict |
| Process drift | A station's share of out-of-control measurements for one part rises 10 points, last 30 days vs the 30 before, with every metric (up to 3) worse; once per 14 days | Checking machines and material |
| Yield (SYL, SBL) | Lot yield below its part's −3σ, or one defect code above +3σ and 10 units over, against the last 90 days after one 3σ trim | Holding the lot for re-inspection |

30 seeds, reproduced with `lotwatch evaluate --line DEMO-C`:

| Kind | Bad material lot | Parameter step | Gradual machine wear | Alerts per 30 days, no faults |
|---|---|---|---|---|
| High-risk lot | 100%, 0 lots | 100%, 0 lots | 100%, 74.5 lots | 7.3 |
| Process drift | 0% | 0% | 100%, 25.0 days | 0 |
| Yield (SYL, SBL) | 100%, 0 lots | 100%, 0 lots | 100%, 138 lots | 1.4 |

Cells give the share of seeds detected and the median delay from the fault's first lot.

- **Each kind covers a different fault.** Drift misses the short faults: 25 to 45 lots, split
  over three parts, are too few to raise a 30-day rate by 10 points. It is the only kind that
  reports the worn machine as a station trend rather than lot by lot.
- **High-risk lots fire 7.3 times a month on a line with no faults, by design**: the outer 1% of
  a stable process is still 1% of lots. That is why it asks for extra sampling, not action.
  Quantiles use Weibull positions: the default positions flagged about 1.4% instead of 1%.
- **A rank-based signal is not evidence.** Flagging lots in the top third of their recent
  history marks 33.4% of a stable line's lots, whatever happens. It stays off the mail list.
- Drift can still fire without a fault. On the demo seed of `DEMO-C` it fires three times on a
  fault-free run: limits come from each part's first 60 lots, which see only two or three
  material lots, so they understate material-to-material spread (σ 0.079 against 0.097 for
  part weight). It fired on none of 60 other seeds. The faults are large (3.5σ to 5σ), so the
  detection rates are optimistic.

## Gating monitoring rules

A rule such as "mould temperature drives part weight" decides where triage looks first, so a
wrong one sends engineers the wrong way. `rules.py` lets a candidate go live only if it passes
three gates, all computed **within part** (each part's mean removed first):

1. **False discovery rate:** Benjamini-Hochberg q < 0.05 over every candidate tested.
2. **Stable over time:** the within-part correlation keeps its sign in at least 3 of 4 months.
3. **Big enough, same direction everywhere:** |within-part r| ≥ 0.15, with one sign in every part.

Scored on 224 candidates per seed whose answer is known (30 seeds, `lotwatch rules-evaluate`).
Parts differ by a random amount, so part alone explains about 4% to 90% of a variable's variance.

| Candidate kind (per seed) | Passes naive pooled p < 0.05 | Passes the three gates |
|---|---|---|
| Real within-part relation, r ≈ 0.3 (8) | 94.6% | 100% |
| Real, but parts reverse the pooled sign (2) | 100%, with the wrong sign | 100% |
| Real but tiny, r ≈ 0.07 (4) | 90.0% | 0% |
| No relation; parts alone create a pooled r (6) | 99.4% | 0% |
| Strong in one month only (4) | 95.8% | 24.2% |
| Pure noise (200) | 84.7% | 0% |

| Method | Rules accepted per seed | Precision | Recall |
|---|---|---|---|
| Pooled p < 0.05 (naive) | 192.4 | 2.5% | 48.7% |
| Three gates | 11.0 | 91.2% | 100% |

A rule counts as right only if it is real, large enough to act on, and points the right way.

- **With thousands of lots, part differences make almost any pair "significant" when pooled.**
  The naive test accepts 85% of pure noise and gets the sign of every reversed relation wrong.
- Each gate removes a different failure: FDR the noise and part-made correlations, stability
  most one-month relations, the effect-size gate the tiny ones.
- The stability gate lets about a quarter of one-month relations through. Our reading: with six
  months, passing needs 4 of the 5 quiet months to share the strong month's sign by chance,
  which a coin-flip model puts at 6 in 32 (19%). These make up all the false rules left.
- Gates are run on history before the rules go live, never on the period they then monitor.

## Investigation cases

Triage is perfect on the demo faults, so they cannot show whether a smarter investigator
helps. `cases.py` builds 72 harder cases. Each is one SPC alert, asked about at one lot, with a
known answer: material, parameter, machine, or none. The investigator sees only data up to that
lot (tested). A third of the cases (26) are for building and tuning; the other 46 are kept for
the final score.

| Scenario | Cases | Rule-based triage correct |
|---|---|---|
| Bad material lot | 8 | 100% |
| Mould temperature step | 8 | 100% |
| Wear on one machine, asked at its first flagged lot | 8 | 0% |
| Same wear, asked at its eighth flagged lot | 8 | 62.5% |
| Bad material lot, plus a harmless temperature step 8 to 15 lots earlier | 12 | 58.3% |
| Temperature step, plus a harmless unusual material lot 8 to 15 lots earlier | 12 | 33.3% |
| No fault: an alert from noise alone | 16 | 100% (answers "none") |
| **Build / final split** | 26 / 46 | 65.4% / 67.4% |

`lotwatch cases-evaluate` reproduces this table.

- **Decoys fool triage about half the time.** It checks each cause at the asked lot only, so
  both the real cause and the decoy look 6σ off. The data does tell them apart: the decoy began
  8 to 15 lots before the metric moved.
- **Triage never invents a cause on a false alarm.** An investigator that does will lose points here.
- Triaging every lot of the alert gives the same answers, because these alerts are still short
  when the question is asked (1 to 2.5 lots on average).
- The groups are small (8 to 16 cases), so one case moves a group's figure by 6 to 12 points.

## LLM investigation agent

`agent.py` is a hand-written tool-calling loop. A local open model reads the alert, calls the
tools in `tools.py` (metric history, parameter history, material lots, machine comparison),
then answers with a cause and the evidence for it. The model is `qwen3:4b-instruct` (Apache
2.0), served by [Ollama](https://ollama.com) on a laptop GPU (GTX 1650, 4 GB), so no paid API is
involved. Tests use a scripted fake model, so CI needs no model.

The agent was built in four versions on the 26 build cases, then scored once on the 46 final
cases. Each version fixed what the previous one got wrong:

![Accuracy of each agent version on the build cases, and the final score against two baselines](docs/agent_versions.png)

| Version | What changed | Build cases correct |
|---|---|---|
| v1 | Tools return plain tables; free-form answer | 53.8% |
| v2 | Each tool result starts with a summary line (how far off the asked lot is, how many lots ago a change began); the answer must fill a check form, one row per candidate, before it names a cause | 61.5% |
| v3 | Check-form values that disagree with the tools are sent back once; fixed machine window | 69.2% |
| v4 | A cause that the model's own checks rule out is also sent back (up to 2 retries in all) | 80.8% |
| Rule-based triage | | 65.4% |
| Rules on the agent's tools | The same tools and the rules the prompt states, applied by code, no model | 88.5% |

v1 to v3 ran with Ollama's default settings; v4 and the final score ran with flash attention and
an 8-bit KV cache, which halved the time per case. Both changed between v3 and v4, so their
effects are not separated.

**Final score on the 46 held-out cases** (run once, after the design was frozen):

| Scenario | Cases | Triage | Rules on agent tools | Agent v4 |
|---|---|---|---|---|
| Bad material lot | 5 | 100% | 80% | 80% |
| Mould temperature step | 5 | 100% | 100% | 100% |
| Machine wear, first flagged lot | 5 | 0% | 60% | 60% |
| Machine wear, eighth flagged lot | 5 | 60% | 100% | 100% |
| Material lot + harmless temperature step | 8 | 50% | 75% | 100% |
| Temperature step + harmless material lot | 8 | 50% | 100% | 88% |
| No fault | 10 | 100% | 100% | 100% |
| **All** | 46 | 67.4% | 89.1% | **91.3%** |

- **The tools and rules did most of the work, not the model.** The same rules applied by code
  score 89.1%, one case behind the agent; on the build cases the agent was two behind. Read
  together, the 4B model judges about as well as the code, not better.
- **Both beat triage by over 20 points.** The gain is timing: a decoy began 8 to 15 lots before
  the metric moved, and the summaries make that visible. We picked the "within 5 lots" rule
  knowing how the cases are built, so this part of the gain is easier here than on real data.
- **The evidence can be checked.** On the final cases there were no invented lot numbers or
  values, no tool errors and no unreadable answers; one case still had a misread check value
  after its retries. Each case keeps its tool calls, check form and retries for review.
- **Sending answers back helps only when it checks a decision.** Misread values were common
  (about half of first answers), but fixing them changed no answer in v3. The rule check fixed
  every false alarm on the build cases (0/6 to 6/6), at a cost: when told its cause was ruled
  out, the model often fell back to "none" rather than the cause that did fit.
- **Shared misses come from the rules.** In one material case a noise lot 8 lots earlier set
  the metric's start, so the timing rule ruled out the true cause; the agent first answered
  correctly, then followed the rule check. Early machine wear (2 cases) barely shows in the data.
- **Cost:** about 100 s per case on a laptop GPU, with about 5,700 prompt and 1,200 output
  tokens per case.

```bash
ollama pull qwen3:4b-instruct
lotwatch investigate parameter_with_decoy-00          # one case, every tool call shown
lotwatch agent-evaluate --split dev --out var/agent/dev.jsonl
```

Set `OLLAMA_FLASH_ATTENTION=1` and `OLLAMA_KV_CACHE_TYPE=q8_0` for the v4 setting. The run
logs behind every figure and table here are in [results/agent](results/agent); `python
scripts/agent_figures.py` redraws both figures from them.

## Causal triage

Rule-based triage asks whether each candidate cause looks unusual at the asked lot. That is
association, so a decoy that is unusual at the same time looks just as guilty. `causal.py`
instead estimates each candidate's effect on the metric with the others held fixed. One
regression over the last 60 lots does it (segmented regression, as in an interrupted time series):

- **parameter:** the lot ran with the parameter beyond ±3σ of its part's baseline;
- **material:** the lot used the asked lot's material lot. It may be named only if that material's
  property is itself beyond ±3σ of earlier material lots;
- **machine:** a ramp on the asked lot's machine only, on top of a trend shared by all machines.

A decoy was switched on for lots where the metric stayed normal, so with the real cause in the
same model its effect comes out near zero: it is explained away. The answer is the candidate
with the largest |t| if it is above 3, otherwise "none". The window and threshold were fixed
before any case was scored; the material rule was fixed on the build cases only. Granger tests
and causal graphs (the PC algorithm) were not used: they need causes that vary on their own and
act with a lag, while here a cause acts on the same lot and switches on as a step.

Scores on three case sets. Every set has the same 72 scenarios from different seeds; "fresh" and
"final" were not used to build anything:

| Investigator | Original (72) | Fresh (72) | Final (72) | Precision on final |
|---|---|---|---|---|
| Rule-based triage | 66.7% | 65.3% | 66.7% | 75.0% |
| Rules on the agent's tools | 88.9% | 91.7% | 87.5% | 90.7% |
| Causal triage | 73.6% | 77.8% | 66.7% | 97.1% |
| Causal, else rules (two-stage) | | | **90.3%** | 92.7% |

Precision is the share right among answers that name a cause.

- **Causal triage almost never names a wrong cause** (0 of 56 faults on each set; one false
  alarm on the final set blamed on a machine), but it often says "none" when the cause has
  touched only one or two lots: 41% of the final set's faults.
- It therefore needs a little time. Fault cases asked again at their 1st, 3rd, 5th and 8th
  flagged lot (96 per point over the original and fresh sets, `lotwatch cases-later`):

![Accuracy and precision of three investigators when the same faults are asked about later](docs/causal_later.png)

| Asked at flagged lot | 1 | 3 | 5 | 8 |
|---|---|---|---|---|
| Median lots after the first flag | 0 | 2 | 5 | 8 |
| Rule-based triage | 55.2% | 58.3% | 56.2% | 66.7% |
| Rules on the agent's tools | 86.5% | 92.7% | 94.8% | 93.8% |
| Causal triage | 63.5% | 94.8% | 100% | 100% |

- **Two-stage investigator.** Causal triage's answer when it names a cause, the rules' answer
  when it does not. We picked this after seeing the table above, so it was scored once on the
  final set: 90.3% against 87.5% for the rules. Asked later on the final set (48 faults per
  point), it scores 89.6%, 100%, 100% and 100%, against 85.4%, 89.6%, 89.6% and 91.7% for the rules.
- **Triage does not get better with time.** It still looks at the asked lot alone, so a decoy
  fools it as often at the 8th flagged lot as at the first.
- **Two weak spots, from the final set.** In two temperature-step cases the step began inside
  one material lot, so "used this material lot" and "temperature off" cover nearly the same
  lots. The regression splits the effect between them, and neither reaches |t| = 3 even at the
  8th flagged lot (the rules answer these correctly). Leaving an ordinary material lot out of
  the fit would likely fix this, but the final set is now used, so that change needs new cases.
  The other weak spot is the false alarm blamed on a machine, which the rules blame too.

```bash
lotwatch cases-evaluate --set final       # sets: original, fresh, final
lotwatch cases-later --sets original,fresh
python scripts/causal_figures.py          # redraws the figure, about 5 minutes
```

## Harder faults

The demo faults are large (a 3.5σ shift, and a 6σ trace in the cause) and never overlap, so the
scores above flatter every method. `lotwatch harder-evaluate` shrinks each fault's shift and its
cause's trace by the same factor, as a smaller upset of the same process would, and can start
all three faults on the same lot. Scale 0 keeps the fault windows but moves nothing: it shows
what chance alone "detects". 30 seeds on `DEMO-A`, per-part limits, faults apart:

| Scale | Shift (material, parameter) | Trace | Fault lots flagged (material / parameter / machine) | Median delay, lots | Triage right at the first flagged lot (material / parameter) |
|---|---|---|---|---|---|
| 1 | 3.5σ | 6σ | 91% / 94% / 50% | 0 / 0 / 32.5 | 100% / 100% |
| 0.75 | 2.6σ | 4.5σ | 72% / 81% / 35% | 1 / 1 / 47 | 97% / 93% |
| 0.5 | 1.75σ | 3σ | 40% / 52% / 17% | 3 / 3.5 / 63.5 | 67% / 53% |
| 0.35 | 1.2σ | 2.1σ | 20% / 31% / 8% | 5 / 7.5 / 87 | 41% / 13% |
| 0.25 | 0.9σ | 1.5σ | 11% / 16% / 5% | 7 / 9 / 89 | 0% / 3% |
| 0 (control) | 0 | 0 | 1.5% / 2.0% / 1.9% | | |

Machine wear peaks at 5σ times the scale.

- **"Detected at least once" means little for small faults.** With no shift at all, 30% to 57%
  of fault windows contain a false alarm. The share of fault lots flagged, read against the
  control, is the honest measure.
- **Detection fades gradually; triage fails sooner.** Triage calls a cause unusual only beyond
  3σ, so once the trace is smaller it cannot see the cause, even while 20% to 30% of fault lots
  are flagged.
- **Faults that start together fool triage at full size.** With all three starting on the same
  lot, triage blames the material lot for 70% of temperature steps at the first flagged lot.

### Hard case set

The `hard` set (80 cases) has the investigation scenarios made harder: bad material lots and
temperature steps at scale 0.5 and 0.35, machine wear at 0.5, decoys that start on the same lot
as the real cause, and 16 alerts from noise. Scored once:

| Scenario | Cases | Triage | Rules on agent tools | Causal triage | Two-stage |
|---|---|---|---|---|---|
| Material or temperature, scale 0.5 | 16 | 38% | 25% | 6% | 31% |
| Material or temperature, scale 0.35 | 16 | 19% | 13% | 0% | 13% |
| Machine wear, scale 0.5 | 8 | 0% | 63% | 63% | 63% |
| Bad material lot + decoy step on the same lot | 12 | 50% | 92% | 8% | 42% |
| Temperature step + decoy material lot on the same lot | 12 | 33% | 0% | 58% | 58% |
| No fault | 16 | 100% | 100% | 94% | 94% |
| **All** | 80 | 43.8% | 47.5% | 36.2% | 48.8% |

- **Small traces are invisible to every investigator,** for the reason above: all of them call
  a parameter or material lot unusual only beyond 3σ. Asking at a later flagged lot does not help.
- **Simultaneous causes were decided by order, not evidence.** The rules broke ties by name
  (material before parameter), and causal triage kept whichever of two identical columns came
  first (parameter). Within those lots nothing in the data tells the two apart.

### Saying "can't tell"

Both now answer every cause that cannot be told apart, such as `material|parameter`. Such an
answer never counts as correct; it is reported on its own, with whether the right cause is among
the causes it names. Designed after seeing `hard`, so scored once on `hard2`, the same scenarios
from new seeds:

| Investigator | Correct | Precision (one cause named) | Wrong cause on a fault | Can't tell on a fault | Right cause among them |
|---|---|---|---|---|---|
| Rule-based triage | 48.8% | 63.9% | 20.3% | 0% | |
| Rules on the agent's tools | 32.5% | 76.9% | 4.7% | 32.8% | 100% |
| Causal triage | 30.0% | 88.9% | 1.6% | 20.3% | 100% |
| Two-stage | 38.8% | 88.2% | 3.1% | 31.2% | 100% |

- **A wrong cause on 2% to 5% of faults, down from 14% to 22% on `hard`.** "One of these two" is
  more use to an engineer than a confident wrong answer.
- **Accuracy alone now favours triage,** because it guesses: it names a wrong cause for one
  fault in five. Read accuracy together with wrong causes.
- On the earlier sets only one answer changed: a tie on the final set that the rules had won by
  name order. The final-set numbers in [Causal triage](#causal-triage) include this change.

### Causal triage version 2

Version 2 (`causal_v2`) makes two changes, built on the original build cases and on `hard`:

- **A parameter also counts when its EWMA is off.** A lot is exposed when the parameter is
  beyond 3σ or when an EWMA of its z is beyond its limit (λ = 0.2 and L = 3, the textbook
  defaults also used on Tennessee Eastman). A sustained step below 3σ then counts after a few lots.
- **An ordinary material lot is left out of the fit.** It cannot be named anyway, and kept in,
  it shared the effect of a cause that began inside it (the weak spot seen on the final set).

Tried first and rejected: putting each parameter's and material lot's z into the regression
directly. In this simulator a parameter's ordinary noise does not move the metric, so that noise
diluted every slope; temperature steps on the build cases fell to 0%.

Scored once on two new sets, `final2` (the standard scenarios) and `hard3`:

| Investigator | final2 (72) | hard3 (80) |
|---|---|---|
| Rules on the agent's tools | 81.9% | 31.2% |
| Causal triage | 69.4% | 31.2% |
| Causal triage v2 | 69.4% | 33.8% |
| Two-stage | 84.7% | 37.5% |
| Two-stage with v2 | 84.7% | 40.0% |

Asked later on `hard3`, half-size material and temperature faults (16 per point):

| Asked at flagged lot | 1 | 3 | 5 | 8 |
|---|---|---|---|---|
| Causal triage | 19% | 25% | 25% | 25% |
| Causal triage v2 | 31% | 44% | 50% | 56% |

- **On the standard scenarios nothing changes:** v2 gives the same answers on `final2`, and one
  fewer right answer at the 3rd and at the 5th flagged lot when asked later.
- **Half-size faults now gain evidence over time;** version 1 stayed at 25%. Faults at 0.35
  size (a 1.2σ shift, a 2.1σ trace) stay unseen.
- **What is left:** a small step that begins in the second half of the window and persists looks
  much like the trend term, so the two share the effect. Dropping the trend would cost nothing
  in this simulator, but on a real line it would blame a machine for drift shared by all
  machines, so it stays.

```bash
lotwatch harder-evaluate                  # about a minute
lotwatch cases-evaluate --set hard2
lotwatch cases-later --sets hard2
lotwatch cases-evaluate --set hard3       # causal triage v2: final2 and hard3
lotwatch cases-later --sets hard3
```

### The LLM agent on the hard set

Agent v4 ran unchanged on `hard`, its first look at small or simultaneous faults (80 cases, 95 s
each on the median). It names one cause or none; it cannot answer "can't tell":

| Investigator | Correct | Precision (one cause named) | Wrong cause on a fault | Says none on a fault | Blames something on a false alarm |
|---|---|---|---|---|---|
| Agent v4 | 48.8% | 62.5% | 20.3% | 40.6% | 12.5% |
| Rule-based triage | 43.8% | 55.9% | 23.4% | 46.9% | 0% |
| Rules on the agent's tools | 33.8% | 78.6% | 4.7% | 43.8% | 0% |
| Causal triage v2 | 35.0% | 81.2% | 3.1% | 54.7% | 6.2% |
| Two-stage with v2 | 40.0% | 81.0% | 4.7% | 37.5% | 6.2% |

- **The lead comes from leaning towards material.** On the 24 cases where a material lot and a
  temperature step start on the same lot, the agent answered material 21 times: all 12 material
  faults right, 3 of 12 temperature faults. Nothing in those lots tells the two apart, which the
  rules and causal triage now say.
- **On the other 56 cases the agent is last:** 42.9%, against 44.6% for triage, 48.2% for the
  rules and 53.6% for two-stage with v2.
- **Small traces defeat it too:** 0.35-size material lots 1 of 8, temperature steps 2 of 8.
- **It blames more false alarms:** 2 of 16, both on a material lot, where the rules blame none.

```bash
lotwatch agent-evaluate --set hard --out var/agent/hard.jsonl   # about 2 hours on a 4 GB GPU
python scripts/agent_hard.py        # scores the logged run against the other investigators
```

### Agent version 5: saying "can't tell"

Version 5 (`--v5`) changes the agent in three ways, built on the original build cases and `hard`:

- **The rule for two causes.** "Pick the one with the clearest evidence" became the rule the
  code baseline uses: a parameter or material lot beats a machine, the one that started closer
  to the metric wins, and equally close starts are answered `material|parameter`.
- **The rule check covers that choice.** One cause named while another fits and started as
  close is sent back, as an answer its own checks rule out already was.
- **A rule-breaking answer is settled.** If the answer still breaks the rules after both retries,
  causes its own readings rule out are dropped (`settle`). An answer of none stays none, and
  nothing is settled while the readings themselves disagree with the tools.

On the build cases, v5 scored 80.8%, the same as v4, with 7 answers changed; it twice called a
machine gap of 1.6σ to 1.9σ "no start lot, so no cause". On `hard`, 30.0% with no wrong
cause. Then both versions were scored once on `hard2`, new to the agent:

| Investigator | Correct | Precision (one cause named) | Wrong cause on a fault | Can't tell on a fault (right cause among them) | Says none on a fault | Blames something on a false alarm |
|---|---|---|---|---|---|---|
| Agent v4 | 47.5% | 71.9% | 12.5% | 0% | 51.6% | 6.2% |
| Agent v5 | 30.0% | 90.0% | 0% | 32.8% (100%) | 53.1% | 6.2% |
| Rule-based triage | 48.8% | 63.9% | 20.3% | 0% | 43.8% | 0% |
| Rules on the agent's tools | 32.5% | 76.9% | 4.7% | 32.8% (100%) | 46.9% | 0% |
| Two-stage with v2 | 42.5% | 90.0% | 3.1% | 31.2% (100%) | 37.5% | 0% |

- **v4 leaned towards material again:** 18 of the 24 simultaneous cases, which put 6 of 12
  temperature faults on the material lot. v5 answered "can't tell" on 21 of them, and in all 21
  the right cause was among the two it named.
- **On the other 56 cases the two versions tie,** 23 right each, below the rules (26) and two-stage
  (30). The prompt change fixed the choice between causes, not the reading of small ones.
- **v5 never named a wrong cause for a fault,** the only investigator here to do so, but it says
  none for half of them; all 8 cases of machine wear went unblamed.
- **Settling acted once,** dropping a temperature step that its own reading put inside 3σ. Two
  answers kept misread checks and so were not settled: one was right, the other blamed a
  material lot for a false alarm.

A 4B model reads the tools well enough; deciding from those readings is still better done by
code.

```bash
lotwatch agent-evaluate --v5 --set hard2 --out var/agent/v5-hard2.jsonl
python scripts/agent_hard.py --set hard2 --log results/agent/qwen3-4b-instruct-hard2-v5.jsonl --name "agent v5"
```

### Agent version 6: machine wear

v5 read machine gaps of 1.15σ to 2.06σ correctly and still answered none: its prompt asked for a
gap "well over +1 sigma", while the code rule is over +1σ. Version 6 (`--v6`) changes three
things, built on the original build cases and 40 cases of `hard`:

- **The machine rule matches the code.** A machine fits if its gap is over +1σ, and the gap alone
  decides; no start lot is needed.
- **An answer of none is checked too.** If the agent's own checks show a cause that fits by the
  rules, the none is sent back with the reason. A none still given after both retries stays none.
- **Settling works around misread checks.** When some readings disagree with the tools, settling
  uses only those that agree, and drops causes they show to be too small.

On the build cases 21 of 26 were right as logged, the same as v4 and v5. The last change came
after seeing those answers; replaying the logged answers through it gives 23 of 26, the same as
the rules, so that figure is optimistic. Machine wear: 2 of 3 on the build cases (v5: 0), 5 of 8
on the `hard` machine cases (v5: 2). Then v6 was scored once on `hard3`, new to the agent:

| Investigator | Correct | Precision (one cause named) | Wrong cause on a fault | Can't tell on a fault (right cause among them) | Says none on a fault | Blames something on a false alarm |
|---|---|---|---|---|---|---|
| Agent v6 | 31.2% | 71.4% | 4.7% | 29.7% (100%) | 50.0% | 6.2% |
| Rule-based triage | 48.8% | 62.5% | 20.3% | 0% | 40.6% | 12.5% |
| Rules on the agent's tools | 31.2% | 76.9% | 3.1% | 32.8% (100%) | 48.4% | 6.2% |
| Causal triage v2 | 33.8% | 78.6% | 4.7% | 18.8% (100%) | 59.4% | 0% |
| Two-stage with v2 | 40.0% | 77.3% | 6.2% | 28.1% (100%) | 39.1% | 6.2% |

- **v6 answers as the rules do:** 78 of 80 answers are the same. Both others are a parameter step
  with a simultaneous decoy, where the rules say "can't tell": v6 named material once (wrong) and
  none once.
- **Machine wear: 1 of 8, the same as the rules.** The tools measured a gap over 1σ in one case;
  in the other seven it was -0.34σ to 0.98σ, so by the rule the answer is none. v6 read all eight
  correctly. The limit is the 1σ rule, not the model: causal triage finds 4 of 8.
- **The checks do the work.** 50% of first answers broke a rule and 52.5% had a misread check;
  after the retries, 2.5% and 3.8%. Settling was never needed.
- **Cost:** 3.8 tool calls, about 6,600 prompt tokens and a median of 101 s per case on a 4 GB GPU.

With the rules stated exactly and checked by code, the 4B model reproduces the code rules; on these
cases it adds nothing beyond them.

```bash
lotwatch agent-evaluate --v6 --set hard3 --out var/agent/v6-hard3.jsonl
python scripts/agent_hard.py --set hard3 --log results/agent/qwen3-4b-instruct-hard3-v6.jsonl --name "agent v6"
```

## Tennessee Eastman Process

The same Nelson rules on the Tennessee Eastman Process (Rieth et al. 2017; 500 testing runs per
fault, 52 variables, one sample every 3 minutes, fault from sample 161). Limits are median/MAD per
variable, fitted on fault-free training runs only. A sample alarms when any variable breaks a rule.
Reproduce with `lotwatch tep-evaluate` and `lotwatch tep-evaluate --rules 1`; redraw the
figures with `python scripts/tep_figures.py` (needs `pip install -e ".[tep,plots]"`).

| Rules | False alarms per sample (fault-free testing) | Fault-free runs with a false alarm |
|---|---|---|
| 1, 2, 5 | 99.3% | 100% |
| 1 only | 11.9% | 100% |

![Rule 2 alarms most of the time on an autocorrelated variable, almost never on an uncorrelated one](docs/tep_false_alarms.png)

![Detection rate per fault against the false alarm rate, for rules 1, 2, 5 and for rule 1 only](docs/tep_detection.png)

| Fault | Detection rate, rules 1, 2, 5 | Detection rate, rule 1 | Median delay, rule 1 |
|---|---|---|---|
| 1 | 100% | 99.7% | 6 min |
| 2 | 100% | 99.0% | 18 min |
| 3 | 100% | 12.7% | 27 min |
| 4 | 100% | 100% | 0 min |
| 5 | 100% | 44.7% | 0 min |
| 6 | 100% | 100% | 0 min |
| 7 | 100% | 100% | 0 min |
| 8 | 100% | 97.7% | 24 min |
| 9 | 100% | 13.1% | 27 min |
| 10 | 100% | 65.2% | 27 min |
| 11 | 100% | 88.2% | 9 min |
| 12 | 100% | 99.0% | 12 min |
| 13 | 100% | 95.4% | 25.5 min |
| 14 | 100% | 100% | 0 min |
| 15 | 100% | 13.9% | 24 min |
| 16 | 100% | 47.3% | 24 min |
| 17 | 100% | 93.8% | 24 min |
| 18 | 100% | 94.5% | 27 min |
| 19 | 100% | 45.4% | 6 min |
| 20 | 100% | 62.3% | 27 min |

Detection rate is the share of samples after the fault onset that alarm; 100% is rounded
(faults 3, 9, 15 and 19 are 99.99%).

- **The default rules alarm on 99.3% of fault-free samples, so their detection rates mean
  nothing.** TEP variables are autocorrelated (median lag-1 autocorrelation 0.56, up to 1.00).
  Rule 2 (nine in a row on one side) alone flags 99.1% of samples; for single variables its rate
  tracks their autocorrelation (correlation 0.84), and variables with no autocorrelation stay near
  the independent-normal rate (about 0.3% vs 0.39%). Rule 1 behaves per variable (median 0.25% vs
  0.27%); it alarms often only because 52 variables are watched at once.
- With rule 1 only, faults 3, 9 and 15 are detected at about the false alarm rate, so not
  detected at all. Delays near 24 to 27 minutes are mostly the wait for the next false alarm
  (12% per sample is one every 8 samples), and every run counts as "detected" for the same reason.

### Detectors compared at the same false alarm rate

Each method's alarm threshold is set so that 1% of fault-free **training** samples alarm; the
testing runs are never used to tune anything. Reproduce with `lotwatch tep-compare`
(`--far`, `--lam` and `--explained` change the settings).

| Method | Threshold | False alarms, fault-free testing |
|---|---|---|
| Shewhart: largest \|z\| over the 52 variables | 3.78 | 1.09% |
| EWMA (λ = 0.2), largest over variables, each scaled by its fault-free spread | 3.69 | 1.17% |
| PCA T² (31 components, 90% of variance) | 52.1 | 1.07% |
| PCA SPE | 11.8 | 1.01% |
| PCA T² or SPE | 1.07 | 1.04% |

The calibration holds on unseen fault-free runs (1.01% to 1.17%), so the methods are compared on
equal terms. Detection rate, share of samples alarmed after the onset:

| Fault | Shewhart | EWMA | PCA T² | PCA SPE | T² or SPE |
|---|---|---|---|---|---|
| 1 | 99.5% | 99.2% | 99.4% | 99.8% | 99.7% |
| 2 | 98.6% | 98.7% | 98.7% | 98.1% | 98.7% |
| 3 | 1.2% | 1.4% | 1.2% | 1.1% | 1.1% |
| 4 | 100% | 100% | 38.7% | 99.9% | 99.9% |
| 5 | 26.8% | **98.8%** | 23.7% | 15.1% | 25.1% |
| 6 | 100% | 99.9% | 99.1% | 100% | 100% |
| 7 | 100% | 100% | 100% | 100% | 100% |
| 8 | 96.6% | 96.8% | 97.0% | 91.5% | 97.3% |
| 9 | 1.2% | 1.4% | 1.2% | 1.1% | 1.2% |
| 10 | 40.4% | 41.5% | 18.8% | 33.1% | 37.7% |
| 11 | 80.3% | 92.5% | 49.0% | 60.1% | 75.0% |
| 12 | 98.1% | 98.5% | 98.0% | 94.8% | 98.5% |
| 13 | 94.1% | 94.4% | 93.8% | 93.8% | 94.7% |
| 14 | 100% | **75.3%** | 99.4% | 92.4% | 100% |
| 15 | 1.4% | 1.5% | 1.4% | 1.2% | 1.3% |
| 16 | 21.5% | 17.1% | 6.6% | 25.6% | 24.0% |
| 17 | 90.5% | 96.0% | 75.2% | 92.4% | 91.9% |
| 18 | 93.6% | 94.1% | 92.8% | 93.7% | 93.7% |
| 19 | 16.5% | 13.4% | 10.9% | 8.5% | 12.4% |
| 20 | 45.6% | 56.2% | 23.9% | 53.5% | 52.9% |
| Mean, all 20 | 65.3% | 68.8% | 56.4% | 62.8% | 65.3% |
| Mean, without 3, 9, 15 | 76.6% | 80.7% | 66.2% | 73.7% | 76.6% |

- **Faults 3, 9 and 15 are not detected by any method**: every rate sits at the false alarm rate.
  This matches their reputation as the hardest TEP faults, and is the expected sign of no label
  leakage. Their "delays" (225 to 456 minutes) are just the wait for a false alarm.
- **EWMA wins on fault 5 and loses on fault 14, for opposite reasons, both measured.** Well after
  the fault-5 onset, `xmv_11` holds a steady +1.9σ shift with unchanged noise; one sample rarely
  clears 3.78, but averaging removes the noise. In fault 14, `xmv_10` keeps its mean (+0.1σ) while
  its within-run spread grows 14 times and its lag-1 autocorrelation turns from −0.19 to −0.95:
  it flips sign every sample, and averaging cancels it.
- PCA T² alone is the weakest here: with 31 components it is spread thin, and fault 4 is visible
  in SPE (99.9%) but not in T² (38.7%). PCA uses mean/standard deviation scaling; Shewhart and EWMA
  use median/MAD.
- No setting was tuned: λ = 0.2 and 90% of variance are textbook defaults. Tuning them belongs on
  the faulty training runs (`lotwatch tep-download --all`), never on these testing runs.

## How it works

Diagrams of context, data flow, entities, alert lifecycle and one cycle: [docs/design.md](docs/design.md).

```mermaid
flowchart LR
  S[DataSource] --> E[Engine: limits and rules]
  E --> D[(SQLite per line)]
  E --> A[Alerts: merge and cooldown]
  A --> T[Triage: parameter, material, machine]
  T --> N[Notifier or dry run]
  N --> V[Verify against control lots]
  D --> W[Read-only API and dashboard]
```

| Module | Purpose |
|---|---|
| `spc.py` | Median/MAD limits, Nelson rules 1, 2, 3 and 5, trimmed mean and deviation |
| `engine.py` | Per-part scoring; Nelson, high-risk, drift, and SYL/SBL events (fixed or rolling) |
| `alerts.py` | Merging, cooldown, status transitions, notification |
| `triage.py` | Ranks likely causes using past data only |
| `verify.py` | Compares defects in flagged lots with unflagged peers |
| `evaluate.py` | Detection, delay, false alarms and triage accuracy |
| `cases.py` | Investigation cases with a known cause, and the data an investigator may see |
| `tools.py` | Tools an investigator may call, their summary lines, and the rules as code |
| `causal.py` | Causal triage: each candidate's effect with the others held fixed, and the two-stage investigator |
| `agent.py` | The LLM agent loop, the check form, and the misread and rule checks |
| `tep.py` | Downloads, checks and converts the Tennessee Eastman data |
| `rules.py` | Three gates a candidate input-to-output rule must pass before it goes live |
| `detectors.py` | Shewhart, EWMA and PCA (T², SPE) statistics, and thresholds for a set false alarm rate |
| `tep_evaluate.py` | Scores the SPC rules and the detectors on Tennessee Eastman testing runs |

Design choices: limits come from a fixed baseline period; no result depends on later data (tested);
rerunning a cycle opens no duplicate alerts (tested); a failing line does not stop the others
(tested). To add a line, add a TOML file. To use other data, implement `DataSource` in `source.py`
and replace `SyntheticSource` in `pipeline.py`.

## Limitations

- Rule-based triage shows association, not causation. Causal triage adjusts only for the
  candidates it is given: a cause outside the parameter, material and machine lists can still
  mislead it.
- Every investigator calls a parameter or material lot unusual only beyond 3σ, so causes with
  smaller traces are missed; causal triage v2 adds an EWMA for parameters, which catches
  half-size steps only ([Harder faults](#harder-faults)).
- The investigation cases are synthetic, and the agent's timing rule was written knowing how
  they are built. Its scores show what the method can do, not what it will do in a plant.
- The dashboard has no login and binds to localhost only.
- The baseline is never re-estimated after an intended process change.

## Roadmap

- [x] Smaller and overlapping faults, so the benchmark gets harder
- [ ] Alert-level precision, and fewer false alarms (EWMA or CUSUM)
- [x] Tennessee Eastman Process adapter
- [x] EWMA and PCA (T², SPE) compared at the same false alarm rate on TEP
- [x] Rule gates: false discovery rate, stability over time, within-part effect
- [x] High-risk, drift and rolling yield alerts, scored on their own fault-free false alarms
- [x] Investigation cases with decoys and false alarms, scored for rule-based triage
- [x] LLM agent that investigates an alert, scored with the same harness
- [ ] LLM agent on real-looking messy data, where fixed rules break down
- [x] LLM agent scored on the hard set (it leans towards material, and cannot say "can't tell")
- [x] LLM agent that says "can't tell" (no wrong cause on `hard2`, but more often none)
- [x] LLM agent that names machine wear as reliably as the rules do (v6 matches them on `hard3`)
- [ ] Machine wear with a gap under 1σ (the rules find 1 of 8 on `hard3`, causal triage 4)
- [x] Causal methods compared with the current association-based triage
- [x] Causal triage with ordinary material lots left out of the fit, scored on new cases
- [x] Causal triage that sees parameter steps below 3σ (EWMA exposure; half-size steps only)
- [ ] Material lots whose property is only slightly off (one value per lot, so no EWMA helps)

## References

- Nelson, L. S. (1984). The Shewhart Control Chart: Tests for Special Causes. *Journal of Quality Technology*, 16(4).
- AEC-Q002, Guidelines for Statistical Yield Analysis (origin of SYL and SBL; this project uses a simplified version).

## License

MIT, see [LICENSE](LICENSE). The Tennessee Eastman data is not included; it is in the public
domain under its own terms, see [docs/data/TEP.md](docs/data/TEP.md).
