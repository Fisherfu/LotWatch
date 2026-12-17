# LotWatch

[繁體中文](README.zh-TW.md)

Config-driven process monitoring for manufacturing lots: robust SPC limits, yield limits, alert
triage, after-the-fact verification, and an evaluation harness that scores all of it against
faults with known causes.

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

- Differences between parts hide real shifts when all parts share one set of limits.
- Slow wear is detected before its cause is visible, so triage runs again as an alert grows.

**Read these numbers with care.** The faults are large (3.5 to 5 sigma) and cleanly separated, so
100% reflects an easy benchmark, not expected factory performance. A fault counts as detected when
any lot inside it is flagged, so a few detections may be chance. On the two
demo lines, 22 of 42 process alerts are false alarms; reducing them is the main open problem.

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
- No method is compared here at a matched false alarm rate yet; that is the next step.

## How it works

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
| `engine.py` | Per-part scoring, statistical yield limit (SYL) and statistical bin limit (SBL) |
| `alerts.py` | Merging, cooldown, status transitions, notification |
| `triage.py` | Ranks likely causes using past data only |
| `verify.py` | Compares defects in flagged lots with unflagged peers |
| `evaluate.py` | Detection, delay, false alarms and triage accuracy |
| `tep.py` | Downloads, checks and converts the Tennessee Eastman data |
| `tep_evaluate.py` | Scores the SPC rules on Tennessee Eastman testing runs |

Design choices: limits come from a fixed baseline period; no result depends on later data (tested);
rerunning a cycle opens no duplicate alerts (tested); a failing line does not stop the others
(tested). To add a line, add a TOML file. To use other data, implement `DataSource` in `source.py`
and replace `SyntheticSource` in `pipeline.py`.

## Limitations

- Triage shows association, not causation.
- The dashboard has no login and binds to localhost only.
- The baseline is never re-estimated after an intended process change.

## Roadmap

- [ ] Smaller and overlapping faults, so the benchmark gets harder
- [ ] Alert-level precision, and fewer false alarms (EWMA or CUSUM)
- [x] Tennessee Eastman Process adapter
- [ ] LLM agent that investigates an alert, scored with the same harness
- [ ] Causal methods compared with the current association-based triage

## References

- Nelson, L. S. (1984). The Shewhart Control Chart: Tests for Special Causes. *Journal of Quality Technology*, 16(4).
- AEC-Q002, Guidelines for Statistical Yield Analysis (origin of SYL and SBL; this project uses a simplified version).

## License

MIT, see [LICENSE](LICENSE). The Tennessee Eastman data is not included; it is in the public
domain under its own terms, see [docs/data/TEP.md](docs/data/TEP.md).
