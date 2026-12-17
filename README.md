# LotWatch

[繁體中文](README.zh-TW.md)

Config-driven process monitoring for manufacturing lots: robust SPC limits, yield limits, alert
triage, after-the-fact verification, and an evaluation harness that scores all of it against
faults with known causes.

**All data is synthetic.** The production lines, parts and stations are fictional.

![Dashboard](docs/dashboard.png)

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11+
pip install -e ".[dev]"
pytest
lotwatch run        # one monitoring cycle for every line (dry run)
lotwatch evaluate   # score the engine against injected faults
lotwatch serve      # dashboard at http://127.0.0.1:8000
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
- [ ] Tennessee Eastman Process adapter
- [ ] LLM agent that investigates an alert, scored with the same harness
- [ ] Causal methods compared with the current association-based triage

## References

- Nelson, L. S. (1984). The Shewhart Control Chart: Tests for Special Causes. *Journal of Quality Technology*, 16(4).
- AEC-Q002, Guidelines for Statistical Yield Analysis (origin of SYL and SBL; this project uses a simplified version).
