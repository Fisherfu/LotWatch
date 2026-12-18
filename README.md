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
| `rules.py` | Three gates a candidate input-to-output rule must pass before it goes live |
| `detectors.py` | Shewhart, EWMA and PCA (T², SPE) statistics, and thresholds for a set false alarm rate |
| `tep_evaluate.py` | Scores the SPC rules and the detectors on Tennessee Eastman testing runs |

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
- [x] EWMA and PCA (T², SPE) compared at the same false alarm rate on TEP
- [x] Rule gates: false discovery rate, stability over time, within-part effect
- [ ] LLM agent that investigates an alert, scored with the same harness
- [ ] Causal methods compared with the current association-based triage

## References

- Nelson, L. S. (1984). The Shewhart Control Chart: Tests for Special Causes. *Journal of Quality Technology*, 16(4).
- AEC-Q002, Guidelines for Statistical Yield Analysis (origin of SYL and SBL; this project uses a simplified version).

## License

MIT, see [LICENSE](LICENSE). The Tennessee Eastman data is not included; it is in the public
domain under its own terms, see [docs/data/TEP.md](docs/data/TEP.md).
