# Tennessee Eastman Process data

The data is not committed. `lotwatch tep-download` fetches it into `data/tep/` (ignored by git)
and checks every file against the MD5 published with the dataset.

## Source

Rieth, C. A., Amsel, B. D., Tran, R., & Cook, M. B. (2017). *Additional Tennessee Eastman Process
Simulation Data for Anomaly Detection Evaluation* (Version 1) [Data set]. Harvard Dataverse.
https://doi.org/10.7910/DVN/6C3JR1

The dataset accompanies Rieth et al. (2017), *Issues and Advances in Anomaly Detection Evaluation
for Joint Human-Automated Systems*, Applied Human Factors and Ergonomics 2017.

The simulator itself is from Downs, J. J., & Vogel, E. F. (1993). A plant-wide industrial process
control problem. *Computers & Chemical Engineering*, 17(3), 245–255.

## Terms

Dataverse lists the files under its "User Agreement, Public Domain Dedication, and Disclaimer of
Liability": the contributors dedicated the work to the public domain, so it may be copied,
modified and distributed for any lawful purpose without asking permission. Users must not imply
endorsement by Pacific Science & Engineering Group, Inc., which disclaims all liability. The
agreement in force is the one shown at the time of download.

The often-mirrored Braatz group archive (`TE_process.zip`) states no licence, so it is not used.

## Layout

All facts below are from the dataset description, except where marked as measured.

| File | Object | Size | Use here |
|---|---|---|---|
| `TEP_FaultFree_Training.RData` | `fault_free_training` | 24.7 MB | Fit the limits |
| `TEP_FaultFree_Testing.RData` | `fault_free_testing` | 47.3 MB | False alarm rate |
| `TEP_Faulty_Training.RData` | `faulty_training` | 494 MB | Reserved for tuning (step 2); not downloaded by default |
| `TEP_Faulty_Testing.RData` | `faulty_testing` | 837 MB | Detection rate and delay |

- 55 columns: `faultNumber` (0 in fault-free files, 1 to 20 in faulty files; fault 21 of the
  original benchmark is not included), `simulationRun` (1 to 500, a different random seed each;
  training and testing seeds do not overlap), `sample`, then 52 process variables
  (measured: `xmeas_1` to `xmeas_41` and `xmv_1` to `xmv_11`).
- One sample every 3 minutes: training runs last 25 hours (500 samples), testing runs 48 hours
  (960 samples).
- Faults are introduced 1 hour into faulty training runs and 8 hours into faulty testing runs,
  so the first 20 and 160 samples respectively are fault-free.
- Measured: every file is a complete fault × run × sample grid; the fault-free runs show no
  start-up transient.
- Measured: in faulty testing runs the first visible change is at sample 161 (index 160), as
  the 8-hour onset implies.
- Measured: the 160 samples before the onset are identical for all 20 faults and equal the
  first 160 samples of the fault-free testing run with the same number. A per-fault false
  alarm rate would therefore repeat one number; it is reported once, on fault-free testing.

## Conversion

`tep.convert` reads each RData file once with the pure-Python `rdata` package (MIT) and stores a
float32 array shaped (fault, run, sample, variable) beside a JSON index of fault numbers and
variable names. Compute statistics in float64: summing millions of float32 values loses enough
precision to fake a 1-sigma drift.
