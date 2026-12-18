# Design

How LotWatch is put together, drawn from the code as it stands. Diagrams use Mermaid, which
GitHub renders in place.

## Principles

Each is enforced in code, and each has a measurement in the README behind it.

| Principle | Why | Where |
|---|---|---|
| Compare a lot only with lots of the same part | Part-to-part differences are larger than the shifts worth catching, and they create or reverse correlations | `engine.score_metrics`, `triage`, `rules` |
| Robust baselines | A few extreme lots must not widen the limits that should catch them | `spc.robust_limits` (median, MAD), `spc.trimmed_mean_std` |
| Validate a rule before it goes live | With thousands of lots almost any pooled pair is "significant" | `rules.validate`: FDR, stability, within-part effect |
| Every alert leaves evidence | Flagged lots are later compared with unflagged peers | `verify.verify_alerts` |
| Mail only what a stable process rarely does | A rank always has someone at the bottom | `alert_kinds` per line, `drift_events`, `high_risk_events` |
| No look-ahead | A result at time t uses data up to t only | tested in `test_no_look_ahead` |

## Context

The whole system as one process, with what it exchanges with the outside.

```mermaid
flowchart LR
  SRC[Data source<br/>read only] -- lots, measurements,<br/>parameters, defects, material --> P0((LotWatch))
  CFG[Line configs<br/>TOML files] -- stations, parts, thresholds,<br/>alert kinds --> P0
  P0 -- alert messages --> OUT[Notifier<br/>outbox or mail]
  P0 -- alerts, series, triage, verification --> ENG[Engineers<br/>dashboard]
  ENG -- line, part, metric --> P0
```

## Data flow, level 0

The context's single process split into its steps, with the stores between them.

```mermaid
flowchart LR
  SRC[Data source] --> P1((1 Fetch))
  CFG[(D1 Line config)] --> P2
  P1 -- LineData --> P2((2 Score))
  P2 -- series --> D2[(D2 Result store<br/>one SQLite file per line)]
  P2 -- events --> P3((3 Merge into alerts))
  P3 -- alerts --> D2
  D2 -- alert lots --> P4((4 Triage))
  P4 -- findings --> D2
  D2 -- open alerts --> P5((5 Notify))
  P5 -- messages --> OUT[(D3 Outbox)]
  D2 -- notified alerts --> P6((6 Verify))
  P1 -- defects --> P6
  P6 -- outcome --> D2
  D2 -- read only --> P7((7 API and dashboard))
  P7 --> ENG[Engineers]
```

Steps 1 to 6 run in `pipeline.run_cycle`, once per line per cycle; a line that fails is logged and
the next line still runs. Step 7 never reads the data source: it answers 503 until the first cycle
has written the store.

## Entities

Inputs come from a `DataSource` (`source.py`); results go to the store (`store.py`).

```mermaid
erDiagram
  LOT ||--o{ MEASUREMENT : "measured at stations"
  LOT ||--o{ PARAMETER : "machine settings"
  LOT ||--o{ DEFECT : "final inspection"
  MATERIAL_LOT ||--o{ LOT : "feeds"
  LOT ||--o{ SERIES_ROW : "scored as"
  ALERT ||--|{ ALERT_LOT : "groups"
  LOT ||--o{ ALERT_LOT : "flagged in"

  LOT {
    string lot_id PK
    string part
    string machine
    string material_lot FK
    datetime finished_at
    int qty
  }
  MEASUREMENT {
    string lot_id FK
    string metric
    float value
  }
  PARAMETER {
    string lot_id FK
    string param
    float value
  }
  DEFECT {
    string lot_id FK
    string code
    int units
  }
  MATERIAL_LOT {
    string material_lot PK
    float value
  }
  SERIES_ROW {
    string lot_id FK
    string metric
    float z
    float lower
    float upper
    bool monitored
    string rules
  }
  ALERT {
    int alert_id PK
    string kind
    string part
    string subject
    string status
    datetime opened_at
    datetime last_seen_at
    string findings
    string verification
  }
  ALERT_LOT {
    int alert_id FK
    string lot_id FK
    string kind
    string subject
    float z
  }
```

`ALERT_LOT` is unique on (kind, subject, lot), which makes a repeated cycle open nothing new.

## Alert lifecycle

```mermaid
stateDiagram-v2
  [*] --> open: event with no recent alert of the same kind, part and subject
  open --> open: another event within the cooldown merges in
  open --> notified: sent
  open --> dry_run: dry run, recorded but not sent
  notified --> notified: merges continue
  dry_run --> dry_run: merges continue
  notified --> verified: comparison window closed
  dry_run --> verified: comparison window closed
  verified --> [*]
```

Allowed moves are listed in `alerts.TRANSITIONS`; any other raises an error. If sending fails the
alert stays `open` and the next cycle retries it. Yield alerts are never verified on defects,
because defects are what triggered them.

## One cycle

```mermaid
sequenceDiagram
  participant L as Scheduler (API lifespan)
  participant R as run_all
  participant S as DataSource
  participant E as engine.run
  participant D as Store
  participant N as Notifier
  L->>R: every LOTWATCH_SYNC_MINUTES
  loop each line, one after another
    R->>S: fetch()
    S-->>R: LineData
    R->>E: score and detect
    E-->>R: series, events
    R->>D: save series, merge events into alerts
    R->>D: triage alerts that gained lots
    alt open alerts
      R->>N: send (skipped in dry run)
    end
    R->>D: verify alerts whose window has closed
  end
```

## Adding a line

A line is a TOML file in `configs/`: stations, parts with their nominal values, machines, defect
codes, and every threshold. The engine reads all lines through the same code; adding one needs no
code change. To read real data, implement `DataSource.fetch()` and return a `LineData`.
