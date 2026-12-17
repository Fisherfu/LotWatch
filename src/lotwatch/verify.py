"""After the fact: did flagged lots really end up with more defects than their peers?"""

import json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from .alerts import set_status
from .source import LineData
from .store import Store

WINDOW = pd.Timedelta(days=10)
MIN_CONTROLS = 5


def verify_alerts(store: Store, data: LineData) -> int:
    """Compare flagged SPC lots with unflagged lots of the same part and period.

    Yield alerts are skipped: they are triggered by defects, so testing them on
    defects would be circular.
    """
    rate = data.defects.groupby("lot_id")["units"].sum()
    lots = data.lots.set_index("lot_id")
    rate = (rate / lots["qty"]).reindex(lots.index)
    alerts = [a for a in store.alerts() if a["kind"] == "spc"]
    flagged_anywhere = {lot for a in alerts for lot in a["lots"]}
    now, done = lots["finished_at"].max(), 0
    for a in alerts:
        end = pd.Timestamp(a["last_seen_at"]) + WINDOW
        if a["status"] not in ("notified", "dry_run") or end > now:
            continue  # wait until the comparison window has closed
        start = pd.Timestamp(a["opened_at"]) - WINDOW
        peers = lots[(lots["part"] == a["part"]) & lots["finished_at"].between(start, end)]
        control = rate[[i for i in peers.index if i not in flagged_anywhere]]
        flagged = rate[a["lots"]]
        if len(control) < MIN_CONTROLS:
            continue
        outcome = {
            "flagged_lots": len(flagged), "control_lots": len(control),
            "flagged_defect_rate": round(float(np.mean(flagged)), 5),
            "control_defect_rate": round(float(np.mean(control)), 5),
            "p_value": round(float(
                mannwhitneyu(flagged, control, alternative="greater").pvalue), 5),
        }
        with store.connect() as db:
            db.execute("UPDATE alerts SET verification=? WHERE alert_id=?",
                       (json.dumps(outcome), a["alert_id"]))
        set_status(store, a["alert_id"], "verified")
        done += 1
    return done
