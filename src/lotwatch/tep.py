"""Tennessee Eastman Process (TEP) data from Rieth et al. (2017). See docs/data/TEP.md.

The four RData files are downloaded once, checked against their published MD5, and converted
to one numpy array per file, shaped (fault, run, sample, variable), so later runs load in
seconds. Fault numbers are labels: only `tep_evaluate.py` may read them.
"""

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

URL = "https://dataverse.harvard.edu/api/access/datafile/{}"
# name: (Dataverse file id, R object name, MD5), as published on doi:10.7910/DVN/6C3JR1
FILES = {
    "fault_free_training": (3031241, "fault_free_training", "ec126484534331f85001d8c4ebce6d17"),
    "fault_free_testing": (3031240, "fault_free_testing", "38ad9810fc871026157086ae2c2f0ee9"),
    "faulty_training": (3031242, "faulty_training", "c5f594d54c47e620ff877feb58407fda"),
    "faulty_testing": (3031243, "faulty_testing", "556bdb64c83021bc0c5f92e427753565"),
}
FILE_NAMES = {
    "fault_free_training": "TEP_FaultFree_Training.RData",
    "fault_free_testing": "TEP_FaultFree_Testing.RData",
    "faulty_training": "TEP_Faulty_Training.RData",
    "faulty_testing": "TEP_Faulty_Testing.RData",
}
SAMPLE_MINUTES = 3
# Faults start 1 h into training runs and 8 h into testing runs (dataset description).
# Measured as samples before the fault, so samples [onset:] are faulty.
ONSET = {"training": 20, "testing": 160}
ID_COLUMNS = ("faultNumber", "simulationRun", "sample")


@dataclass
class TEPData:
    values: np.ndarray        # (fault, run, sample, variable), float32
    faults: list[int]         # fault number of each first-axis entry; 0 means fault-free
    variables: list[str]


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download(folder: str | Path, names=tuple(FILES)) -> None:
    """Fetch the RData files that are missing and check every one against its MD5."""
    raw = Path(folder) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    for name in names:
        file_id, _, expected = FILES[name]
        path = raw / FILE_NAMES[name]
        if not path.exists():
            part = path.with_suffix(".part")
            request = urllib.request.Request(URL.format(file_id),
                                             headers={"User-Agent": "lotwatch"})
            with urllib.request.urlopen(request) as response, open(part, "wb") as out:
                while block := response.read(1 << 20):
                    out.write(block)
            part.replace(path)
        if md5(path) != expected:
            raise ValueError(f"{path} does not match its published MD5; delete it and retry")


def convert(folder: str | Path, name: str) -> Path:
    """RData -> (fault, run, sample, variable) float32 array plus a JSON index."""
    import rdata  # optional dependency: pip install -e ".[tep]"

    out = Path(folder) / f"{name}.npy"
    if out.exists():
        return out
    _, r_name, _ = FILES[name]
    df = rdata.read_rda(Path(folder) / "raw" / FILE_NAMES[name])[r_name]
    if list(df.columns[:3]) != list(ID_COLUMNS) or df.shape[1] != 55:
        raise ValueError(f"unexpected layout in {name}: {list(df.columns[:4])}, "
                         f"{df.shape[1]} columns")
    variables = [str(c) for c in df.columns[3:]]
    df = df.sort_values(list(ID_COLUMNS))
    faults = sorted(int(f) for f in df["faultNumber"].unique())
    runs = df["simulationRun"].nunique()
    samples = df["sample"].nunique()
    if len(df) != len(faults) * runs * samples:
        raise ValueError(f"{name} is not a complete fault x run x sample grid")
    values = df[variables].to_numpy(np.float32).reshape(len(faults), runs, samples,
                                                        len(variables))
    np.save(out, values)
    out.with_suffix(".json").write_text(json.dumps({"faults": faults, "variables": variables}))
    return out


def load(folder: str | Path, name: str) -> TEPData:
    """Load a converted file, converting it first if needed. The array is memory-mapped."""
    path = convert(folder, name)
    index = json.loads(path.with_suffix(".json").read_text())
    return TEPData(np.load(path, mmap_mode="r"), index["faults"], index["variables"])
